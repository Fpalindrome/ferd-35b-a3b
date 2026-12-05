#!/usr/bin/env python3
"""D2 co-adaptation: rank-r expert LoRA + observer fine-tune under V4 routing.

Trains ``ExpertLoRA`` deltas on all 40 packed MoE expert stacks *while the
committee is routed by the calibrated Luhmann observers* — the experts adapt
to the second-order routing the observers actually choose, instead of the
observers chasing frozen stock-trained experts. Only the LoRA tensors and the
observer pack parameters take gradients; the trunk stays frozen (its
activations still backpropagate, which is what costs). Routing uses the
``luhmann_v4_committee40`` wiring end-to-end so training and the ladder score
the identical computation, aux load-balancing loss stays at 0 (the arm has no
stock gate to balance).

WDDM safety on a 24 GB card: a 0.89 per-process CUDA memory fraction,
gradient checkpointing (offloaded 35B trunk), chunked cross-entropy over the
248k-vocab logits, and ``grad_accum`` micro-batches of ``seq_len`` tokens.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

# Script-mode bootstrap (same convention as run_eval_arm.py / conftest.py).
_here = Path(__file__).resolve().parent
for _p in (str(_here), str(_here.parent / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_eval_arm as ev
from bench_real import apply_tunings, load_tunings
from calibrate import _decoder_layers, _load_model
from ferd_35b_a3b.config import DEFAULT_MODEL_ID, FerdConfig
from ferd_35b_a3b.lora import ExpertLoRA, chunked_ce, cosine_scale, save_coadapt
from ferd_35b_a3b.luhmann import LuhmannRouter
from ferd_35b_a3b.ridge import load_observers

TRAIN_ARM = "luhmann_v4_committee40"


class CoadaptHarness:
    """Autograd-preserving version of the bench arm harness.

    The bench harness detaches and parks the hidden states on CPU; here the
    hook must keep the graph, so ``forward_layer`` runs on the live device
    tensor and only the stock probabilities handed to the vote are detached.
    The gate output is replaced by the committee's ``(weights, idx)`` exactly
    as ``luhmann_v4_committee40`` dispatches them at bench time.
    """

    def __init__(self, cfg: FerdConfig, router: LuhmannRouter) -> None:
        self.cfg = cfg
        self.router = router
        self._x: torch.Tensor | None = None
        self._irr: dict[int, torch.Tensor | None] = {}

    def pre_hook(self, i: int):
        def hook(_mod, inputs):
            self._x = inputs[0]
        return hook

    def gate_hook(self, i: int):
        def hook(_mod, _inputs, output):
            logits = output[0] if isinstance(output, tuple) else output
            with torch.no_grad():
                probs = torch.softmax(logits.detach().float(), dim=-1)
                probs = probs.view(self._x.shape[0], self._x.shape[1],
                                   self.cfg.num_experts)
            route = self.router.forward_layer(
                i, self._x.float(), stock_probs=probs,
                irritation_in=self._irr.get(i - 1),
            )
            routed = ~route.skipped
            self._irr[i] = (
                route.irritation[routed] if bool(routed.any()) else None
            )
            return (logits, route.weights.to(logits.dtype), route.expert_idx)
        return hook


def install_coadapt_hooks(model, harness: CoadaptHarness) -> list:
    handles = []
    for i, layer in enumerate(_decoder_layers(model)):
        mlp = getattr(layer, "mlp", None)
        gate = getattr(mlp, "gate", None) if mlp is not None else None
        if gate is None:
            for h in handles:
                h.remove()
            raise ValueError(
                f"decoder layer {i} exposes no .mlp.gate; cannot reroute.")
        handles.append(mlp.register_forward_pre_hook(harness.pre_hook(i)))
        handles.append(gate.register_forward_hook(harness.gate_hook(i)))
    return handles


def _chunk_cycle(chunks: list[torch.Tensor], seed: int):
    """Endless shuffled passes over the corpus chunks (one epoch per shuffle)."""
    rng = random.Random(seed)
    while True:
        order = list(range(len(chunks)))
        rng.shuffle(order)
        for o in order:
            yield chunks[o]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="ferd-coadapt")
    p.add_argument("--model", default=DEFAULT_MODEL_ID)
    p.add_argument("--corpus-file", required=True)
    p.add_argument("--observers", default="checkpoints/observers.safetensors")
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--smoke", action="store_true",
                   help="3 steps + one checkpoint: WDDM memory smoke test")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr-lora", type=float, default=1e-4)
    p.add_argument("--lr-obs", type=float, default=5e-6)
    p.add_argument("--lora-rank", type=int, default=4)
    p.add_argument("--lora-alpha", type=float, default=8.0)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--save-prefix", default="results/coadapt")
    p.add_argument("--offset-bytes", type=int, default=0)
    p.add_argument("--no-grad-ckpt", action="store_true",
                   help="disable activation checkpointing (fallback if the "
                        "accelerate hooks fight it)")
    p.add_argument("--load", choices=("auto", "bf16"), default="auto")
    p.add_argument("--offload-dir", default="offload/")
    p.add_argument("--gpu-budget", type=int, default=18, metavar="GiB")
    p.add_argument("--ram-budget", type=int, default=48, metavar="GiB")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    if args.smoke:
        args.steps = 3
        args.save_every = 3
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not Path(args.observers).exists():
        print(f"ferd-coadapt: no calibrated observers at {args.observers}; "
              "co-adaptation starts from the calibrated V4 fit — run "
              "calibrate first", file=sys.stderr)
        return 2
    tunings = load_tunings(args.observers)
    if tunings is None:
        print(f"ferd-coadapt: no calibration_tunings.json next to "
              f"{args.observers}", file=sys.stderr)
        return 2

    cfg = FerdConfig.from_pretrained(args.model)
    ev._apply_overrides(cfg, ev.ARMS[TRAIN_ARM])
    apply_tunings(cfg, TRAIN_ARM, tunings)

    tokenizer, model = _load_model(args)
    layers = _decoder_layers(model)
    dev = (model.get_input_embeddings().weight.device
           if torch.cuda.is_available() else torch.device("cpu"))

    for p_ in model.parameters():
        p_.requires_grad_(False)
    model.eval()
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.89)

    router = LuhmannRouter(cfg)
    load_observers(args.observers, router)
    router.to(dev)
    lora = ExpertLoRA(cfg, rank=args.lora_rank, alpha=args.lora_alpha)
    lora.to(dev)
    lora.attach(layers)

    opt = torch.optim.AdamW([
        {"params": list(lora.parameters()), "lr": args.lr_lora,
         "name": "lora"},
        {"params": [p_ for p_ in router.parameters() if p_.requires_grad],
         "lr": args.lr_obs, "name": "obs"},
    ])

    text = Path(args.corpus_file).read_text(encoding="utf-8")
    raw = text.encode("utf-8")[args.offset_bytes:].decode("utf-8", "ignore")
    ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
    sl = args.seq_len
    chunks = [torch.tensor(ids[i:i + sl], dtype=torch.long)
              for i in range(0, len(ids) - sl + 1, sl)]
    if not chunks:
        print(f"ferd-coadapt: corpus yields no {sl}-token chunk",
              file=sys.stderr)
        return 2

    harness = CoadaptHarness(cfg, router)
    handles = install_coadapt_hooks(model, harness)
    out_dir = Path(args.save_prefix).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    stream = _chunk_cycle(chunks, args.seed)
    t0 = time.monotonic()
    losses: list[float] = []
    print(f"ferd-coadapt: {sum(p_.numel() for p_ in lora.parameters())} lora "
          f"params, {sum(p_.numel() for p_ in router.parameters())} obs "
          f"params, {len(chunks)} corpus chunks, arm {TRAIN_ARM}", flush=True)
    try:
        for step in range(1, args.steps + 1):
            opt.zero_grad(set_to_none=True)
            router.reset_session()
            micro = 0.0
            for _ in range(args.grad_accum):
                x = next(stream).unsqueeze(0).to(dev)
                out = model(x)
                loss, _ = chunked_ce(out.logits, x, chunks=4)
                (loss / args.grad_accum).backward()
                micro += float(loss)
            micro /= args.grad_accum
            losses.append(micro)
            scale = cosine_scale(step - 1, args.steps)
            for g in opt.param_groups:
                g["lr"] = {"lora": args.lr_lora,
                           "obs": args.lr_obs}[g["name"]] * scale
            opt.step()
            peak = (torch.cuda.max_memory_allocated()
                    if torch.cuda.is_available() else 0)
            print(f"step {step}/{args.steps} loss {micro:.4f} "
                  f"lr_lora {opt.param_groups[0]['lr']:.2e} "
                  f"peak_mib {peak >> 20}", flush=True)
            if step % args.save_every == 0:
                cp = f"{args.save_prefix}_step{step}.safetensors"
                save_coadapt(cp, lora, router, step)
                print(f"  saved {cp}", flush=True)
    finally:
        for h in handles:
            h.remove()
    wall = time.monotonic() - t0
    peak_mib = ((torch.cuda.max_memory_allocated() if torch.cuda.is_available()
                 else 0) >> 20)
    print(json.dumps({
        "arm": TRAIN_ARM, "steps": args.steps,
        "loss_start": losses[0], "loss_end": losses[-1],
        "lora_params": sum(p_.numel() for p_ in lora.parameters()),
        "obs_params": sum(p_.numel() for p_ in router.parameters()),
        "peak_mib": peak_mib, "wall_seconds": wall,
        "tok_s": args.steps * args.grad_accum * args.seq_len / max(wall, 1e-9),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
