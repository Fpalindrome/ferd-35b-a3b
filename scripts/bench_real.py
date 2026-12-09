#!/usr/bin/env python3
"""Real-model per-arm bench runner for the V4 eval ladder (the ``ppl`` bench).

Launched by ``run_eval_arm.py`` through ``--bench-runner``: the ladder injects
the bench name into the ``{arm}`` slot (``--bench {arm}``) and the arm itself
through the ``FERD_ARM`` environment variable. One process scores one arm:

* ``arm pass`` — reroutes every layer's MoE gate through the calibrated
  Luhmann committee (or uniform random 8-of-256 for the ``random8`` control)
  by replacing the gate's ``(logits, scores, indices)`` output in a forward
  hook, then measures the model's own next-token cross-entropy over the eval
  slice: real LM perplexity under the arm's dispatch.
* ``stock pass`` — the same hooks in *observe* mode (no replacement): the
  untouched stock top-k routing supplies ``stock_ppl`` and the committee
  entropy/stance metrics of the reference dispatch.
* ``stock_top8`` scores one pass and reports it for both sides.

Metrics mirror the ladder's verdict gate: ``ppl``, ``stock_ppl``, ``h_mean``
(mean normalized committee entropy), ``stance_cos`` (mean off-diagonal cosine
between elected committee stances), ``peak_mib`` (CUDA allocator peak, host
peak on CPU), plus ``tok_s`` and ``n_tokens``.

The model loads through :func:`calibrate._load_model` (``--load auto``:
accelerate device_map + disk offload — the 105 GiB checkpoint does not fit
VRAM or RAM); the observer packs load from ``--observers`` and the run is
refused (exit 2) without them, because an uncalibrated committee measures
nothing about the V4 stack. The eval slice is disjoint from the calibration
window: calibration scored the *first* tokens of the corpus, so pass
``--offset-bytes`` past that prefix.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import tracemalloc
from pathlib import Path

import torch

# Script-mode bootstrap (same convention as run_eval_arm.py / conftest.py).
_here = Path(__file__).resolve().parent
for _p in (str(_here), str(_here.parent / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_eval_arm as ev
from calibrate import _decoder_layers, _load_model, _token_chunks
from ferd_35b_a3b.config import DEFAULT_MODEL_ID, FerdConfig
from ferd_35b_a3b.luhmann import LuhmannRouter
from ferd_35b_a3b.ridge import load_observers

MODES = ("replace", "observe", "random")


class ArmHarness:
    """Per-layer routing decision + metric accumulation for one bench pass.

    ``replace`` routes through the Luhmann committee and rewrites the gate
    output; ``observe`` leaves the gate untouched and only scores the stock
    top-k committee; ``random`` dispatches uniform distinct 8-of-256 while the
    observer stack still scores clarity/silence. Metric rows mask on
    ``skipped`` (a silent row's ids must never be credited).
    """

    def __init__(self, cfg: FerdConfig, router: LuhmannRouter, mode: str,
                 seed: int = 0) -> None:
        if mode not in MODES:
            raise ValueError(f"mode {mode!r} not in {MODES}")
        self.cfg = cfg
        self.router = router
        self.mode = mode
        self.rng = torch.Generator().manual_seed(seed)
        self._x: torch.Tensor | None = None
        self._irr: dict[int, torch.Tensor | float | None] = {}
        self._ent_sum = self._stance_sum = 0.0
        self._stat_n = 0
        self.n_tokens = 0

    def _router_device(self) -> torch.device:
        for p in self.router.parameters():
            return p.device
        return torch.device("cpu")

    def pre_hook(self, i: int):
        def hook(_mod, inputs):
            rdev = self._router_device()
            self._x = inputs[0].detach().to(device=rdev, dtype=torch.float32)
            if i == 0:
                self.n_tokens += self._x.shape[0] * self._x.shape[1]
        return hook

    def gate_hook(self, i: int):
        def hook(_mod, _inputs, output):
            logits = output[0] if isinstance(output, tuple) else output
            rdev = self._router_device()
            probs = torch.softmax(logits.detach().to(device=rdev, dtype=torch.float32), dim=-1)
            probs = probs.view(self._x.shape[0], self._x.shape[1],
                               self.cfg.num_experts)
            route = self.router.forward_layer(
                i, self._x, stock_probs=probs,
                irritation_in=self._irr.get(i - 1),
            )
            routed = ~route.skipped
            if not bool(routed.any()):
                self._irr[i] = None
            elif self.cfg.per_token_irritation:
                self._irr[i] = route.irritation.detach() * routed.to(route.irritation.dtype)
            else:
                self._irr[i] = float(route.irritation[routed].detach().mean())
            replacement = None
            if self.mode == "random":
                n_rows = probs.shape[0] * probs.shape[1]
                idx = torch.stack([
                    torch.randperm(self.cfg.num_experts,
                                   generator=self.rng)[:self.cfg.top_k]
                    for _ in range(n_rows)
                ]).view(probs.shape[0], probs.shape[1], self.cfg.top_k)
                scored_w = torch.full(idx.shape[:-1] + (self.cfg.top_k,),
                                      1.0 / self.cfg.top_k, dtype=torch.float32)
                scored_idx = idx
                replacement = (
                    logits,
                    scored_w.to(device=logits.device, dtype=logits.dtype),
                    idx.to(device=logits.device),
                )
            elif self.mode == "replace":
                scored_idx = route.expert_idx[routed]
                scored_w = route.weights[routed]
                replacement = (
                    logits,
                    route.weights.to(device=logits.device, dtype=logits.dtype),
                    route.expert_idx.to(device=logits.device),
                )
            else:  # observe: score the stock committee, replace nothing
                top = torch.topk(probs, self.cfg.top_k, dim=-1)
                scored_w = top.values / top.values.sum(dim=-1, keepdim=True)
                scored_idx = top.indices

            if scored_w.numel():
                self._ent_sum += ev._mean_entropy(scored_w.cpu())
                self._stance_sum += ev._mean_stance_cos(
                    self.router.packs[i], scored_idx.cpu())
                self._stat_n += 1
            return replacement

        return hook

    def finish(self) -> dict:
        """Mean committee entropy / stance cosine over the scored layers."""
        if not self._stat_n:
            return {"h_mean": 0.0, "stance_cos": 1.0}
        return {"h_mean": self._ent_sum / self._stat_n,
                "stance_cos": self._stance_sum / self._stat_n}


def install_hooks(model, harness: ArmHarness) -> list:
    """Wire ``mlp`` pre-hooks and ``mlp.gate`` post-hooks for every layer.

    A forward hook on the gate that *returns* a tuple replaces the gate's
    output, which is exactly the ``(router_logits, router_scores,
    router_indices)`` the sparse block unpacks — so arm dispatch needs no
    change to the checkpoint's code.
    """
    handles = []
    for i, layer in enumerate(_decoder_layers(model)):
        mlp = getattr(layer, "mlp", None)
        gate = getattr(mlp, "gate", None) if mlp is not None else None
        if gate is None:
            for h in handles:
                h.remove()
            raise ValueError(
                f"decoder layer {i} exposes no .mlp.gate; cannot reroute."
            )
        handles.append(mlp.register_forward_pre_hook(harness.pre_hook(i)))
        handles.append(gate.register_forward_hook(harness.gate_hook(i)))
    return handles


def _chunk_loss(model, input_ids: torch.Tensor) -> tuple[float, int]:
    out = model(input_ids)
    logits = out.logits if hasattr(out, "logits") else out
    shift = logits[:, :-1, :].float().reshape(-1, logits.shape[-1])
    labels = input_ids[:, 1:].reshape(-1)
    return float(torch.nn.functional.cross_entropy(shift, labels)), labels.numel()


def run_arm_bench(model, router: LuhmannRouter, cfg: FerdConfig,
                  chunks: list[torch.Tensor], arm: str, seed: int = 0,
                  bench: str = "ppl",
                  *, lora_handles: list | None = None) -> dict:
    """Score one arm + its stock reference; return the verdict-gate metrics.

    When ``lora_handles`` is provided (co-adapted eval), the LoRA hooks are
    temporarily detached during the stock reference pass so ``stock_ppl``
    always measures the untouched base trunk rather than stock routing through
    co-adapted LoRA deltas.
    """
    arm_mode = {"stock_top8": "observe", "random8": "random"}.get(
        arm, "replace")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    tracemalloc.start()
    t0 = time.monotonic()
    with torch.no_grad():
        router.reset_session(reset_ema=True)
        harness = ArmHarness(cfg, router, arm_mode, seed=seed)
        handles = install_hooks(model, harness)
        arm_loss = arm_n = 0
        try:
            for ids in chunks:
                l, n = _chunk_loss(model, ids)
                arm_loss += l * n
                arm_n += n
        finally:
            for h in handles:
                h.remove()
        arm_metrics = harness.finish()

        if arm == "stock_top8":
            stock_ppl = torch.exp(torch.tensor(arm_loss / max(arm_n, 1)))
            stock_metrics = arm_metrics
        else:
            saved_patched: list = []
            if lora_handles:
                from ferd_35b_a3b.lora import ExpertLoRA
                saved_patched = [(ex, attr, getattr(ex, attr))
                                 for ex, attr, _ in lora_handles]
                ExpertLoRA.detach(lora_handles)
            router.reset_session(reset_ema=True)
            sharness = ArmHarness(cfg, router, "observe", seed=seed)
            handles = install_hooks(model, sharness)
            stock_loss = stock_n = 0
            try:
                for ids in chunks:
                    l, n = _chunk_loss(model, ids)
                    stock_loss += l * n
                    stock_n += n
            finally:
                for h in handles:
                    h.remove()
                for ex, attr, patched_fn in saved_patched:
                    setattr(ex, attr, patched_fn)
            stock_metrics = sharness.finish()
            stock_ppl = float(torch.exp(torch.tensor(stock_loss / max(stock_n, 1))))
    elapsed = time.monotonic() - t0
    _, host_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak = (torch.cuda.max_memory_allocated() if torch.cuda.is_available()
            else host_peak)
    return {
        "bench": bench,
        "arm": arm,
        "ppl": float(torch.exp(torch.tensor(arm_loss / max(arm_n, 1)))),
        "stock_ppl": float(stock_ppl) if isinstance(stock_ppl, float)
        else float(stock_ppl),
        "h_mean": arm_metrics["h_mean"],
        "stance_cos": arm_metrics["stance_cos"],
        "peak_mib": peak >> 20,
        "tok_s": arm_n / max(elapsed, 1e-9),
        "n_tokens": arm_n,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="ferd-bench-real")
    p.add_argument("--bench", required=True,
                   help="bench name (injected by the ladder's {arm} slot)")
    p.add_argument("--model", default=DEFAULT_MODEL_ID)
    p.add_argument("--corpus-file", required=True)
    p.add_argument("--eval-tokens", type=int, default=2048)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--offset-bytes", type=int, default=0,
                   help="skip this many corpus bytes: calibration scored the "
                        "prefix, so the eval slice must start past it")
    p.add_argument("--observers", default="checkpoints/observers.safetensors")
    p.add_argument("--coadapt", default=None,
                   help="co-adapted checkpoint (expert LoRA + observers) from "
                        "train_coadapt.py; attached over --observers")
    p.add_argument("--load", choices=("auto", "bf16"), default="auto")
    p.add_argument("--offload-dir", default="offload/")
    p.add_argument("--gpu-budget", type=int, default=18, metavar="GiB")
    p.add_argument("--ram-budget", type=int, default=48, metavar="GiB")
    p.add_argument("--session-memory", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="override LuhmannRouter.session_memory; default aligns "
                        "with train_coadapt (False) when --coadapt is passed "
                        "on V4 arms, True otherwise")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def load_tunings(observers_path: str) -> dict | None:
    """``calibration_tunings.json`` stored next to the observer file, if any.

    Calibration writes the gate/vote scalars beside ``observers.safetensors``;
    an observer pack without them predates the logit-scale fit and must not be
    benched at the config's raw-scale defaults.
    """
    p = Path(observers_path).parent / "calibration_tunings.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def apply_tunings(cfg, arm: str, tunings: dict) -> None:
    """Put the calibrated scalars on the config.

    ``vote_temperature`` matches committee sharpness to the stock router for
    every Luhmann arm; ``tau_silence`` overrides the ``silent_gate`` arm's
    hardcoded dry-run fallback — it is a percentile of standardized clarity,
    not a raw-clarity constant.
    """
    cfg.vote_temperature = float(tunings["vote_temperature"])
    if arm == "luhmann_v4_silent_gate":
        cfg.resonance_threshold = float(tunings["tau_silence"])


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    arm = os.environ.get("FERD_ARM")
    if arm not in ev.ARMS:
        print(f"ferd-bench-real: FERD_ARM={arm!r} is not one of "
              f"{', '.join(ev.ARMS)}; run this through run_eval_arm.py so the "
              "ladder passes the arm in the environment", file=sys.stderr)
        return 2
    if not Path(args.observers).exists():
        print(f"ferd-bench-real: no calibrated observers at {args.observers}; "
              "an uncalibrated committee scores nothing — run calibrate first",
              file=sys.stderr)
        return 2
    if args.coadapt and not Path(args.coadapt).exists():
        print(f"ferd-bench-real: no co-adapted checkpoint at {args.coadapt}; "
              "run train_coadapt.py first (the ladder must not silently score "
              "unadapted experts)", file=sys.stderr)
        return 2
    tunings = None
    if arm != "stock_top8":
        tunings = load_tunings(args.observers)
        if tunings is None:
            print(f"ferd-bench-real: no calibration_tunings.json next to "
                  f"{args.observers}: the {arm} arm votes at observer scale and "
                  "needs the calibrated tau_silence/vote_temperature — rerun "
                  "calibrate (or its --solve-only refit) to produce it",
                  file=sys.stderr)
            return 2

    cfg = FerdConfig.from_pretrained(args.model)
    ev._apply_overrides(cfg, ev.ARMS[arm])
    if tunings is not None:
        apply_tunings(cfg, arm, tunings)
    # Auto-detect compact V5 observer files (no W_q.weight) so arms like
    # stock_top8 and luhmann_v5_blindspot can score compact V5 observer/coadapt
    # checkpoints seamlessly alongside V4 checkpoints.
    if not cfg.compact_observers:
        from safetensors import safe_open
        obs_file = Path(args.observers)
        if obs_file.is_dir():
            obs_file = obs_file / "observers.safetensors"
        if obs_file.is_file() and obs_file.stat().st_size > 0:
            with safe_open(str(obs_file), framework="pt") as sf:
                keys = set(sf.keys())
                if "L0.a_pos" in keys and "L0.W_q.weight" not in keys:
                    cfg.compact_observers = True
                    cfg.nonlinear_distinction = True
                    if "L0.struct_e" in keys:
                        ri = int(sf.get_slice("L0.struct_e").get_shape()[1])
                        cfg.rank_identity = ri
                        cfg.observer_dim = ri
    tokenizer, model = _load_model(args)
    router = LuhmannRouter(cfg)
    router.eval()
    load_observers(args.observers, router)
    if args.session_memory is not None:
        router.session_memory = bool(args.session_memory)
    elif args.coadapt and cfg.fast_memory_mode == "off":
        # Match train_coadapt._make_router regime bit-for-bit on V4 co-adapted arms.
        router.session_memory = False
    dev = (model.get_input_embeddings().weight.device
           if torch.cuda.is_available() else torch.device("cpu"))
    if torch.cuda.is_available():
        router.to(dev)
    lora_handles = None
    if args.coadapt:
        from safetensors import safe_open
        from ferd_35b_a3b.lora import ExpertLoRA, SharedExpertLoRA, load_coadapt
        with safe_open(args.coadapt, framework="pt") as f:
            meta = f.metadata() or {}
        if "vote_temperature" in meta:
            cfg.vote_temperature = float(meta["vote_temperature"])
        if "blind_spot_halt_tol" in meta:
            cfg.blind_spot_halt_tol = float(meta["blind_spot_halt_tol"])
        if "min_active_experts" in meta:
            cfg.min_active_experts = int(meta["min_active_experts"])
        lora = ExpertLoRA(cfg, rank=int(meta.get("rank", 4)),
                          alpha=float(meta.get("alpha", 8.0)))
        shared_lora = None
        if "shared_rank" in meta:
            shared_lora = SharedExpertLoRA(
                cfg,
                rank=int(meta["shared_rank"]),
                alpha=float(meta.get("shared_alpha", 8.0)),
            )
        if torch.cuda.is_available():
            lora.to(dev)
            if shared_lora is not None:
                shared_lora.to(dev)
        layers = _decoder_layers(model)
        step = load_coadapt(args.coadapt, lora, router, layers,
                            attach=False, shared_lora=shared_lora)
        lora_handles = lora.attach(layers)
        if shared_lora is not None:
            lora_handles = lora_handles + shared_lora.attach(layers)
        print(f"ferd-bench-real: attached co-adapted checkpoint "
              f"(step {step}, rank={lora.rank}"
              + (f", shared_rank={shared_lora.rank}" if shared_lora else "")
              + f") from {args.coadapt}", file=sys.stderr)

    if args.offset_bytes == 0 and "calib" in Path(args.corpus_file).name.lower():
        print("ferd-bench-real: WARNING scoring calibration corpus at "
              "offset_bytes=0 (possible in-sample leakage)", file=sys.stderr)
    text = Path(args.corpus_file).read_text(encoding="utf-8")
    raw = text.encode("utf-8")[args.offset_bytes:].decode("utf-8", "ignore")
    ids = torch.tensor(tokenizer(raw, add_special_tokens=False)["input_ids"],
                       dtype=torch.long)
    metrics = run_arm_bench(model, router, cfg,
                            [c.to(dev) for c in
                             _token_chunks(ids, args.eval_tokens, args.seq_len)],
                            arm=arm, seed=args.seed, bench=args.bench,
                            lora_handles=lora_handles)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
