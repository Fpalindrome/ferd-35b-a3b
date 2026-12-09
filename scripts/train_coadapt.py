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
import os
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

# hub fla kernels JIT-fail on this Windows box; reference ops match all
# prior calib/bench runs (the hub variants fell back anyway).
os.environ.setdefault("USE_HUB_KERNELS", "NO")
# large per-layer onloads (1 GiB blocks) fragment the pool; the GC threshold
# lets the allocator reclaim cached segments instead of dying on contiguous
# requests (expandable_segments is unsupported on Windows).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF",
                      "garbage_collection_threshold:0.6")

import run_eval_arm as ev
from bench_real import apply_tunings, load_tunings
from calibrate import _decoder_layers, _load_model
from ferd_35b_a3b.config import DEFAULT_MODEL_ID, FerdConfig
from ferd_35b_a3b.lora import (ExpertLoRA, SharedExpertLoRA, chunked_ce,
                               chunked_ce_kl, cosine_scale, load_coadapt,
                               pole_orthogonality_loss, save_coadapt)
from ferd_35b_a3b.luhmann import LuhmannRouter
from ferd_35b_a3b.ridge import load_observers

TRAIN_ARM = "luhmann_v4_committee40"


def _make_router(cfg: FerdConfig, observers_path: str | None,
                 device: torch.device) -> LuhmannRouter:
    """Build the router for the training regime, pinned to **eval** mode.

    Round-2 ruling: training must score through exactly the router state the
    ladder scores, and a micro-batch must not mutate the memory hierarchy it
    is fitting. Audit correction: ``forward_layer`` writes ``rel_mem``/
    ``ema_win`` in *both* modes (only the Senate feed is training-gated), so
    the eval pin alone does not freeze them; ``session_memory = False``
    does. The pin also keeps the Senate's ``_last_rep`` autograd graph from
    being captured. Poles keep their gradient path either way.
    """
    router = LuhmannRouter(cfg)
    if observers_path is not None:
        load_observers(observers_path, router)
    router.to(device)
    # Observer co-tuning touches only the pole matrices, exactly what the
    # closed-form calibration fits; W_q/W_id are 335M of the pack's 407M
    # parameters and freezing them keeps ~5 GiB of optimizer state (plus its
    # WDDM commit mirror) off a 24 GB card mid-backprop.
    for p_ in router.parameters():
        p_.requires_grad_(False)
    for pack in router.packs:
        pack.a_pos.requires_grad_(True)
        pack.a_neg.requires_grad_(True)
        # Compact V5 deliberation heads (~2.5 MiB total) train cheaply alongside poles.
        for sub_name in ("delib_W_st", "delib_W_id", "delib_W_q", "delib_W_k"):
            sub = getattr(pack, sub_name, None)
            if sub is not None:
                sub.weight.requires_grad_(True)
    router.eval()
    router.session_memory = False
    return router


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
        # ladder-comparable health metrics, same accumulation as the bench
        # ArmHarness (mean entropy of the routed weight rows, mean off-diag
        # stance cosine of the pack's active poles).
        self._ent_sum = self._stance_sum = 0.0
        self._stat_n = 0
        self._logged_layers: set[int] = set()

    def begin_micro(self) -> None:
        """Reset per-micro-batch layer tracking so gradient-checkpoint recompute
        never double-counts ``h_mean`` / ``stance_cos``."""
        self._logged_layers.clear()
        self._irr.clear()

    def pop_metrics(self) -> dict:
        if not self._stat_n:
            return {"h_mean": 0.0, "stance_cos": 1.0, "stat_n": 0}
        out = {"h_mean": self._ent_sum / self._stat_n,
               "stance_cos": self._stance_sum / self._stat_n,
               "stat_n": self._stat_n}
        self._ent_sum = self._stance_sum = 0.0
        self._stat_n = 0
        return out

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
            if not bool(routed.any()):
                self._irr[i] = None
            elif self.cfg.per_token_irritation:
                self._irr[i] = route.irritation.detach() * routed.to(route.irritation.dtype)
            else:
                self._irr[i] = float(route.irritation[routed].detach().mean())
            if i not in self._logged_layers:
                self._logged_layers.add(i)
                with torch.no_grad():
                    scored_w = route.weights[routed]
                    scored_idx = route.expert_idx[routed]
                    if scored_w.numel():
                        self._ent_sum += ev._mean_entropy(scored_w)
                        self._stance_sum += ev._mean_stance_cos(
                            self.router.packs[i], scored_idx)
                        self._stat_n += 1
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


def _mem_report() -> str:
    """Host RAM/commit + CUDA usage, for diagnosing silent kills."""
    import ctypes

    class STAT(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    s = STAT()
    s.dwLength = ctypes.sizeof(STAT)
    k32 = ctypes.windll.kernel32 if hasattr(ctypes, "windll") else None
    if k32 is not None and k32.GlobalMemoryStatusEx(ctypes.byref(s)):
        gib = 2 ** 30
        phys = (s.ullAvailPhys / gib, s.ullTotalPhys / gib)
        commit = (s.ullAvailPageFile / gib, s.ullTotalPageFile / gib)
        cuda = ""
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            cuda = f" gpu {free >> 20}MiB free / {total >> 20}MiB"
        return (f"mem: phys {phys[0]:.1f}/{phys[1]:.1f} GiB "
                f"commit {commit[0]:.1f}/{commit[1]:.1f} GiB{cuda}")
    return "mem: n/a"


def _start_mem_thread(interval: float = 10.0):
    import threading

    def loop():
        while True:
            time.sleep(interval)
            try:
                print(_mem_report(), flush=True)
            except Exception:
                pass

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return t


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="ferd-coadapt")
    p.add_argument("--model", default=DEFAULT_MODEL_ID)
    p.add_argument("--arm", default=TRAIN_ARM, choices=list(ev.ARMS),
                   help="routing arm to co-adapt (default luhmann_v4_committee40)")
    p.add_argument("--corpus-file", required=True)
    p.add_argument("--observers", default="checkpoints/observers.safetensors")
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--smoke", action="store_true",
                   help="3 steps + one checkpoint: WDDM memory smoke test")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--micro-batch-size", type=int, default=1,
                   help="chunks packed per forward/backward micro-batch "
                        "(e.g. 4 with --grad-accum 2 keeps 4096 tok/step "
                        "while cutting PCIe offload transfers 4x)")
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--optim", choices=("adamw", "adamw8bit"), default="adamw",
                   help="optimizer backend; adamw8bit (bitsandbytes) saves "
                        "~2.6 GiB on rank-8 LoRA states")
    p.add_argument("--lr-lora", type=float, default=1e-4)
    p.add_argument("--lr-obs", type=float, default=5e-6)
    p.add_argument("--lr-delib", type=float, default=5e-5,
                   help="learning rate for compact V5/V6 double-contingency "
                        "deliberation heads (delib_W_*)")
    p.add_argument("--lora-rank", type=int, default=4)
    p.add_argument("--lora-alpha", type=float, default=8.0)
    p.add_argument("--shared-lora-rank", type=int, default=0,
                   help="optional rank for SharedExpertLoRA on mlp.shared_expert "
                        "(0=off; 4 adds <5 MiB)")
    p.add_argument("--shared-lora-alpha", type=float, default=8.0)
    p.add_argument("--teacher-logits", default=None, metavar="PATH",
                   help="optional offline Top-K stock teacher cache from "
                        "cache_teacher_logits.py for CE + KL distillation")
    p.add_argument("--kl-beta", type=float, default=0.5,
                   help="weight on sparse Top-K KL loss when --teacher-logits is set")
    p.add_argument("--kl-temp", type=float, default=1.0,
                   help="softmax temperature for sparse Top-K KL distillation")
    p.add_argument("--vote-temperature", type=float, default=None,
                   help="override calibration_tunings vote_temperature "
                        "(e.g. 2.0 for V5/V7 nonlinear_distinction so committee "
                        "weights keep sharp h_mean ~ 0.93 instead of flat 0.996)")
    p.add_argument("--blind-spot-halt-tol", type=float, default=0.0,
                   help="optional Pillar 2b blind-spot early-halting tolerance "
                        "during training (0.0=off; e.g. 0.90–0.94)")
    p.add_argument("--min-active-experts", type=int, default=4,
                   help="minimum active experts when --blind-spot-halt-tol > 0")
    p.add_argument("--pole-ortho-beta", type=float, default=0.0,
                   help="optional Luhmannian observer-pole orthogonality "
                        "regularizer weight (0.0=off; e.g. 0.05 prevents "
                        "rank-1 a_pos drift over 1,000+ steps)")
    p.add_argument("--empty-cache-between-micros",
                   action=argparse.BooleanOptionalAction, default=True,
                   help="call torch.cuda.empty_cache() between grad-accum "
                        "micros (needed under 24 GiB offload; pass "
                        "--no-empty-cache-between-micros on 80 GiB cards)")
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--save-prefix", default="results/coadapt")
    p.add_argument("--resume-coadapt", default=None, metavar="PATH",
                   help="warm-start LoRA deltas + observer poles from a "
                        "save_coadapt checkpoint (round 2 chains from the "
                        "round-1 step-150 file)")
    p.add_argument("--step-offset", type=int, default=0,
                   help="label/save global steps as step_offset+step so a "
                        "resumed phase's checkpoints keep unique names "
                        "(coadapt_r2_step225/300)")
    p.add_argument("--offset-bytes", type=int, default=0)
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="activation checkpointing; required under offload "
                        "(grad-mode eval silently builds the full graph: "
                        "~1.7 GiB of expert weights pinned per layer)")
    p.add_argument("--load", choices=("auto", "bf16"), default="auto")
    p.add_argument("--offload-dir", default="offload/")
    p.add_argument("--gpu-budget", type=int, default=6, metavar="GiB",
                   help="device_map resident-weights cap; measured: 8 GiB "
                        "placement peaks 21,547 MiB (over the 21,500 gate), "
                        "6 GiB peaks 19,925 MiB with 1.5 GiB headroom at "
                        "~9.3 min/step (smoke8)")
    p.add_argument("--ram-budget", type=int, default=48, metavar="GiB",
                   help="resident-weights cap; 48 is the bench-proven "
                        "placement (only the 40 GB ngram PLE table goes to "
                        "disk) — lowering it pushes more layers into disk "
                        "offload, whose meta placeholders break backward")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    if args.smoke:
        args.steps = 3
        args.save_every = 3
    return args


def main(argv: list[str] | None = None) -> int:
    import faulthandler
    faulthandler.enable()  # native access violations -> Python stack in stderr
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
    ev._apply_overrides(cfg, ev.ARMS[args.arm])
    apply_tunings(cfg, args.arm, tunings)
    if args.vote_temperature is not None:
        cfg.vote_temperature = float(args.vote_temperature)
    if args.blind_spot_halt_tol > 0.0:
        cfg.blind_spot_halt_tol = float(args.blind_spot_halt_tol)
        cfg.min_active_experts = int(args.min_active_experts)

    tokenizer, model = _load_model(args)
    layers = _decoder_layers(model)
    dev = (model.get_input_embeddings().weight.device
           if torch.cuda.is_available() else torch.device("cpu"))

    for p_ in model.parameters():
        p_.requires_grad_(False)
    # train mode: activation checkpointing only wraps layers while
    # ``module.training`` is True; in eval mode the full autograd graph is
    # kept and every offloaded layer's weights stay pinned on the GPU
    # (~1.7 GiB/layer measured). dropout is 0.0 in this architecture.
    model.train()
    if args.grad_ckpt:
        # reentrant: pass-1 runs the layer under no_grad. Non-reentrant keeps
        # the autograd graph's saved tensors alive, which pins every
        # offloaded layer's freshly onloaded weights on the GPU
        # (~1.5 GiB/layer measured; fwd died at 69 GiB on this 24 GiB card).
        model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": True})
        model.enable_input_require_grads()
    if torch.cuda.is_available():
        # card is ours for the run; leave ~1.2 GiB for driver/WDDM overhead
        torch.cuda.set_per_process_memory_fraction(0.95)

    router = _make_router(cfg, args.observers, dev)
    pole_trainable: list[torch.nn.Parameter] = []
    delib_trainable: list[torch.nn.Parameter] = []
    for pack in router.packs:
        if pack.a_pos.requires_grad:
            pole_trainable.append(pack.a_pos)
        if pack.a_neg.requires_grad:
            pole_trainable.append(pack.a_neg)
        for sub_name in ("delib_W_st", "delib_W_id", "delib_W_q", "delib_W_k"):
            sub = getattr(pack, sub_name, None)
            if sub is not None and sub.weight.requires_grad:
                delib_trainable.append(sub.weight)
    lora = ExpertLoRA(cfg, rank=args.lora_rank, alpha=args.lora_alpha)
    lora.to(dev)
    shared_lora = (
        SharedExpertLoRA(cfg, rank=args.shared_lora_rank, alpha=args.shared_lora_alpha).to(dev)
        if args.shared_lora_rank > 0 else None
    )
    step0 = args.step_offset
    if args.resume_coadapt:
        if not Path(args.resume_coadapt).exists():
            print(f"ferd-coadapt: no resume checkpoint at "
                  f"{args.resume_coadapt}", file=sys.stderr)
            return 2
        resumed = load_coadapt(args.resume_coadapt, lora, router, layers,
                               attach=False, shared_lora=shared_lora)
        step0 = max(step0, resumed)
        print(f"ferd-coadapt: warm-started from {args.resume_coadapt} "
              f"(step {resumed})", flush=True)
    lora.attach(layers)
    if shared_lora is not None:
        shared_lora.attach(layers)

    lora_params = list(lora.parameters()) + (
        list(shared_lora.parameters()) if shared_lora is not None else []
    )
    param_groups = [
        {"params": lora_params, "lr": args.lr_lora, "name": "lora"},
        {"params": pole_trainable, "lr": args.lr_obs, "name": "obs"},
    ]
    if delib_trainable:
        param_groups.append(
            {"params": delib_trainable, "lr": args.lr_delib, "name": "delib"}
        )
    if args.optim == "adamw8bit":
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(param_groups)
    else:
        opt = torch.optim.AdamW(
            param_groups,
            foreach=False,  # foreach keeps 2x transient buffers; no headroom here
        )

    teacher_cache = None
    if args.teacher_logits:
        if not Path(args.teacher_logits).exists():
            print(f"ferd-coadapt: no teacher logits cache at "
                  f"{args.teacher_logits}", file=sys.stderr)
            return 2
        from safetensors.torch import load_file
        teacher_cache = load_file(args.teacher_logits)
        ids_t = teacher_cache["input_ids"]
        chunks = [ids_t[i].to(torch.long) for i in range(ids_t.shape[0])]
        idx_order = list(range(len(chunks)))
    else:
        text = Path(args.corpus_file).read_text(encoding="utf-8")
        raw = text.encode("utf-8")[args.offset_bytes:].decode("utf-8", "ignore")
        ids = tokenizer(raw, add_special_tokens=False)["input_ids"]
        sl = args.seq_len
        chunks = [torch.tensor(ids[i:i + sl], dtype=torch.long)
                  for i in range(0, len(ids) - sl + 1, sl)]
        idx_order = list(range(len(chunks)))
    if not chunks:
        print(f"ferd-coadapt: corpus yields no {args.seq_len}-token chunk",
              file=sys.stderr)
        return 2

    harness = CoadaptHarness(cfg, router)
    handles = install_coadapt_hooks(model, harness)
    out_dir = Path(args.save_prefix).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    idx_stream = _chunk_cycle(idx_order, args.seed)
    t0 = time.monotonic()
    _start_mem_thread()
    print(_mem_report(), flush=True)
    losses: list[float] = []
    shared_n = sum(p_.numel() for p_ in shared_lora.parameters()) if shared_lora else 0
    mb = max(1, int(args.micro_batch_size))
    ce_chunks = 8 * mb
    print(f"ferd-coadapt: {sum(p_.numel() for p_ in lora.parameters())} lora "
          f"+ {shared_n} shared_lora params, "
          f"{sum(p_.numel() for p_ in router.parameters())} obs "
          f"params, {len(chunks)} corpus chunks, arm {args.arm}, "
          f"mb={mb}xga={args.grad_accum}, optim={args.optim}"
          + (f", kl_beta={args.kl_beta}" if teacher_cache is not None else ""),
          flush=True)
    try:
        for step in range(1, args.steps + 1):
            opt.zero_grad(set_to_none=True)
            router.reset_session(reset_ema=True)
            micro = 0.0
            micro_ce = 0.0
            micro_kl = 0.0
            for m_ in range(args.grad_accum):
                if m_ and args.empty_cache_between_micros and torch.cuda.is_available():
                    # 768 MiB offload onloads interleave with the backward
                    # working set and fragment the pool; step 2 of the smoke
                    # died on a contiguous request with 1.4 GiB free but
                    # split. Reset cached segments between micros.
                    torch.cuda.empty_cache()
                harness.begin_micro()
                batch_ids = [next(idx_stream) for _ in range(mb)]
                x = torch.stack([chunks[ci] for ci in batch_ids], dim=0).to(dev)
                out = model(x)
                if teacher_cache is not None:
                    ti = torch.stack([teacher_cache["topk_idx"][ci] for ci in batch_ids], dim=0)
                    tv = torch.stack([teacher_cache["topk_val"][ci] for ci in batch_ids], dim=0)
                    loss, ce_v, kl_v, _ = chunked_ce_kl(
                        out.logits, x, ti, tv,
                        kl_beta=args.kl_beta, kl_temp=args.kl_temp, chunks=ce_chunks,
                    )
                    micro_ce += ce_v
                    micro_kl += kl_v
                else:
                    loss, _ = chunked_ce(out.logits, x, chunks=ce_chunks)
                    micro_ce += float(loss.detach())
                (loss / args.grad_accum).backward()
                micro += float(loss.detach())
            if args.pole_ortho_beta > 0.0:
                ortho = pole_orthogonality_loss(router)
                (float(args.pole_ortho_beta) * ortho).backward()
            micro /= args.grad_accum
            micro_ce /= args.grad_accum
            micro_kl /= args.grad_accum
            losses.append(micro)
            scale = cosine_scale(step - 1, args.steps)
            lr_map = {"lora": args.lr_lora, "obs": args.lr_obs, "delib": args.lr_delib}
            for g in opt.param_groups:
                g["lr"] = lr_map[g["name"]] * scale
            opt.step()
            peak = (torch.cuda.max_memory_allocated()
                    if torch.cuda.is_available() else 0)
            gstep = step0 + step
            kl_str = f" ce {micro_ce:.4f} kl {micro_kl:.4f}" if teacher_cache is not None else ""
            print(f"step {gstep}/{step0 + args.steps} loss {micro:.4f}{kl_str} "
                  f"lr_lora {opt.param_groups[0]['lr']:.2e} "
                  f"peak_mib {peak >> 20}", flush=True)
            if step % args.save_every == 0:
                m = harness.pop_metrics()
                print(f"  health h_mean {m['h_mean']:.4f} "
                      f"stance_cos {m['stance_cos']:.4f} "
                      f"(over {m['stat_n']} layer-scores)", flush=True)
                cp = f"{args.save_prefix}_step{gstep}.safetensors"
                extra_meta = {
                    "vote_temperature": f"{cfg.vote_temperature:.6f}",
                    "blind_spot_halt_tol": f"{cfg.blind_spot_halt_tol:.6f}",
                    "min_active_experts": str(int(cfg.min_active_experts)),
                }
                save_coadapt(
                    cp, lora, router, gstep,
                    shared_lora=shared_lora, extra_meta=extra_meta,
                )
                print(f"  saved {cp}", flush=True)
    except torch.OutOfMemoryError:
        # allocator's own view: segment pools and live blocks by size class
        print(torch.cuda.memory_summary(), flush=True)
        raise
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        for h in handles:
            try:
                h.remove()
            except Exception:
                pass
    wall = time.monotonic() - t0
    peak_mib = ((torch.cuda.max_memory_allocated() if torch.cuda.is_available()
                 else 0) >> 20)
    print(json.dumps({
        "arm": args.arm, "steps": args.steps,
        "loss_start": losses[0], "loss_end": losses[-1],
        "lora_params": sum(p_.numel() for p_ in lora.parameters()),
        "obs_params": sum(p_.numel() for p_ in router.parameters()),
        "peak_mib": peak_mib, "wall_seconds": wall,
        "tok_s": args.steps * args.grad_accum * mb * args.seq_len / max(wall, 1e-9),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
