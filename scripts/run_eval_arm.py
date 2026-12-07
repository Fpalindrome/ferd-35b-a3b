#!/usr/bin/env python3
"""Atomic per-arm evaluation ladder for the V4 Luhmannian MoE ablations.

One ablation arm per process. Each arm runs the full eval battery for exactly
one router configuration from :data:`ARMS` and writes its metrics to
``results/<arm>.json`` atomically (temp file + ``os.replace``), so a crashed
run never leaves a half-written metrics file behind.

Two paths:

* ``--dry-run-tiny N`` builds a random-state :class:`LuhmannRouter` at debug
  dims and routes ``N`` synthetic tokens through it on CPU — a plumbing smoke
  of the whole route → metrics → verdict pipeline, no model download, no GPU.
  The loss is deliberately uniform-ish (see :func:`_dispatch_loss`) so ``ppl``
  measures the pipeline, not the model.
* The real path refuses to touch a busy or absent GPU *before* loading
  (``--gpu-max-used-mib`` via ``nvidia-smi``, exit 2 on "GPU busy or absent")
  and caps the pinned-host tier at ``--host-pin-budget-gb`` against the
  config's hard cap. Benchmarks run through an injected runner — a command
  template with a ``{arm}`` slot (``--bench-runner``) whose stdout is one JSON
  metrics object per bench, or any callable via :func:`run_bench` — so the
  ladder itself never imports the model stack.

``--arm all`` fans out one subprocess per arm, passing the parent's
environment (``CUDA_VISIBLE_DEVICES`` included) through untouched.
``--verdict`` applies the offline gate after the metrics are written:
:func:`check_bench_verdict` for a benchmark run, so each bench is gated against
**its own** ``stock_ppl``, and :func:`check_verdict` for the tiny dry-run
metrics. Gate failures exit 1, missing metrics fail closed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import time
import tracemalloc
from dataclasses import fields
from pathlib import Path

import torch
import torch.nn.functional as F

# Script-mode bootstrap: ``python scripts/run_eval_arm.py`` — including the
# ``--arm all`` subprocess fan-out — must find the package from a bare
# checkout even when it is not pip-installed (tests/conftest.py does the same
# for pytest).
_src = str(Path(__file__).resolve().parents[1] / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)

from ferd_35b_a3b.config import DEFAULT_MODEL_ID, FerdConfig
from ferd_35b_a3b.luhmann import LuhmannRouter

# The five ablation arms: name -> config overrides applied over the model's
# FerdConfig. ``expert_selection`` is not a FerdConfig field; it selects the
# dispatch backend in the bench runner / chat harness (random 8-of-256
# uniform selection with the observer stack still scoring clarity/silence).
ARMS: dict[str, dict] = {
    "stock_top8": {"stock_router": True},
    "luhmann_v4_committee40": {},
    "luhmann_v4_silent_gate": {"resonance_threshold": 0.05},
    "luhmann_first_order": {"local_candidates": 8},
    "random8": {"expert_selection": "random"},
    "luhmann_v5_first_order": {
        "compact_observers": True,
        "rank_identity": 64,
        "observer_dim": 64,
        "local_candidates": 8,
        "nonlinear_distinction": True,
        "selection_temperature": 1.0,
        "normalize_memory_updates": True,
    },
    "luhmann_v5_blindspot": {
        "selection_temperature": 1.0,
        "blind_spot_omp": True,
        "per_token_irritation": True,
        "normalize_memory_updates": True,
    },
    "luhmann_v5_autopoietic": {"autopoietic_mode": True},
}

# Benchmark ladder per spec section 5; every bench gets its own subprocess
# invocation through the injected runner. ``mrcr`` needs an explicit context
# length because its cost scales superlinearly. ``ppl`` is the bring-up bench:
# next-token perplexity over a held-out corpus slice — the only ladder entry
# that scores an arm's dispatch end to end without dataset downloads or a
# code sandbox.
BENCH_ARMS: tuple[str, ...] = (
    "mmlu_redux", "gsm8k", "ifeval", "lcb", "humaneval", "mrcr", "ppl",
)

def check_verdict(metrics: dict) -> list[str]:
    """Offline gate: ``ppl <= 1.08*stock_ppl``, ``h_mean >= 0.85``,
    ``stance_cos <= 0.30``, ``peak_mib <= 20480``.

    A missing or ``None`` metric appends ``"<key> missing"`` — the gate fails
    closed; an empty list means the arm passed.
    """
    fails: list[str] = []

    def get(key: str):
        val = metrics.get(key)
        if val is None or (key == "stock_ppl" and val <= 0):
            # A non-positive stock baseline is not a usable reference: treat
            # it exactly like a missing one (fail closed).
            fails.append(f"{key} missing")
            return None
        return val

    ppl = get("ppl")
    stock_ppl = get("stock_ppl")
    h_mean = get("h_mean")
    stance_cos = get("stance_cos")
    peak_mib = get("peak_mib")
    if ppl is not None and stock_ppl is not None and ppl > 1.08 * stock_ppl:
        fails.append(f"ppl {ppl} > 1.08 * stock_ppl {stock_ppl}")
    if h_mean is not None and h_mean < 0.85:
        fails.append(f"h_mean {h_mean} < 0.85")
    if stance_cos is not None and stance_cos > 0.30:
        fails.append(f"stance_cos {stance_cos} > 0.30")
    if peak_mib is not None and peak_mib > 20480:
        fails.append(f"peak_mib {peak_mib} > 20480")
    return fails


def check_bench_verdict(bench_results: dict[str, dict]) -> list[str]:
    """Per-bench verdict gate: every bench carries the full gate against **its
    own** ``stock_ppl``, so one bench's ratio can never be diluted into
    another's (a max-ppl/first-stock aggregate passes a bench that violates
    its own 1.08 ratio). Any bench omitting a gate key fails closed."""
    fails: list[str] = []
    for bench, result in bench_results.items():
        for msg in check_verdict(result):
            fails.append(f"bench {bench}: {msg}")
    return fails


def write_atomic(path: str, obj: dict) -> None:
    """``json.dump`` to ``path + ".tmp"``, fsync, then ``os.replace`` onto the
    final path: readers only ever see a complete metrics file."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def parse_nvidia_smi_used_mib(stdout: str) -> list[int]:
    """Per-GPU ``memory.used`` in MiB from ``nvidia-smi --format=csv,noheader,
    nounits`` output (one integer per line; unparsable lines are skipped)."""
    used: list[int] = []
    for line in stdout.splitlines():
        field = line.split(",")[0].strip()
        if field.lower().endswith("mib"):
            field = field[:-3].strip()
        try:
            used.append(int(field))
        except ValueError:
            continue
    return used


def run_bench(bench: str, runner, *, ctx_len: int | None = None,
              arm: str | None = None) -> dict:
    """Run one benchmark ladder entry through an injected ``runner``.

    ``runner`` is either a callable ``runner(bench, ctx_len=...) -> dict`` (an
    in-process harness on the GPU box, a stub in tests) or a command template:
    a string (``shlex``-split) or sequence of strings in which ``{arm}`` is
    replaced by the bench name and ``{ctx_len}`` by the context length — a
    template carrying ``{ctx_len}`` without one is refused, never fed the
    literal ``"None"``. The command's stdout must be one JSON metrics object.
    When ``arm`` is given it is handed to a subprocess runner through the
    ``FERD_ARM`` environment variable (the template's slots carry only the
    bench name; the arm is the ladder process's own context).
    ``mrcr`` requires ``ctx_len``.
    """
    if bench not in BENCH_ARMS:
        raise ValueError(
            f"unknown bench {bench!r}; expected one of {', '.join(BENCH_ARMS)}"
        )
    if bench == "mrcr" and ctx_len is None:
        raise ValueError("bench 'mrcr' needs a context length: pass --ctx-len")
    if callable(runner):
        result = runner(bench, ctx_len=ctx_len)
    else:
        cmd = (
            [tok.strip('"') for tok in shlex.split(runner, posix=False)]
            if isinstance(runner, str)
            else [str(tok) for tok in runner]
        )
        if any("{ctx_len}" in tok for tok in cmd) and ctx_len is None:
            raise ValueError(
                "bench command template uses {ctx_len} but no context length "
                "was given: pass --ctx-len"
            )
        cmd = [
            tok.replace("{bench}", bench)
            .replace("{arm}", bench)
            .replace("{ctx_len}", str(ctx_len))
            for tok in cmd
        ]
        env = dict(os.environ, FERD_ARM=arm) if arm else None
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            raise RuntimeError(
                f"bench {bench} failed (exit {proc.returncode}): "
                f"{proc.stderr.strip()}"
            )
        result = json.loads(proc.stdout)
    if not isinstance(result, dict):
        raise RuntimeError(
            f"bench {bench} returned {type(result).__name__}, "
            "expected a JSON metrics object"
        )
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="ferd-eval-arm",
        description="Atomic per-arm evaluation ladder for the V4 ablations.",
    )
    p.add_argument("--arm", required=True, choices=[*ARMS, "all"])
    p.add_argument("--model", default=DEFAULT_MODEL_ID)
    p.add_argument("--out-dir", default="results/")
    p.add_argument("--calib-tokens", type=int, default=2048,
                   help="ppl pass length (real path)")
    p.add_argument("--gpu-max-used-mib", type=int, default=3000,
                   help="refuse to load unless a card reports at most this "
                        "much memory used")
    p.add_argument("--host-pin-budget-gb", type=float, default=16.0,
                   help="pinned-host tier budget (safe Windows cap)")
    p.add_argument("--bench-runner", default=None, metavar="CMD",
                   help="real path: command template run once per bench; "
                        "{arm} is replaced by the bench name, {ctx_len} by "
                        "--ctx-len; stdout must be one JSON metrics object")
    p.add_argument("--bench", action="append", choices=BENCH_ARMS,
                   help="run only this bench (repeatable; default all)")
    p.add_argument("--ctx-len", type=int, default=None,
                   help="context length for context-window benches (mrcr)")
    p.add_argument("--verdict", action="store_true",
                   help="apply the verdict gate after writing metrics "
                        "(per-bench for benchmarks); failures exit 1")
    p.add_argument("--dry-run-tiny", type=int, default=0, metavar="N",
                   help="CPU smoke: route N synthetic tokens through a "
                        "random-state router, no model load, no GPU")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def _apply_overrides(cfg: FerdConfig, overrides: dict) -> dict:
    """Apply an arm's overrides onto ``cfg``; keys that are not FerdConfig
    fields (e.g. ``expert_selection``) are returned for the harness/runner."""
    known = {f.name for f in fields(FerdConfig)}
    extra: dict = {}
    if overrides.get("autopoietic_mode"):
        cfg.apply_autopoietic_preset()
    for key, val in overrides.items():
        if key == "autopoietic_mode":
            continue
        if key in known:
            setattr(cfg, key, val)
        else:
            extra[key] = val
    return extra


def _dispatch_loss(
    expert_idx: torch.Tensor, weights: torch.Tensor, n_experts: int
) -> float:
    """Uniform-ish synthetic LM loss of a dispatch decision.

    Treat routing as predicting one of ``n_experts`` slots with
    ``q = 0.95/E + 0.05*scatter(weights)`` against a uniform target: the
    cross-entropy stays within ~1% of ``ln E`` for *any* committee, so arm vs
    stock ppl ratios measure plumbing, not random weights.
    """
    q = torch.full(
        expert_idx.shape[:-1] + (n_experts,), 0.95 / n_experts,
        dtype=torch.float32,
    )
    q.scatter_add_(-1, expert_idx, 0.05 * weights)
    return float(-q.log().mean())


def _mean_entropy(weights: torch.Tensor) -> float:
    """Mean normalized Shannon entropy ``-Σ p ln p / ln k`` of renormalized
    committee weights, on ``[0, 1]`` like the router's own ``irritation``."""
    k = weights.shape[-1]
    p = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    p = p.clamp_min(1e-9)
    return float(-(p * p.log()).sum(dim=-1).mean() / math.log(k))


def _mean_stance_cos(pack, expert_idx: torch.Tensor) -> float:
    """Mean off-diagonal cosine between elected committee stances."""
    stance = F.normalize(pack.a_pos.float(), dim=-1)[expert_idx.reshape(-1)]
    stance = stance.reshape(-1, expert_idx.shape[-1], stance.shape[-1])
    cos = stance @ stance.transpose(-1, -2)
    eye = torch.eye(cos.shape[-1], dtype=torch.bool)
    return float(cos[:, ~eye].mean())


def _run_dry_tiny(args: argparse.Namespace, overrides: dict) -> int:
    torch.manual_seed(args.seed)
    cfg = FerdConfig(
        num_hidden_layers=4, hidden_size=32, num_experts=16,
        moe_intermediate_size=8, rank_identity=8, observer_dim=8, top_k=4,
    )
    _apply_overrides(cfg, overrides)
    router = LuhmannRouter(cfg)
    router.eval()

    n_tokens = args.dry_run_tiny
    # Debug-dim random packs make a trilinear clarity form an order of
    # magnitude smaller than a trained model's; scale the synthetic hidden
    # states so the silent-gate arm (threshold 0.05) routes most tokens and
    # silences a tail — the smoke then exercises dispatch *and* skip masking.
    x_scale = 4.0
    stock_probs = torch.softmax(
        torch.randn(1, n_tokens, cfg.num_experts), dim=-1
    )
    tracemalloc.start()
    t0 = time.monotonic()
    with torch.no_grad():
        arm_loss = stock_loss = 0.0
        h_mean = sc_sum = sc_n = 0.0
        irritation = None
        for layer in range(cfg.num_hidden_layers):
            x = torch.randn(1, n_tokens, cfg.hidden_size) * x_scale
            route = router.forward_layer(
                layer, x, stock_probs=stock_probs, irritation_in=irritation
            )
            # LayerRoute contract: a silent row's irritation is the
            # pre-zeroing committee entropy, so chain it forward masked,
            # exactly like weights/expert_idx; an all-silent grid hands
            # no irritation to the next layer.
            routed_rows = ~route.skipped
            if not bool(routed_rows.any()):
                irritation = None
            elif cfg.per_token_irritation:
                irritation = route.irritation.detach() * routed_rows.to(route.irritation.dtype)
            else:
                irritation = route.irritation[routed_rows].mean()
            arm_loss += _dispatch_loss(route.expert_idx, route.weights,
                                       cfg.num_experts)
            top = torch.topk(stock_probs, cfg.top_k, dim=-1)
            sw = top.values / top.values.sum(dim=-1, keepdim=True)
            stock_loss += _dispatch_loss(top.indices, sw, cfg.num_experts)
            routed = route.weights[~route.skipped]
            if routed.numel():
                h_mean += _mean_entropy(routed)
                sc_sum += _mean_stance_cos(router.packs[layer],
                                           route.expert_idx[~route.skipped])
                sc_n += 1
    elapsed = time.monotonic() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    n_layers = cfg.num_hidden_layers
    return _finish(args, {
        "arm": args.arm,
        "ppl": math.exp(arm_loss / n_layers),
        "stock_ppl": math.exp(stock_loss / n_layers),
        "h_mean": h_mean / n_layers,
        "stance_cos": sc_sum / sc_n if sc_n else 1.0,
        "peak_mib": peak >> 20,
        "tok_s": n_tokens / max(elapsed, 1e-9),
    })


def _query_free_gpu(max_used_mib: int) -> bool:
    """True iff nvidia-smi answers and at least one card is under the cap."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True,
        )
    except OSError:
        return False
    if proc.returncode != 0:
        return False
    used = parse_nvidia_smi_used_mib(proc.stdout)
    return bool(used) and min(used) <= max_used_mib


def _run_real(args: argparse.Namespace, overrides: dict) -> int:
    if not torch.cuda.is_available() or not _query_free_gpu(
        args.gpu_max_used_mib
    ):
        print(
            f"ferd-eval-arm: GPU busy or absent (need a visible CUDA card "
            f"with <= {args.gpu_max_used_mib} MiB used, or --dry-run-tiny N "
            "for a CPU smoke run)",
            file=sys.stderr,
        )
        return 2
    cfg = FerdConfig.from_pretrained(args.model)
    if args.host_pin_budget_gb > cfg.host_pin_hard_cap_gb:
        print(
            f"ferd-eval-arm: host pin budget {args.host_pin_budget_gb} GiB "
            f"exceeds the {cfg.host_pin_hard_cap_gb} GiB hard cap",
            file=sys.stderr,
        )
        return 2
    cfg.host_pin_budget_gb = args.host_pin_budget_gb
    _apply_overrides(cfg, overrides)

    if not args.bench_runner:
        print(
            "ferd-eval-arm: the real path needs --bench-runner: a command "
            "template (stdout: one JSON metrics object per bench) run once "
            "per bench with {arm} replaced",
            file=sys.stderr,
        )
        return 2
    runner = args.bench_runner  # string template; run_bench shlex-splits it
    benches = args.bench or list(BENCH_ARMS)
    if "mrcr" in benches and args.ctx_len is None:
        print(
            "ferd-eval-arm: bench mrcr is on the ladder but --ctx-len is "
            "not set; pass --ctx-len or exclude it with --bench",
            file=sys.stderr,
        )
        return 2

    results: dict[str, dict] = {}
    for bench in benches:
        try:
            results[bench] = run_bench(bench, runner, ctx_len=args.ctx_len,
                                       arm=args.arm)
        except (ValueError, RuntimeError, json.JSONDecodeError) as err:
            print(f"ferd-eval-arm: {err}", file=sys.stderr)
            return 2

    metrics = {"arm": args.arm, "model": args.model, "benches": results}
    return _finish(args, metrics, bench_results=results)


def _finish(
    args: argparse.Namespace, metrics: dict,
    bench_results: dict[str, dict] | None = None,
) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_atomic(str(out_dir / f"{args.arm}.json"), metrics)
    print(json.dumps(metrics, indent=2))
    if args.verdict:
        fails = (
            check_bench_verdict(bench_results)
            if bench_results is not None
            else check_verdict(metrics)
        )
        if fails:
            for fail in fails:
                print(f"ferd-eval-arm: verdict FAIL: {fail}", file=sys.stderr)
            return 1
    return 0


def _fanout(argv: list[str]) -> int:
    """``--arm all``: one subprocess per arm, parent env (CUDA_VISIBLE_DEVICES
    included) untouched; any child failing aggregates to exit 1."""
    rest: list[str] = []
    skip = False
    for tok in argv:
        if skip:
            skip = False
            continue
        if tok == "--arm":
            skip = True
            continue
        if tok.startswith("--arm="):
            continue
        rest.append(tok)
    rc = 0
    for arm in ARMS:
        cmd = [sys.executable, os.path.abspath(__file__), "--arm", arm, *rest]
        if subprocess.run(cmd, env=os.environ).returncode != 0:
            rc = 1
    return rc


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    if args.arm == "all":
        return _fanout(argv)
    if args.dry_run_tiny:
        return _run_dry_tiny(args, ARMS[args.arm])
    return _run_real(args, ARMS[args.arm])


if __name__ == "__main__":
    raise SystemExit(main())
