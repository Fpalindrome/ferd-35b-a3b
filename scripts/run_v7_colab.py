#!/usr/bin/env python3
"""Turnkey, resumable V7 training + evaluation orchestrator for Colab A100/H100.

Auto-sizes VRAM budget, LoRA rank, and batch size to the visible CUDA device
(80 GiB A100/H100 -> zero PCIe offloading, rank=16 ExpertLoRA + rank=8
SharedExpertLoRA; 40 GiB A100 -> rank=8 + rank=4), builds a leakage-free mixed
Chat (50%) + Prose (30%) + Code (20%) corpus, caches offline Top-32 stock
teacher logits, runs V7 autopoietic co-adaptation with:
  * calibrated sharp ``vote_temperature=2.0`` (fixes V6's flat 6.94 weights)
  * Luhmannian ``pole_ortho_beta=0.05`` (keeps ``stance_cos <= 0.30``)
  * sparse Top-32 KL distillation (``kl_beta=0.5``) + ``lr_delib=5e-5``
and runs the held-out WikiText-2 ladder + 6-prompt side-by-side chat check.

Every stage is idempotent and persists checkpoints directly to ``--work-dir``
(e.g. ``/content/drive/MyDrive/ferd_v7``) so a Colab disconnect never loses work.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def detect_gpu_profile(total_vram_gib: float | None = None) -> dict:
    """Choose safe, high-throughput V7 settings for the available GPU memory."""
    if total_vram_gib is None:
        try:
            import torch

            if torch.cuda.is_available():
                total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            else:
                total_vram_gib = 0.0
        except Exception:
            total_vram_gib = 0.0

    if total_vram_gib >= 70.0:
        return {
            "tier": "80gb_full_vram",
            "gpu_budget": 68,
            "ram_budget": 64,
            "eval_gpu_budget": 72,
            "lora_rank": 16,
            "lora_alpha": 32.0,
            "shared_lora_rank": 8,
            "shared_lora_alpha": 16.0,
            "micro_batch_size": 4,
            "grad_accum": 2,
            "teacher_batch_size": 16,
            "empty_cache_between_micros": False,
        }
    if total_vram_gib >= 35.0:
        return {
            "tier": "40gb_hybrid",
            "gpu_budget": 26,
            "ram_budget": 64,
            "eval_gpu_budget": 34,
            "lora_rank": 8,
            "lora_alpha": 16.0,
            "shared_lora_rank": 4,
            "shared_lora_alpha": 8.0,
            "micro_batch_size": 4,
            "grad_accum": 2,
            "teacher_batch_size": 8,
            "empty_cache_between_micros": True,
        }
    return {
        "tier": "24gb_consumer",
        "gpu_budget": 7,
        "ram_budget": 48,
        "eval_gpu_budget": 18,
        "lora_rank": 8,
        "lora_alpha": 16.0,
        "shared_lora_rank": 4,
        "shared_lora_alpha": 8.0,
        "micro_batch_size": 4,
        "grad_accum": 2,
        "teacher_batch_size": 8,
        "empty_cache_between_micros": True,
    }


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _run(cmd: list[str], *, env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess:
    print(f"\n[{_now()}] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=str(ROOT), env=env, check=check)


def _latest_checkpoint(work_dir: Path, prefix_name: str = "coadapt_v7") -> tuple[int, Path] | None:
    best: tuple[int, Path] | None = None
    for p in work_dir.glob(f"{prefix_name}_step*.safetensors"):
        try:
            st = int(p.stem.rsplit("step", 1)[1])
        except (IndexError, ValueError):
            continue
        if best is None or st > best[0]:
            best = (st, p)
    return best


def _ensure_wikitext2_test(path: Path) -> Path:
    if path.exists() and path.stat().st_size > 100_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n".join(row["text"] for row in ds if row.get("text"))
    path.write_text(text, encoding="utf-8")
    print(f"Downloaded WikiText-2 test split -> {path} ({len(text):,} chars)", flush=True)
    return path


def _ensure_model_snapshot(model_id: str, local_dir: Path | None) -> str:
    if Path(model_id).exists():
        return str(Path(model_id).resolve())
    from huggingface_hub import snapshot_download

    kwargs = {"repo_id": model_id}
    if local_dir is not None:
        local_dir.mkdir(parents=True, exist_ok=True)
        kwargs["local_dir"] = str(local_dir)
    snap = snapshot_download(**kwargs)
    print(f"Model snapshot ready at: {snap}", flush=True)
    return snap


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="ferd-v7-colab")
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B",
                   help="HF model id or pre-downloaded local snapshot directory")
    p.add_argument("--model-cache-dir", default="/content/hf_model",
                   help="local fast-SSD folder for snapshot_download on Colab")
    p.add_argument("--work-dir", default="results/v7",
                   help="persistent directory for checkpoints/logs (e.g. /content/drive/MyDrive/ferd_v7)")
    p.add_argument("--steps", type=int, default=1000,
                   help="total co-adaptation steps (1000 steps @ 4096 tok/step = 4.1M tokens)")
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--vote-temperature", type=float, default=2.5,
                   help="committee weight temperature (2.5 locks h_mean ~ 0.959 matching stock)")
    p.add_argument("--pole-ortho-beta", type=float, default=0.05,
                   help="observer pole orthogonality guard weight")
    p.add_argument("--kl-beta", type=float, default=0.5)
    p.add_argument("--lr-lora", type=float, default=1e-4)
    p.add_argument("--lr-obs", type=float, default=5e-6)
    p.add_argument("--lr-delib", type=float, default=5e-5)
    p.add_argument("--blind-spot-halt-tol", type=float, default=0.0,
                   help="optional blind-spot early-halting tolerance during training (0.0=off)")
    p.add_argument("--observers", default=None,
                   help="optional pre-calibrated V5/V7 observers.safetensors to reuse")
    p.add_argument("--use-hub-kernels", action="store_true",
                   help="enable flash-linear-attention / causal-conv1d kernels on Linux CUDA")
    p.add_argument("--dry-run", action="store_true",
                   help="print resolved GPU profile and commands without executing")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    prof = detect_gpu_profile()
    print(f"Resolved GPU profile: {json.dumps(prof, indent=2)}", flush=True)

    wikitext_test = work_dir / "wikitext2_test.txt"
    if (ROOT / "data/wikitext2_test.txt").exists():
        wikitext_test = ROOT / "data/wikitext2_test.txt"
    corpus_file = work_dir / "v7_train_corpus.txt"
    teacher_cache = work_dir / "v7_teacher_top32.safetensors"
    obs_dir = work_dir / "observers_v7"
    obs_file = Path(args.observers).resolve() if args.observers else (obs_dir / "observers.safetensors")
    save_prefix = work_dir / "coadapt_v7"
    n_chunks = int(args.steps) * prof["micro_batch_size"] * prof["grad_accum"]

    if args.dry_run:
        print(json.dumps({
            "work_dir": str(work_dir),
            "profile": prof,
            "steps": args.steps,
            "teacher_chunks": n_chunks,
            "observers": str(obs_file),
            "save_prefix": str(save_prefix),
        }, indent=2))
        return 0

    base_env = dict(os.environ)
    base_env["PYTHONUNBUFFERED"] = "1"
    base_env["USE_HUB_KERNELS"] = "YES" if args.use_hub_kernels else "NO"

    # Stage 0: Model + WikiText-2 test split
    model_snap = _ensure_model_snapshot(
        args.model,
        Path(args.model_cache_dir) if args.model_cache_dir else None,
    )
    _ensure_wikitext2_test(wikitext_test)

    offline_env = dict(base_env)
    offline_env["HF_HUB_OFFLINE"] = "1"
    offline_env["HF_DATASETS_OFFLINE"] = "1"

    # Stage 1: Leakage-free mixed Chat (50%) + Prose (30%) + Code (20%) corpus
    if not corpus_file.exists():
        target_tokens = max(int(n_chunks * 512 * 1.25), 2_000_000)
        cmd = [
            sys.executable, str(ROOT / "scripts/build_v7_corpus.py"),
            "--out", str(corpus_file),
            "--target-tokens", str(target_tokens),
            "--holdout", str(wikitext_test),
        ]
        if (ROOT / "data/holdout_corpus.txt").exists():
            cmd += ["--holdout", str(ROOT / "data/holdout_corpus.txt")]
        _run(cmd, env=base_env)

    # Stage 2: Compact V7 observer calibration (with held-out val_fraction=0.1 tunings)
    if not obs_file.exists():
        pairs_dir = work_dir / "pairs_v7"
        _run(
            [
                sys.executable, str(ROOT / "scripts/calibrate.py"),
                "--model", model_snap,
                "--corpus-file", str(corpus_file),
                "--pairs-dir", str(pairs_dir),
                "--out-dir", str(obs_dir),
                "--autopoietic",
                "--calib-tokens", "16384",
                "--val-fraction", "0.1",
                "--gpu-budget", str(prof["eval_gpu_budget"]),
                "--ram-budget", str(prof["ram_budget"]),
                "--trust-remote-code",
            ],
            env=offline_env,
        )

    # Stage 3: Offline Top-32 stock teacher logit cache
    if not teacher_cache.exists():
        _run(
            [
                sys.executable, str(ROOT / "scripts/cache_teacher_logits.py"),
                "--model", model_snap,
                "--corpus-file", str(corpus_file),
                "--out", str(teacher_cache),
                "--max-chunks", str(n_chunks),
                "--topk", "32",
                "--batch-size", str(prof["teacher_batch_size"]),
                "--gpu-budget", str(prof["eval_gpu_budget"]),
                "--ram-budget", str(prof["ram_budget"]),
                "--trust-remote-code",
            ],
            env=offline_env,
        )

    # Stage 4: Resumable V7 autopoietic co-adaptation
    resumed = _latest_checkpoint(work_dir)
    start_step = resumed[0] if resumed is not None else 0
    remaining = args.steps - start_step
    if remaining > 0:
        cmd = [
            sys.executable, str(ROOT / "scripts/train_coadapt.py"),
            "--arm", "luhmann_v5_autopoietic",
            "--model", model_snap,
            "--corpus-file", str(corpus_file),
            "--teacher-logits", str(teacher_cache),
            "--kl-beta", str(args.kl_beta),
            "--observers", str(obs_file),
            "--lora-rank", str(prof["lora_rank"]),
            "--lora-alpha", str(prof["lora_alpha"]),
            "--shared-lora-rank", str(prof["shared_lora_rank"]),
            "--shared-lora-alpha", str(prof["shared_lora_alpha"]),
            "--lr-lora", str(args.lr_lora),
            "--lr-obs", str(args.lr_obs),
            "--lr-delib", str(args.lr_delib),
            "--vote-temperature", str(args.vote_temperature),
            "--pole-ortho-beta", str(args.pole_ortho_beta),
            "--blind-spot-halt-tol", str(args.blind_spot_halt_tol),
            "--micro-batch-size", str(prof["micro_batch_size"]),
            "--grad-accum", str(prof["grad_accum"]),
            "--optim", "adamw8bit",
            "--save-prefix", str(save_prefix),
            "--steps", str(remaining),
            "--step-offset", str(start_step),
            "--save-every", str(args.save_every),
            "--gpu-budget", str(prof["gpu_budget"]),
            "--ram-budget", str(prof["ram_budget"]),
            "--trust-remote-code",
        ]
        if not prof["empty_cache_between_micros"]:
            cmd.append("--no-empty-cache-between-micros")
        if resumed is not None:
            cmd += ["--resume-coadapt", str(resumed[1])]
        _run(cmd, env=offline_env)

    # Stage 5: Final held-out WikiText-2 evaluation ladder
    final_ckpt = work_dir / f"coadapt_v7_step{args.steps}.safetensors"
    ladder_dir = work_dir / "final_ladder"
    ladder_dir.mkdir(parents=True, exist_ok=True)
    arms = [
        ("stock_top8", "base", None),
        ("luhmann_v5_first_order", f"step{args.steps}", str(final_ckpt)),
        ("luhmann_v5_blindspot", f"step{args.steps}", str(final_ckpt)),
        ("luhmann_v5_autopoietic", f"step{args.steps}", str(final_ckpt)),
    ]
    rows = []
    for arm, tag, ckpt in arms:
        env = dict(offline_env)
        env["FERD_ARM"] = arm
        cmd = [
            sys.executable, str(ROOT / "scripts/bench_real.py"),
            "--bench", "ppl",
            "--model", model_snap,
            "--corpus-file", str(wikitext_test),
            "--observers", str(obs_file),
            "--gpu-budget", str(prof["eval_gpu_budget"]),
            "--ram-budget", str(prof["ram_budget"]),
            "--trust-remote-code",
        ]
        if ckpt is not None:
            cmd += ["--coadapt", ckpt]
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, check=True)
        m = json.loads(proc.stdout)
        (ladder_dir / f"wikitext2_test_{arm}_{tag}.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        rows.append((arm, tag, m))
        print(f"EVAL {arm:24s} ppl={m['ppl']:.3f} stock={m['stock_ppl']:.3f} h={m['h_mean']:.4f} cos={m['stance_cos']:.4f}", flush=True)

    md = [
        f"### V7 Colab Held-Out Ladder (`wikitext2_test`, {args.steps} steps, rank={prof['lora_rank']}, shared_rank={prof['shared_lora_rank']}, T={args.vote_temperature}, ortho={args.pole_ortho_beta})",
        "",
        "| Arm | Checkpoint | PPL | Stock PPL | Ratio | `h_mean` | `stance_cos` | `peak_mib` | `tok/s` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, tag, m in rows:
        md.append(
            f"| `{arm}` | `{tag}` | **{m['ppl']:.3f}** | {m['stock_ppl']:.3f} | "
            f"{m['ppl'] / max(m['stock_ppl'], 1e-9):.2f}× | {m['h_mean']:.4f} | "
            f"{m['stance_cos']:.4f} | {m['peak_mib']} | {m['tok_s']:.2f} |"
        )
    summary = work_dir / "final_summary.md"
    summary.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nCompleted V7 Colab pipeline! Summary written to {summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
