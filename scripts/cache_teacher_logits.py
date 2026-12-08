#!/usr/bin/env python3
"""Offline sparse Top-K teacher logit cacher for V6 KL co-adaptation.

Runs the frozen base model with native stock routing (zero hooks, no grad,
batched to amortize CPU→GPU layer offload across ``--batch-size`` chunks) over
``--max-chunks`` shuffled ``--seq-len`` chunks from ``--corpus-file``, and
writes paired ``(input_ids, topk_idx, topk_val)`` to one ``safetensors`` file
(``~118 MB`` for 1,200 chunks × 511 positions × Top-32).
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

_here = Path(__file__).resolve().parent
for _p in (str(_here), str(_here.parent / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from calibrate import _load_model
from ferd_35b_a3b.config import DEFAULT_MODEL_ID


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="ferd-cache-teacher")
    p.add_argument("--model", default=DEFAULT_MODEL_ID)
    p.add_argument("--corpus-file", required=True)
    p.add_argument("--out", default="data/v6_teacher_top32.safetensors")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--max-chunks", type=int, default=1200)
    p.add_argument("--topk", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--load", choices=("auto", "bf16"), default="auto")
    p.add_argument("--offload-dir", default="offload/")
    p.add_argument("--gpu-budget", type=int, default=16, metavar="GiB")
    p.add_argument("--ram-budget", type=int, default=48, metavar="GiB")
    p.add_argument("--trust-remote-code", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not torch.cuda.is_available():
        print("ferd-cache-teacher: requires a visible CUDA device", file=sys.stderr)
        return 2

    tokenizer, model = _load_model(args)
    dev = model.get_input_embeddings().weight.device

    text = Path(args.corpus_file).read_text(encoding="utf-8")
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    sl = args.seq_len
    all_chunks = [
        ids[i : i + sl] for i in range(0, len(ids) - sl + 1, sl)
    ]
    rng = random.Random(args.seed)
    rng.shuffle(all_chunks)
    chosen = all_chunks[: args.max_chunks]
    n = len(chosen)
    if n == 0:
        print("ferd-cache-teacher: corpus produced 0 chunks", file=sys.stderr)
        return 2

    input_ids_all = torch.tensor(chosen, dtype=torch.int32)
    topk_idx = torch.empty((n, sl - 1, args.topk), dtype=torch.int32)
    topk_val = torch.empty((n, sl - 1, args.topk), dtype=torch.float16)

    t0 = time.monotonic()
    bs = max(1, args.batch_size)
    print(
        f"ferd-cache-teacher: caching {n} chunks (seq_len={sl}, topk={args.topk}, "
        f"batch_size={bs}) -> {args.out}",
        flush=True,
    )
    with torch.no_grad():
        for start in range(0, n, bs):
            end = min(start + bs, n)
            batch = input_ids_all[start:end].to(device=dev, dtype=torch.long)
            out = model(batch, use_cache=False)
            shift = out.logits[:, :-1, :]
            vals, idx = torch.topk(shift, args.topk, dim=-1)
            topk_idx[start:end] = idx.to(device="cpu", dtype=torch.int32)
            topk_val[start:end] = vals.to(device="cpu", dtype=torch.float16)
            del out, shift, vals, idx
            if (start // bs + 1) % 10 == 0 or end == n:
                dt = max(time.monotonic() - t0, 1e-6)
                tok_s = (end * (sl - 1)) / dt
                peak = torch.cuda.max_memory_allocated() >> 20
                print(
                    f"  cached {end}/{n} chunks ({tok_s:.1f} tok/s, peak_mib={peak})",
                    flush=True,
                )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "input_ids": input_ids_all.contiguous(),
            "topk_idx": topk_idx.contiguous(),
            "topk_val": topk_val.contiguous(),
        },
        str(out_path),
        metadata={
            "corpus": str(args.corpus_file),
            "seq_len": str(sl),
            "topk": str(args.topk),
            "n_chunks": str(n),
            "seed": str(args.seed),
        },
    )
    mb = out_path.stat().st_size / (1024**2)
    print(
        f"ferd-cache-teacher: wrote {out_path} ({mb:.1f} MiB) in "
        f"{time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
