#!/usr/bin/env python3
"""Leakage-free mixed Chat + Prose + Code corpus builder for V7 KL distillation.

Fixes V6's raw-text/code bias by mixing Qwen4-formatted chat/instruction
dialogues (50%), encyclopedic prose (30%, WikiText train split only), and
Python code/coding Q&A (20%) while enforcing **zero 64-character overlap** with
every held-out evaluation file (``data/wikitext2_test.txt`` and
``data/holdout_corpus.txt``).
"""
from __future__ import annotations

import argparse
import inspect
import json
import random
import sys
from pathlib import Path


def format_chat_dialogue(
    messages: list[dict[str, str]],
    *,
    system_prompt: str = "Reasoning effort is set to off.",
) -> str:
    """Format a user/assistant dialogue in Qwen4's exact non-thinking chat layout."""
    parts = [f"<|im_start|>system\n{system_prompt}<|im_end|>"]
    for msg in messages:
        role = msg.get("role", "").strip().lower()
        content = (msg.get("content") or "").strip()
        if not content or role not in ("user", "assistant"):
            continue
        if role == "assistant":
            parts.append(f"<|im_start|>assistant\n<think></think>{content}<|im_end|>")
        else:
            parts.append(f"<|im_start|>user\n{content}<|im_end|>")
    return "\n".join(parts) + "\n"


def _holdout_shingles(holdout_paths: list[Path], window: int = 64, stride: int = 16) -> set[str]:
    shingles: set[str] = set()
    for path in holdout_paths:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        n = len(text)
        for i in range(0, max(0, n - window + 1), stride):
            shingles.add(text[i : i + window])
    return shingles


def segment_leaks(segment: str, shingles: set[str], window: int = 64) -> bool:
    """Return True if ``segment`` shares any ``window``-char shingle with holdouts."""
    if not shingles or len(segment) < window:
        return False
    for i in range(0, len(segment) - window + 1):
        if segment[i : i + window] in shingles:
            return True
    return False


def verify_no_leakage(
    train_text: str,
    holdout_paths: list[Path],
    *,
    window: int = 64,
    stride: int = 16,
) -> int:
    """Count overlapping ``window``-char shingles between ``train_text`` and holdouts."""
    shingles = _holdout_shingles(holdout_paths, window=window, stride=stride)
    if not shingles:
        return 0
    hits = 0
    for i in range(0, max(0, len(train_text) - window + 1)):
        if train_text[i : i + window] in shingles:
            hits += 1
    return hits


def mix_segments(
    chat_segs: list[str],
    prose_segs: list[str],
    code_segs: list[str],
    *,
    target_chars: int,
    chat_frac: float = 0.50,
    prose_frac: float = 0.30,
    code_frac: float = 0.20,
    holdout_paths: list[Path] | None = None,
    seed: int = 42,
) -> tuple[str, dict]:
    """Interleave filtered segments to hit ``target_chars`` at the requested domain mix."""
    rng = random.Random(seed)
    shingles = _holdout_shingles(holdout_paths or [], window=64, stride=16)

    def _take(segs: list[str], budget: int) -> tuple[list[str], int, int]:
        pool = list(segs)
        rng.shuffle(pool)
        kept: list[str] = []
        used = 0
        dropped = 0
        for s in pool:
            s = s.strip()
            if len(s) < 64:
                continue
            if segment_leaks(s, shingles):
                dropped += 1
                continue
            kept.append(s)
            used += len(s) + 2
            if used >= budget:
                break
        return kept, used, dropped

    c_keep, c_chars, c_drop = _take(chat_segs, int(target_chars * chat_frac))
    p_keep, p_chars, p_drop = _take(prose_segs, int(target_chars * prose_frac))
    k_keep, k_chars, k_drop = _take(code_segs, int(target_chars * code_frac))

    combined = c_keep + p_keep + k_keep
    rng.shuffle(combined)
    text = "\n\n".join(combined) + "\n"
    stats = {
        "total_chars": len(text),
        "approx_tokens": len(text) // 4,
        "chat_segments": len(c_keep),
        "chat_chars": c_chars,
        "prose_segments": len(p_keep),
        "prose_chars": p_chars,
        "code_segments": len(k_keep),
        "code_chars": k_chars,
        "dropped_for_leakage": c_drop + p_drop + k_drop,
    }
    return text, stats


def _load_hf_chat(max_examples: int = 12000) -> list[str]:
    from datasets import load_dataset

    out: list[str] = []
    # 1. General chat / instruction dialogues
    chat_sources = [
        ("HuggingFaceTB/smoltalk", "all", "train"),
        ("yahma/alpaca-cleaned", None, "train"),
    ]
    for ds_name, cfg_name, split in chat_sources:
        try:
            ds = (
                load_dataset(ds_name, cfg_name, split=split, streaming=True)
                if cfg_name
                else load_dataset(ds_name, split=split, streaming=True)
            )
            for row in ds:
                if "messages" in row and isinstance(row["messages"], list):
                    s = format_chat_dialogue(row["messages"])
                elif "instruction" in row and "output" in row:
                    inp = (row.get("input") or "").strip()
                    user_msg = f"{row['instruction'].strip()}\n\n{inp}".strip()
                    s = format_chat_dialogue(
                        [
                            {"role": "user", "content": user_msg},
                            {"role": "assistant", "content": row["output"].strip()},
                        ]
                    )
                else:
                    continue
                if 120 <= len(s) <= 8000:
                    out.append(s)
                if len(out) >= max_examples:
                    break
            if out:
                print(f"Loaded {len(out)} chat dialogues from {ds_name}", flush=True)
                break
        except Exception as exc:
            print(f"Skipping {ds_name}: {exc}", file=sys.stderr, flush=True)

    # 2. Math reasoning Q&A (GSM8K train split only)
    try:
        gsm = load_dataset("openai/gsm8k", "main", split="train")
        added = 0
        for row in gsm:
            s = format_chat_dialogue(
                [
                    {"role": "user", "content": row["question"].strip()},
                    {"role": "assistant", "content": row["answer"].strip()},
                ]
            )
            out.append(s)
            added += 1
            if added >= 2500:
                break
        print(f"Loaded {added} math dialogues from openai/gsm8k (train)", flush=True)
    except Exception as exc:
        print(f"Skipping openai/gsm8k: {exc}", file=sys.stderr, flush=True)

    return out


def _load_hf_prose(max_chars: int = 12_000_000) -> list[str]:
    from datasets import load_dataset

    out: list[str] = []
    used = 0
    for cfg_name in ("wikitext-103-raw-v1", "wikitext-2-raw-v1"):
        try:
            ds = load_dataset("Salesforce/wikitext", cfg_name, split="train", streaming=True)
            buf: list[str] = []
            buf_len = 0
            for row in ds:
                line = (row.get("text") or "").strip()
                if not line:
                    continue
                buf.append(line)
                buf_len += len(line) + 1
                if buf_len >= 1800:
                    seg = "\n".join(buf)
                    out.append(seg)
                    used += len(seg)
                    buf, buf_len = [], 0
                    if used >= max_chars:
                        break
            if out:
                print(f"Loaded {len(out)} prose blocks ({used:,} chars) from {cfg_name} (train)", flush=True)
                break
        except Exception as exc:
            print(f"Skipping Salesforce/wikitext/{cfg_name}: {exc}", file=sys.stderr, flush=True)
    return out


def _load_python_code(max_chars: int = 8_000_000) -> list[str]:
    out: list[str] = []
    used = 0
    # 1. Coding Q&A from MBPP train split (if available)
    try:
        from datasets import load_dataset

        mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
        added = 0
        for row in mbpp:
            prompt = (row.get("prompt") or row.get("text") or "").strip()
            code = (row.get("code") or "").strip()
            if prompt and code:
                s = format_chat_dialogue(
                    [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": f"```python\n{code}\n```"},
                    ]
                )
                out.append(s)
                used += len(s)
                added += 1
        print(f"Loaded {added} coding dialogues from mbpp (train)", flush=True)
    except Exception as exc:
        print(f"Skipping mbpp: {exc}", file=sys.stderr, flush=True)

    # 2. Clean Python standard library modules (excluding inspect.py used in Probe B)
    stdlib_dir = Path(inspect.getfile(json)).parent.parent
    py_files = sorted(stdlib_dir.glob("*.py"))
    for p in py_files:
        if p.name == "inspect.py":
            continue
        try:
            src = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for i in range(0, len(src), 2400):
            chunk = src[i : i + 2400].strip()
            if len(chunk) >= 200:
                out.append(chunk)
                used += len(chunk)
                if used >= max_chars:
                    break
        if used >= max_chars:
            break
    print(f"Loaded {len(out)} total code segments ({used:,} chars)", flush=True)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="ferd-build-v7-corpus")
    p.add_argument("--out", default="data/v7_train_corpus.txt")
    p.add_argument("--target-tokens", type=int, default=6_000_000,
                   help="approximate token target (~4 chars/token; 6M tok ≈ 1,500 steps @ 4096 tok/step)")
    p.add_argument("--chat-frac", type=float, default=0.50)
    p.add_argument("--prose-frac", type=float, default=0.30)
    p.add_argument("--code-frac", type=float, default=0.20)
    p.add_argument("--holdout", action="append", default=[],
                   help="held-out eval file(s) to guarantee zero 64-char overlap against")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    holdouts = [Path(h) for h in (args.holdout or ["data/wikitext2_test.txt", "data/holdout_corpus.txt"])]
    target_chars = int(args.target_tokens) * 4

    chat_segs = _load_hf_chat()
    prose_segs = _load_hf_prose(max_chars=int(target_chars * args.prose_frac * 1.5))
    code_segs = _load_python_code(max_chars=int(target_chars * args.code_frac * 1.5))
    if not (chat_segs or prose_segs or code_segs):
        print("ferd-build-v7-corpus: failed to load any source segments", file=sys.stderr)
        return 2

    text, stats = mix_segments(
        chat_segs,
        prose_segs,
        code_segs,
        target_chars=target_chars,
        chat_frac=args.chat_frac,
        prose_frac=args.prose_frac,
        code_frac=args.code_frac,
        holdout_paths=holdouts,
        seed=args.seed,
    )
    leaks = verify_no_leakage(text, holdouts)
    if leaks > 0:
        print(f"ferd-build-v7-corpus: ERROR {leaks} leakage windows survived filtering!", file=sys.stderr)
        return 1
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    stats["out"] = str(out_path)
    stats["verified_holdout_leaks"] = leaks
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
