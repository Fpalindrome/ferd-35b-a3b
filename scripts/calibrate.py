#!/usr/bin/env python3
"""Calibrate the dual-pole observer packs closed-form.

Two paths:

* ``--tiny-debug N`` builds an N-layer :class:`LuhmannRouter` at debug dims and
  calibrates it on random hidden states — a CPU smoke run of the whole
  collect → solve → save pipeline, no model download, no GPU.
* The real path hooks every MoE block of ``--model`` on GPU (hidden states at
  the MoE input plus the stock gate's softmax probs), replays ``--corpus-file``
  through it, and calibrates on those per-layer streams. It refuses outright
  without a visible CUDA device.

Every refusal (no CUDA, missing ``--corpus-file``, a checkpoint whose MoE blocks
cannot be hooked) prints one line on stderr and exits **2**; ``0`` on success.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import torch

# hub fla kernels JIT-fail on this Windows box; the reference ops are what
# produced every calib/bench number so far (kernels were previously falling
# back to them anyway with a FutureWarning).
os.environ.setdefault("USE_HUB_KERNELS", "NO")

# Script-mode bootstrap: ``python scripts/calibrate.py`` must find the package
# from a bare checkout even when it is not pip-installed (same as
# run_eval_arm.py and tests/conftest.py).
_src = str(Path(__file__).resolve().parents[1] / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)

from ferd_35b_a3b.config import DEFAULT_MODEL_ID, FerdConfig
from ferd_35b_a3b.luhmann import LuhmannRouter
from ferd_35b_a3b.ridge import calibrate, collect_pairs, save_observers
from safetensors.torch import load_file


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="ferd-calibrate",
        description="Closed-form competence-grounded dual-pole ridge calibration.",
    )
    p.add_argument("--model", default=DEFAULT_MODEL_ID)
    p.add_argument("--calib-tokens", type=int, default=16384,
                   help="tokens per layer to calibrate on (validated range 8192..65536)")
    p.add_argument("--competence-alpha", type=float, default=1.0,
                   help="blend weight on stock router probs vs softmax(clarity), in [0, 1]; "
                        "keep 1.0 - blending an uncalibrated observer's own guess into "
                        "its own teacher contaminates the fit")
    p.add_argument("--lam", type=float, default=1.0,
                   help="ridge penalty (relative to mean squared feature scale)")
    p.add_argument("--pairs-dir", default="pairs_v2/",
                   help="directory for the per-layer pairs cache (layer_{L}.safetensors)")
    p.add_argument("--out-dir", default=".",
                   help="directory for observers.safetensors, struct_e.pt and the report")
    p.add_argument("--senate-refine-steps", type=int, default=0,
                   help="optional 0..200 SGD steps aligning the clarity field "
                        "and senate reps after the closed-form fit")
    p.add_argument("--autopoietic", action="store_true",
                   help="calibrate compact V5 autopoietic observers (~185 MiB) "
                        "with nonlinear distinction and SVD structural identities")
    p.add_argument("--val-fraction", type=float, default=0.0,
                   help="optional trailing fraction (e.g. 0.1) held out of ridge "
                        "to report true val_decision_overlap")
    p.add_argument("--solve-only", action="store_true",
                   help="refit from the cached --pairs-dir without loading any "
                        "model: token count and geometry come from the cache")
    p.add_argument("--corpus-file", default=None,
                   help="calibration corpus text file (real-model path, required there)")
    p.add_argument("--seq-len", type=int, default=512,
                   help="corpus chunk width for forwards and pair streams")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--load", choices=("auto", "bf16"), default="auto",
                   help="real-path checkpoint placement: auto = accelerate "
                        "device_map across GPU, host RAM and --offload-dir "
                        "(disk), the only way a checkpoint larger than VRAM+"
                        "RAM survives; bf16 = full GPU-resident (needs a GPU "
                        "bigger than the checkpoint)")
    p.add_argument("--offload-dir", default="offload/",
                   help="accelerate disk-offload directory for --load auto")
    p.add_argument("--gpu-budget", type=int, default=22, metavar="GiB",
                   help="device_map ceiling for the CUDA device (--load auto)")
    p.add_argument("--ram-budget", type=int, default=48, metavar="GiB",
                   help="device_map ceiling for host RAM (--load auto)")
    p.add_argument("--trust-remote-code", action="store_true",
                   help="allow the checkpoint's own tokenizer implementation "
                        "(required for Qwen4-35B-A3B, which loads its tokenizer "
                        "from tokenization_qwen4.py and needs tiktoken)")
    p.add_argument("--tiny-debug", type=int, default=0, metavar="N",
                   help="CPU smoke: N-layer random-hidden-state calibration, no model load")
    return p.parse_args(argv)


def _token_chunks(rows: torch.Tensor, calib_tokens: int, seq_len: int):
    """Yield the first ``calib_tokens`` rows of ``rows [N, D]`` as ``[1, t, D]``."""
    rows = rows[:calib_tokens]
    for start in range(0, rows.shape[0], seq_len):
        yield rows[start:start + seq_len].unsqueeze(0)


def _refuse(message: str) -> int:
    """Print a refusal on stderr and hand back the exit code the CLI contract
    promises: ``2`` for every refused precondition, never the default ``1``."""
    print(message, file=sys.stderr)
    return 2


def _stream_ngram_table(model_id: str) -> None:
    """Swap Qwen4's n-gram PLE lookup for the sharded-streaming module.

    The checkpoint stores the ~38 GiB table as 128 safetensors shards and
    transformers fuses them with ``torch.cat`` during ``from_pretrained``;
    the shard list + fused copy exceed the host commit charge and the loader
    dies (native AV in accelerate's offload ``__getitem__``). The table is a
    frozen row lookup, so the patched module gathers rows from the shard
    files per forward instead — numerically identical, constant memory.
    """
    from ferd_35b_a3b.ple_stream import load_ngram_index, patch_ngram_streaming

    index, weight_dir = load_ngram_index(model_id)
    if index is None or not any(
        ".ngram_embedding.shard_" in k for k in index.get("weight_map", {})
    ):
        return
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextNGramEmbedding,
    )

    patch_ngram_streaming(Qwen4MoeTextNGramEmbedding, index, weight_dir)
    n = sum(1 for k in index["weight_map"] if ".ngram_embedding.shard_" in k)
    print(f"ple: ngram table streamed from {n} shards ({weight_dir})",
          file=sys.stderr)


def _load_model(args: argparse.Namespace):
    """Tokenizer + checkpoint for the real path, placed per ``--load``.

    ``auto`` lets accelerate spread the checkpoint over the GPU, host RAM and
    ``--offload-dir`` (disk) — a 35B-class checkpoint does not fit in the VRAM
    plus RAM of a workstation, and loading it all-resident would OOM before
    the first forward. ``bf16`` keeps the old all-on-GPU behavior for boxes
    with a card big enough for the whole thing.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer  # GPU path only

    _stream_ngram_table(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model,
                                              trust_remote_code=args.trust_remote_code)
    if args.load == "bf16":
        with torch.no_grad():  # the ~95 GiB sharded ngram PLE table is fused
            model = AutoModelForCausalLM.from_pretrained(args.model,
                                                         dtype=torch.bfloat16)
            model.to("cuda")
    else:
        # no_grad for the load: the sharded ngram table is fused with cat()
        # across ~130 checkpoint shards; under autograd every shard tensor is
        # saved for backward and pins >100 GiB of commit (Windows AV / 1455).
        with torch.no_grad():
            model = AutoModelForCausalLM.from_pretrained(
                args.model,
                dtype=torch.bfloat16,
                device_map="auto",
                max_memory={0: f"{args.gpu_budget}GiB", "cpu": f"{args.ram_budget}GiB"},
                offload_folder=args.offload_dir,
            )
    return tokenizer, model.eval()


def _decoder_layers(model) -> list:
    """Locate the decoder layer list across wrapper shapes (ForCausalLM keeps
    it at ``model.layers``; multimodal wrappers nest it under
    ``language_model``)."""
    backbone = getattr(model, "model", model)
    for cand in (getattr(backbone, "layers", None),
                 getattr(getattr(backbone, "language_model", None), "layers", None),
                 getattr(getattr(model, "language_model", None), "layers", None)):
        if cand is not None:
            return list(cand)
    raise ValueError(
        "no decoder layer list under model.layers / model.language_model.layers")


def _finish(router: LuhmannRouter, pairs: dict, args: argparse.Namespace) -> int:
    report = calibrate(
        router, pairs, args.lam, args.out_dir,
        senate_refine_steps=args.senate_refine_steps,
        competence_alpha=args.competence_alpha,
        val_fraction=args.val_fraction,
    )
    save_observers(router, args.out_dir)
    print(json.dumps(report, indent=2))
    return 0


def _run_tiny(args: argparse.Namespace) -> int:
    assert args.tiny_debug >= 1, f"--tiny-debug must be >= 1, got {args.tiny_debug}"
    cfg = FerdConfig(
        num_hidden_layers=args.tiny_debug, hidden_size=32, num_experts=16,
        moe_intermediate_size=8, rank_identity=8, observer_dim=8,
        local_candidates=8, top_k=4, autopoietic_mode=args.autopoietic,
    )
    router = LuhmannRouter(cfg)
    router.eval()

    def batches():
        made = 0
        while made < args.calib_tokens:
            yield torch.randn(1, args.seq_len, cfg.hidden_size)
            made += args.seq_len

    pairs = collect_pairs(
        router, batches(), args.pairs_dir, args.competence_alpha, args.calib_tokens
    )
    return _finish(router, pairs, args)


def _run_real(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise SystemExit(_refuse(
            "ferd-calibrate: the real-model calibration path needs a visible CUDA "
            "device and none is available (CUDA_VISIBLE_DEVICES empty?). Run it on "
            "the GPU box, or use --tiny-debug N for a CPU smoke run."
        ))
    if not args.corpus_file:
        raise SystemExit(_refuse(
            "ferd-calibrate: the real-model path needs --corpus-file with the "
            "calibration corpus text."
        ))
    cfg = FerdConfig.from_pretrained(args.model)
    if args.autopoietic:
        cfg.apply_autopoietic_preset()
    try:
        tokenizer, model = _load_model(args)
        text = Path(args.corpus_file).read_text(encoding="utf-8")
        ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
    except (OSError, ValueError) as err:   # tokenizer / checkpoint / device load
        raise SystemExit(_refuse(          # failure, not a transformers traceback
            f"ferd-calibrate: cannot load {args.model}: {err} — pass --model a "
            "checkpoint that is cached or reachable."
        )) from err
    try:
        layers = _decoder_layers(model)
    except ValueError as err:
        layers = []
    if len(layers) != cfg.num_hidden_layers:
        raise SystemExit(_refuse(
            f"ferd-calibrate: expected {cfg.num_hidden_layers} decoder layers in "
            f"{args.model}, found {len(layers)}; cannot hook MoE routing."
        ))

    router = LuhmannRouter(cfg)
    router.eval()
    hidden_rows: list[list[torch.Tensor]] = [[] for _ in layers]
    prob_rows: list[list[torch.Tensor]] = [[] for _ in layers]

    def pre_hook(i: int):
        def hook(_mod, inputs):
            hidden_rows[i].append(
                inputs[0].detach().float().cpu().reshape(-1, cfg.hidden_size)
            )
        return hook

    def gate_hook(i: int):
        def hook(_mod, _inputs, output):
            logits = output[0] if isinstance(output, tuple) else output
            prob_rows[i].append(
                torch.softmax(logits.detach().float(), dim=-1).cpu().reshape(-1, cfg.num_experts)
            )
        return hook

    handles = []
    for i, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        gate = getattr(mlp, "gate", None) if mlp is not None else None
        if gate is None:
            for h in handles:
                h.remove()
            raise SystemExit(_refuse(
                f"ferd-calibrate: decoder layer {i} exposes no .mlp.gate; cannot "
                "capture the stock router probabilities."
            ))
        handles.append(mlp.register_forward_pre_hook(pre_hook(i)))
        handles.append(gate.register_forward_hook(gate_hook(i)))

    in_device = model.get_input_embeddings().weight.device  # device_map may park
    try:                                                   # embeddings off-GPU
        with torch.no_grad():
            for start in range(0, ids.shape[1], args.seq_len):
                model(input_ids=ids[:, start:start + args.seq_len].to(in_device))
                got = sum(t.shape[0] for t in hidden_rows[0])
                if got >= args.calib_tokens:
                    break
    finally:
        for h in handles:
            h.remove()
    del model

    x_streams = {
        L: _token_chunks(torch.cat(hidden_rows[L]), args.calib_tokens, args.seq_len)
        for L in range(len(layers))
    }
    p_streams = {
        L: _token_chunks(torch.cat(prob_rows[L]), args.calib_tokens, args.seq_len)
        for L in range(len(layers))
    }
    pairs = collect_pairs(
        router, x_streams, args.pairs_dir, args.competence_alpha,
        args.calib_tokens, stock_probs_iter=p_streams,
    )
    return _finish(router, pairs, args)


def _run_solve_only(args: argparse.Namespace) -> int:
    """Refit observers from a cached pair stream: solve, polish, save — no model.

    Geometry (layers, hidden size, experts) is inferred from the cache itself,
    so a ``--pairs-dir`` written by an earlier collect stage is a complete
    input. CUDA is used when present; the polish pass is the slow half.
    """
    pairs_dir = Path(args.pairs_dir)
    files: dict[int, Path] = {}
    for p in pairs_dir.glob("layer_*.safetensors"):
        try:
            files[int(p.stem.split("_")[1])] = p
        except (IndexError, ValueError):
            continue
    if not files:
        print(f"ferd-calibrate: no layer_<n>.safetensors cache under {pairs_dir}",
              file=sys.stderr)
        return 2
    ids = sorted(files)
    if ids != list(range(len(ids))):
        print(f"ferd-calibrate: solve-only needs layers 0..{len(ids) - 1} "
              f"contiguous under {pairs_dir}; found {ids[:3]} … {ids[-1:]} "
              f"({len(ids)} files)", file=sys.stderr)
        return 2
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pairs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for L in ids:
        sd = load_file(files[L])
        pairs[L] = (sd["X"].float().to(dev), sd["Y_pos"].float().to(dev),
                    sd["Y_neg"].float().to(dev))
    X0, Yp0 = pairs[ids[0]][0], pairs[ids[0]][1]
    cfg = FerdConfig(num_hidden_layers=len(ids), hidden_size=int(X0.shape[1]),
                     num_experts=int(Yp0.shape[1]),
                     autopoietic_mode=args.autopoietic)
    torch.manual_seed(args.seed)
    router = LuhmannRouter(cfg).to(dev)
    report = calibrate(router, pairs, lam=args.lam, out_dir=args.out_dir,
                       senate_refine_steps=args.senate_refine_steps,
                       competence_alpha=args.competence_alpha,
                       val_fraction=args.val_fraction)
    save_observers(router, args.out_dir)
    print(json.dumps(report, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.solve_only:
        return _run_solve_only(args)
    if not 8192 <= args.calib_tokens <= 65536:
        warnings.warn(
            f"--calib-tokens {args.calib_tokens} is outside the validated "
            "8192..65536 range; decision fidelity degrades below it (at "
            "N=2048 == H the ridge leaves heldout top-8 overlap near 0.7)",
            stacklevel=2,
        )
    torch.manual_seed(args.seed)
    if args.tiny_debug > 0:
        return _run_tiny(args)
    return _run_real(args)


if __name__ == "__main__":
    raise SystemExit(main())
