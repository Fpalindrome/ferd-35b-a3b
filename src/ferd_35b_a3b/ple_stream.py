"""Stream the sharded n-gram PLE table from safetensors instead of fusing it.

Qwen4-35B-A3B stores the PLE n-gram embedding (160,003,584 x 128 bf16,
~38 GiB) as 128 checkpoint shards. transformers' ``Concatenate`` conversion
op materializes every shard tensor *and* the fused copy during
``from_pretrained`` — on this box the ~80 GiB spike plus the placed weights
exceeds the Windows commit charge and the loader dies with an access
violation inside accelerate's offload ``__getitem__``.

The table is a frozen lookup (no grad, no optimizer state, read-only rows),
so we replace ``Qwen4MoeTextNGramEmbedding.ngram_embedding`` with a module
that gathers the handful of rows each forward needs directly from the
shard files. Numerically identical to the fused table; the shard keys then
never match a model parameter and are skipped at load.
"""

from __future__ import annotations

import bisect
import contextlib
import json
import re
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open

_SHARD_RE = re.compile(r"\.shard_(\d+)\.weight$")

_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
}


class ShardedTable:
    """Row lookup over a [rows, width] tensor stored as ordered safetensors shards."""

    def __init__(self, entries: list[tuple[Path, str]]):
        if not entries:
            raise ValueError("ShardedTable needs at least one shard")
        self.entries = entries
        ends: list[int] = []
        rows = 0
        width: int | None = None
        dtype: torch.dtype | None = None
        for path, key in entries:
            with safe_open(str(path), framework="pt") as f:
                sl = f.get_slice(key)
                shape = sl.get_shape()
                if len(shape) != 2:
                    raise ValueError(f"shard {key} is not 2-D: {shape}")
                dname = sl.get_dtype()
            if dname not in _DTYPES:
                raise ValueError(f"unsupported shard dtype {dname}")
            d = _DTYPES[dname]
            if dtype is None:
                dtype = d
            elif dtype != d:
                raise ValueError("shards disagree on dtype")
            if width is None:
                width = shape[1]
            elif width != shape[1]:
                raise ValueError("shards disagree on width")
            rows += shape[0]
            ends.append(rows)
        self.rows = rows
        self.width = width
        self.dtype = dtype
        # plain Python ints on purpose: the table may be constructed inside
        # accelerate's init_empty_weights, where torch factories yield meta tensors
        self._ends = ends
        self._starts = [0] + ends[:-1]

    @classmethod
    def from_index(cls, index: dict, weight_dir: Path, key_suffix: str):
        """Build from a checkpoint index dict; None if no shard matches `key_suffix`."""
        weight_map = index.get("weight_map", {})
        pat = f".{key_suffix}."
        matches = [k for k in weight_map if pat in k and _SHARD_RE.search(k)]
        if not matches:
            return None
        matches.sort(key=lambda k: (int(_SHARD_RE.search(k).group(1)), k))
        entries = [(Path(weight_dir) / weight_map[k], k) for k in matches]
        return cls(entries)

    def gather(self, ids: torch.Tensor) -> torch.Tensor:
        """Rows for `ids` (any int shape); ids outside [0, rows) yield zero rows."""
        flat = ids.reshape(-1).to(torch.long).cpu()
        n = flat.numel()
        out = torch.zeros(n, self.width, dtype=self.dtype)
        if n:
            sorted_vals, order = torch.sort(flat)
            vals = sorted_vals.tolist()
            ends, starts = self._ends, self._starts
            with contextlib.ExitStack() as stack:
                i, cur_k = 0, -1
                sl = None
                while i < n:
                    v = vals[i]
                    if v < 0 or v >= self.rows:
                        i += 1
                        continue
                    k = bisect.bisect_right(ends, v)
                    if k != cur_k:
                        path, key = self.entries[k]
                        if cur_k != -1:
                            stack.close()  # previous shard handle is done
                        f = stack.enter_context(safe_open(str(path), framework="pt"))
                        sl = f.get_slice(key)
                        cur_k = k
                    lo = hi = v - starts[k]
                    j = i
                    while (
                        j + 1 < n
                        and vals[j + 1] < self.rows
                        and vals[j + 1] - starts[k] <= hi + 1
                        and bisect.bisect_right(ends, vals[j + 1]) == k
                    ):
                        j += 1
                        hi = vals[j] - starts[k]
                    block = sl[lo : hi + 1]
                    base = starts[k] + lo
                    local = torch.tensor([x - base for x in vals[i : j + 1]])
                    out[order[i : j + 1]] = block[local]
                    i = j + 1
        return out.view(*ids.shape, self.width)


class StreamingNGramEmbedding(nn.Module):
    """nn.Embedding-compatible forward backed by a ShardedTable (no materialized table)."""

    def __init__(self, table: ShardedTable):
        super().__init__()
        self.table = table
        # HF forward guards on ``weight.device``; a plain attribute (not a
        # buffer/param) keeps the name out of state_dict, so the checkpoint's
        # fused-table converter never matches and materializes 38 GiB.
        self.weight = torch.empty(0, table.width, dtype=table.dtype)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.table.gather(ids)


def patch_ngram_streaming(cls: type, index: dict, weight_dir: Path) -> None:
    """Wrap ``cls.__init__`` so ``self.ngram_embedding`` streams from shards.

    Safe to call multiple times. Classes whose ``self.layer_idx`` has no
    matching shard keys in ``index`` keep whatever dense module they built.
    """
    if getattr(cls, "_ferd_ple_patched", False):
        return
    # checkpoint shard keys no longer match any parameter; silence the loader report
    cls._keys_to_ignore_on_load_unexpected = list(
        getattr(cls, "_keys_to_ignore_on_load_unexpected", None) or []
    ) + [r"ngram_embedding\.shard_"]
    orig_init = cls.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        layer_idx = self.layer_idx
        table = ShardedTable.from_index(
            index, weight_dir, f"layers.{layer_idx}.{cls._ferd_ple_suffix}"
        )
        if table is not None:
            self.ngram_embedding = StreamingNGramEmbedding(table)

    cls._ferd_ple_suffix = "ple.ple_embedding.ngram_embedding"
    cls._ferd_ple_patched = True
    cls.__init__ = __init__


def load_ngram_index(model_id: str) -> tuple[dict | None, Path | None]:
    """Locate model.safetensors.index.json for a local dir or cached HF repo."""
    p = Path(model_id)
    if p.is_dir():
        cand = p / "model.safetensors.index.json"
        if cand.is_file():
            return json.loads(cand.read_text()), p
        return None, None
    try:
        from huggingface_hub import try_to_load_from_cache

        cand = try_to_load_from_cache(model_id, "model.safetensors.index.json")
    except Exception:
        return None, None
    if isinstance(cand, (str, Path)) and Path(cand).is_file():
        return json.loads(Path(cand).read_text()), Path(cand).parent
    return None, None
