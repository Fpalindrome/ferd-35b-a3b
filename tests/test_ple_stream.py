"""Streaming n-gram PLE table: rows served straight from checkpoint shards.

The Qwen4 n-gram PLE embedding is ~38 GiB bf16, stored as 128 safetensors
shards and fused with torch.cat by transformers at load time. On a 24 GiB
GPU / 64 GiB RAM box that cat (+ the shard list feeding it) blows the
Windows commit charge. The table is frozen, so we gather rows per call.
"""

import json

import torch
from safetensors.torch import save_file

from ferd_35b_a3b.ple_stream import (
    ShardedTable,
    StreamingNGramEmbedding,
    patch_ngram_streaming,
)

SUFFIX = "ple.ple_embedding.ngram_embedding"


def _make_checkpoint(tmp_path, tables, layer_idx=1):
    """Write a fake sharded ngram table; returns (index_dict, fused_ref)."""
    ref = torch.stack([t for t in tables]).flatten(0, 1).float()
    index = {"metadata": {"total_size": 0}, "weight_map": {}}
    files: dict[str, dict] = {}
    for i, t in enumerate(tables):
        key = f"model.language_model.layers.{layer_idx}.{SUFFIX}.shard_{i}.weight"
        fname = "same.safetensors" if i % 2 == 0 else f"file_{i}.safetensors"
        files.setdefault(fname, {})[key] = t.float()
        index["weight_map"][key] = fname
    for fname, payload in files.items():
        save_file(payload, str(tmp_path / fname))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    return index, ref


def _table(tmp_path, index, layer_idx=1):
    return ShardedTable.from_index(
        index, tmp_path, f"layers.{layer_idx}.{SUFFIX}"
    )


def test_from_index_orders_shards_numerically(tmp_path):
    tables = [torch.ones(4, 3) * i for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)]
    index, ref = _make_checkpoint(tmp_path, tables)
    table = _table(tmp_path, index)
    assert table.rows == 44
    assert table.width == 3
    # shard_10 must follow shard_9, not shard_1
    got = table.gather(torch.tensor([36, 37, 38, 39]))
    assert torch.equal(got, ref[36:40])


def test_gather_matches_dense_embedding_across_shards(tmp_path):
    torch.manual_seed(0)
    tables = [torch.randn(4, 3) for _ in range(3)]
    index, ref = _make_checkpoint(tmp_path, tables)
    table = _table(tmp_path, index)
    ids = torch.tensor([[0, 5, 11], [7, 3, 3]])
    got = table.gather(ids)
    assert got.shape == (2, 3, 3)
    assert torch.allclose(got, ref[ids])


def test_gather_ids_beyond_table_rows_are_zero(tmp_path):
    tables = [torch.ones(4, 3) for _ in range(2)]
    index, _ = _make_checkpoint(tmp_path, tables)
    table = _table(tmp_path, index)
    got = table.gather(torch.tensor([7, 9, 100, 3]))
    assert torch.equal(got[0], torch.ones(3))
    assert torch.equal(got[1], torch.zeros(3))
    assert torch.equal(got[2], torch.zeros(3))
    assert torch.equal(got[3], torch.ones(3))


def test_streaming_module_forward_matches_reference(tmp_path):
    torch.manual_seed(1)
    tables = [torch.randn(5, 4) for _ in range(4)]
    index, ref = _make_checkpoint(tmp_path, tables)
    emb = StreamingNGramEmbedding(_table(tmp_path, index))
    ids = torch.randint(0, 20, (2, 6, 4))
    out = emb(ids)
    assert out.shape == (2, 6, 4, 4)
    assert torch.allclose(out.flatten(0, 2), ref[ids.flatten(0, 2)])
    assert emb.weight.device.type == "cpu"
    assert emb.weight.dtype == ref.dtype


def test_patch_replaces_dense_embedding_on_first_call(tmp_path):
    torch.manual_seed(2)
    tables = [torch.randn(4, 3) for _ in range(3)]
    index, ref = _make_checkpoint(tmp_path, tables)

    class FakeNGramEmbedding(torch.nn.Module):
        def __init__(self, config, embedding_dim, layer_idx, ple_layer_index=0):
            super().__init__()
            self.layer_idx = layer_idx
            self.ngram_embedding = torch.nn.Embedding(12, 3)

    patch_ngram_streaming(FakeNGramEmbedding, index, tmp_path)
    inst = FakeNGramEmbedding(None, 12, 1)
    assert isinstance(inst.ngram_embedding, StreamingNGramEmbedding)
    ids = torch.randint(0, 12, (1, 5, 4))
    assert torch.allclose(inst.ngram_embedding(ids).flatten(0, 2), ref[ids.flatten(0, 2)])
    # patch is idempotent and leaves other layer_idx untouched (no keys -> dense kept)
    patch_ngram_streaming(FakeNGramEmbedding, index, tmp_path)
    other = FakeNGramEmbedding(None, 12, 3)
    assert isinstance(other.ngram_embedding, torch.nn.Embedding)


def test_patch_skips_classes_without_matching_keys(tmp_path):
    tables = [torch.ones(4, 2)]
    index, _ = _make_checkpoint(tmp_path, tables, layer_idx=1)

    class Fake(torch.nn.Module):
        def __init__(self, config, embedding_dim, layer_idx, ple_layer_index=0):
            super().__init__()
            self.layer_idx = layer_idx
            self.ngram_embedding = torch.nn.Embedding(4, 2)

    patch_ngram_streaming(Fake, index, tmp_path)
    inst = Fake(None, 8, 7)  # layer 7 has no shard keys in this index
    assert isinstance(inst.ngram_embedding, torch.nn.Embedding)
