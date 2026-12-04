import pytest, torch
from ferd_35b_a3b.ple_offload import PleHostTable, ngram_ids

def test_gather_matches_direct_indexing():
    table = PleHostTable(rows=100, dim=8, pin_memory=False, budget_gb=1.0)
    src = torch.randn(100, 8).to(torch.bfloat16)
    table.embeddings.copy_(src)
    ids = torch.randint(0, 100, (2, 5))
    assert torch.equal(table.gather(ids), src[ids])
    assert table.gather_to(ids, "cpu").shape == (2, 5, 8)

def test_budget_guard_before_alloc():
    with pytest.raises(ValueError, match="host-pin budget exceeded"):
        PleHostTable(rows=10_000_000, dim=2048, dtype=torch.bfloat16, pin_memory=False, budget_gb=1.0)

def test_ngram_ids_range_determinism_shift():
    t = torch.randint(0, 1000, (2, 12), generator=torch.Generator().manual_seed(0))
    a = ngram_ids(t, ngram_size=3, vocab=997)
    b = ngram_ids(t, ngram_size=3, vocab=997)
    assert a.shape == (2, 12) and torch.equal(a, b)
    assert (a >= 0).all() and (a < 997).all()
    assert not torch.equal(a[:, 5:], ngram_ids(t[:, 5:], ngram_size=3, vocab=997)[:, :7])  # causal context matters
