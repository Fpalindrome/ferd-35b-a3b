import math, pytest, torch
from ferd_35b_a3b.config import FerdConfig
from ferd_35b_a3b.host_bank import (pack_int4, unpack_int4, auto_vram_budget,
                                    VramLruCache, PinnedExpertTier, ExpertBank)

def _slot(n=64): return torch.randn(2, n)

def test_int4_roundtrip_error_bound():
    w = torch.randn(5, 8)
    packed, scale = pack_int4(w)
    assert packed.dtype == torch.uint8 and packed.shape == (5, 4) and scale.shape == (5,)
    rec = unpack_int4(packed, scale)
    # The quantization step *is* ``scale`` (= per-row absmax / 7), so round-to-nearest
    # bounds the error at half a step; ``scale / 7`` would assume 16 steps per row.
    assert ((rec - w).abs().amax(dim=-1) <= scale * (0.5 + 1e-6)).all()

def test_auto_budget_subtracts_reserve():
    free, total = 24 * 2**30, 24 * 2**30
    assert auto_vram_budget(1536, lambda: (free, total)) == free - 1536 * 2**20
    assert auto_vram_budget(1536, lambda: (100, total)) == 0

def test_lru_evicts_oldest_pins_survive():
    cap = 3 * 64 * 4
    cache = VramLruCache(cap)
    cache.put((0, 0), _slot()); cache.put((0, 1), _slot()); cache.put((0, 2), _slot())
    assert cache.get((0, 0)) is not None          # touch -> now (0,1) oldest
    cache.put((0, 3), _slot())
    assert cache.get((0, 1)) is None and cache.get((0, 0)) is not None
    cache.pin((1, 9), _slot())
    for e in range(10, 16): cache.put((0, e), _slot())
    assert cache.get((1, 9)) is not None
    s = cache.stats(); assert s["evictions"] >= 6 and 0.0 < s["hit_rate"] < 1.0

def test_pinned_tier_budget_guard_before_alloc():
    cfg = FerdConfig(host_pin_budget_gb=0.0001)
    with pytest.raises(ValueError, match="host-pin budget exceeded"):
        PinnedExpertTier(cfg, n_experts=1_000_000, dim=8192)
    hard = FerdConfig(host_pin_budget_gb=100.0, host_pin_hard_cap_gb=0.0001)
    with pytest.raises(ValueError, match="host-pin budget exceeded"):
        PinnedExpertTier(hard, n_experts=1_000_000, dim=8192)

def test_pinned_tier_roundtrip():
    cfg = FerdConfig()
    tier = PinnedExpertTier(cfg, n_experts=4, dim=32)
    w = torch.randn(2, 32)
    tier.store(1, w)
    assert tier.load(1).dtype == torch.bfloat16
    assert torch.equal(tier.load(1), unpack_int4(*pack_int4(w)).to(torch.bfloat16))
    with pytest.raises(KeyError): tier.load(2)

def test_expert_bank_anchor_never_evicted_hot_cache_cold():
    cfg = FerdConfig(vram_reserve_mib=0)          # test needs a tiny usable budget
    slot_bytes = 64 * 4
    bank = ExpertBank(cfg, mem_info=lambda: (40 * slot_bytes, 100 * slot_bytes), device="cpu")
    bank.anchor(0, 7, _slot())
    for L in range(1, 8):
        for e in range(6):
            bank.load(L, e, lambda: _slot())
    got = bank.load(0, 7, lambda: torch.zeros_like(_slot()))
    assert torch.equal(got, bank._anchors[(0, 7)].to(torch.bfloat16))   # anchors: zero quantization error
    st = bank.stats(); assert st["cache"]["pinned_bytes"] >= slot_bytes
