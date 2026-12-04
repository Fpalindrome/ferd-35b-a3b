import pytest, torch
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

def test_pin_guard_counts_anchors_against_capacity():
    cap = 2 * 64 * 4                          # two 256-byte anchors fill the budget
    cache = VramLruCache(cap)
    cache.pin((0, 0), _slot()); cache.pin((0, 1), _slot())
    with pytest.raises(ValueError, match="anchor exceeds VRAM budget"):
        cache.pin((0, 2), _slot())            # third anchor would over-commit
    s = cache.stats()
    assert s["pinned_bytes"] == cap and s["resident_bytes"] == cap

def test_put_raises_when_anchors_leave_no_room():
    cap = 2 * 64 * 4
    cache = VramLruCache(cap)
    cache.pin((0, 0), _slot()); cache.pin((0, 1), _slot())
    with pytest.raises(ValueError, match="cache over capacity: pinned anchors leave no room"):
        cache.put((0, 2), _slot())            # never silently settle over capacity

def test_reinsert_of_resident_key_neither_evicts_nor_double_charges():
    cap = 3 * 64 * 4
    cache = VramLruCache(cap)
    for e in range(3): cache.put((0, e), _slot())
    cache.put((0, 0), _slot())                # replace in place
    assert cache.stats()["evictions"] == 0 and cache.stats()["resident_bytes"] == cap
    cache.pin((0, 0), _slot())                # hot entry -> anchor: already inside capacity
    assert cache.stats()["pinned_bytes"] == 64 * 4 and cache.stats()["evictions"] == 0

def test_int4_odd_width_pads_and_trims_exactly():
    # absmax 7 -> scale 1.0, so an integer lattice round-trips bit-exactly.
    w = torch.tensor([[7., -6., 5., -4., 3., -2., 1.]])
    packed, scale = pack_int4(w)
    assert packed.shape == (1, 4)             # 7 columns -> 4 bytes, one pad nibble
    rec = unpack_int4(packed, scale)
    assert torch.equal(rec[0, :7], w[0]) and rec[0, 7].item() == 0.0
    tier = PinnedExpertTier(FerdConfig(), n_experts=2, dim=7)
    wide = torch.tensor([[7., -6., 5., -4., 3., -2., 1.],
                         [-7., 6., -5., 4., -3., 2., -1.],
                         [0., 0., 0., 0., 0., 0., 7.]])
    tier.store(1, wide)
    assert tier.load(1).shape == (3, 7)
    assert torch.equal(tier.load(1), wide.to(torch.bfloat16))   # pad nibble never leaks

def test_budget_fields_are_binary_gib():
    tier = PinnedExpertTier(FerdConfig(), n_experts=256, dim=3 * 2048 * 512)
    assert tier.budget_bytes == int(16 * 2**30)     # 16 GiB budget < 24 GiB hard cap
    capped = PinnedExpertTier(FerdConfig(host_pin_budget_gb=64.0),
                              n_experts=256, dim=3 * 2048 * 512)
    assert capped.budget_bytes == int(24 * 2**30)   # hard cap wins above 24 GiB

def test_all_stock_tiers_fit_the_default_host_pin_budget():
    cfg = FerdConfig()                              # 0.375 GiB/layer x 40 = 15.0 GiB
    bank = ExpertBank(cfg, mem_info=lambda: (24 * 2**30, 24 * 2**30), device="cpu")
    for layer in range(cfg.num_hidden_layers):
        bank.load(layer, 0, lambda: _slot())
    assert len(bank._tiers) == cfg.num_hidden_layers

def test_bank_aggregate_host_pin_bound_before_per_tier_guards():
    cfg = FerdConfig(host_pin_budget_gb=0.5)        # a 0.375 GiB tier passes alone
    bank = ExpertBank(cfg, mem_info=lambda: (24 * 2**30, 24 * 2**30), device="cpu")
    bank.load(0, 0, lambda: _slot())                # first tier commits 0.375 GiB
    with pytest.raises(ValueError, match="host-pin budget exceeded: aggregate"):
        bank.load(1, 0, lambda: _slot())            # second would commit 0.75 GiB
    assert len(bank._tiers) == 1 and bank.stats()["host_tier_bytes"] > 0

def test_refused_anchor_strands_no_state():
    cfg = FerdConfig(vram_reserve_mib=0)
    slot_bytes = 64 * 4
    bank = ExpertBank(cfg, mem_info=lambda: (4 * slot_bytes, 8 * slot_bytes), device="cpu")
    with pytest.raises(ValueError, match="anchor exceeds VRAM budget"):
        bank.anchor(0, 7, torch.randn(2, 257))      # 1028 B anchor, 1024 B budget
    assert bank._anchors == {} and bank.stats()["cache"]["pinned_bytes"] == 0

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

def test_prefetch_stages_two_slots_and_consumes_once(tiny_cfg):
    """Prefetch fills a slot from weight_fn, the 2-slot window evicts the oldest,
    and load() takes the staged tensor exactly once (then the hot cache)."""
    tiny_cfg.vram_reserve_mib = 0             # test needs a tiny usable budget
    bank = ExpertBank(tiny_cfg, mem_info=lambda: (8 << 20, 16 << 20), device="cpu")
    reads = []

    def reader(expert):
        def make():
            reads.append(expert)
            return torch.full((2, tiny_cfg.moe_intermediate_size), float(expert))
        return make

    bank.prefetch(0, 7, reader(7))
    bank.prefetch(0, 8, reader(8))
    assert reads == [7, 8] and bank.stats()["prefetch_slots"] == 2

    bank.prefetch(0, 9, reader(9))                 # newest first, oldest evicted
    assert reads == [7, 8, 9] and bank.stats()["prefetch_slots"] == 2

    got8 = bank.load(0, 8, weight_fn=reader(108))  # slot hit: weight_fn not called
    assert reads == [7, 8, 9]
    assert bank.stats()["prefetch_slots"] == 1
    assert torch.equal(got8, torch.full((2, tiny_cfg.moe_intermediate_size), 8.0))

    again = bank.load(0, 8, weight_fn=reader(208))  # hot cache: no re-read, no re-take
    assert reads == [7, 8, 9]
    assert torch.equal(again, got8)

    bank.load(0, 7, weight_fn=reader(107))          # evicted slot -> real read
    assert reads == [7, 8, 9, 107]

def test_host_tier_budget_reports_the_bank_aggregate(tiny_cfg):
    """The budget line is the bank-wide pin budget (what the tiers share), not the
    sum of per-tier budgets, which grows with every layer and reads like a leak."""
    tiny_cfg.vram_reserve_mib = 0
    bank = ExpertBank(tiny_cfg, mem_info=lambda: (8 << 20, 16 << 20), device="cpu")
    w = lambda: torch.zeros(2, tiny_cfg.moe_intermediate_size)
    bank.load(0, 1, w); bank.load(1, 2, w)
    stats = bank.stats()
    assert stats["host_tier_budget_bytes"] == bank.pin_budget_bytes
    assert stats["host_tier_bytes"] > 0
