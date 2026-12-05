import pytest
import torch
from ferd_35b_a3b.luhmann import LuhmannObserverPack, LuhmannRouter, _standardize_d


def test_default_gate_never_skips(tiny_cfg):
    assert tiny_cfg.resonance_threshold == 0.0
    pack = LuhmannObserverPack(tiny_cfg)
    d = torch.full((2, 3, tiny_cfg.num_experts), -10.0)
    assert not pack.resonance_skip(d).any()


def test_tau_skips_unmarked_tokens(tiny_cfg):
    tiny_cfg.resonance_threshold = 0.5
    pack = LuhmannObserverPack(tiny_cfg)
    d = torch.full((2, 3, tiny_cfg.num_experts), -10.0)
    d[0, 0, 5] = 1.0
    skip = pack.resonance_skip(d)
    assert skip.shape == (2, 3)
    assert not bool(skip[0, 0])
    assert bool(skip[1, 1]) and bool(skip[0, 1])


def test_skipped_token_routes_zero_experts(tiny_cfg):
    tiny_cfg.resonance_threshold = 10.0          # force total silence
    router = LuhmannRouter(tiny_cfg); router.eval()
    route = router.forward_layer(0, torch.zeros(1, 2, tiny_cfg.hidden_size))
    assert route.skipped.all()
    assert route.expert_idx.shape == (1, 2, 0) and route.weights.shape == (1, 2, 0)
    assert float(route.weights.sum()) == 0.0
    s = router.stats()
    assert s["silence_skips"] == 2 and s["routed_tokens"] == 0 and s["silence_skip_rate"] == 1.0


def test_mixed_grid_keeps_dense_route_and_zeroes_silent_rows(tiny_cfg):
    torch.manual_seed(0)
    router = LuhmannRouter(tiny_cfg); router.eval()
    x = torch.randn(1, 4, tiny_cfg.hidden_size)
    with torch.no_grad():                              # gate tuning only, no graph
        dn = _standardize_d(router.packs[0].clarity(x))
        amax = torch.sort(dn[0].amax(-1).flatten()).values
    tiny_cfg.resonance_threshold = float((amax[0] + amax[1]) / 2)   # silence the weakest token
    route = router.forward_layer(0, x)
    assert int(route.skipped.sum()) == 1
    assert route.expert_idx.shape == (1, 4, tiny_cfg.top_k)
    assert not bool(route.weights[route.skipped].any())     # silent rows carry no expert mass
    silent_ids = route.expert_idx[route.skipped]            # [n_silent, top_k]
    assert int(silent_ids.min()) >= 0                       # real ids, never -1 sentinels
    sums = route.weights[:, ~route.skipped[0]].sum(-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-6)
    s = router.stats()
    assert s["silence_skips"] == 1 and s["routed_tokens"] == 3
    assert s["silence_skip_rate"] == pytest.approx(0.25)


def test_standardize_d_centers_and_scales_per_token():
    torch.manual_seed(0)
    d = torch.randn(2, 3, tiny_num_experts := 16) * 5.0 + 7.0
    dn = _standardize_d(d)
    assert torch.allclose(dn.mean(dim=-1), torch.zeros(2, 3), atol=1e-4)
    assert torch.allclose(dn.std(dim=-1), torch.ones(2, 3), atol=1e-2)
    # A constant row carries no distinction: the guard maps it to all zeros.
    assert torch.allclose(_standardize_d(torch.full((1, 2, 8), 3.0)),
                          torch.zeros(1, 2, 8), atol=1e-6)


def test_gate_threshold_applies_to_standardized_clarity(tiny_cfg):
    # The gate compares max(d_norm) against tau: a token whose raw clarity is
    # 1000x larger still skips iff its *standardized* best expert is weak.
    torch.manual_seed(0)
    router = LuhmannRouter(tiny_cfg); router.eval()
    x = torch.randn(1, 4, tiny_cfg.hidden_size)
    with torch.no_grad():
        dn = _standardize_d(router.packs[0].clarity(x))
        amax = torch.sort(dn[0].amax(-1)).values
    tiny_cfg.resonance_threshold = float((amax[1] + amax[2]) / 2)  # skip the two weakest
    route = router.forward_layer(0, x)
    assert int(route.skipped.sum()) == 2
    assert router.stats()["silence_skips"] == 2


def test_lossless_baseline_routes_top_k_with_unit_mass(tiny_cfg):
    router = LuhmannRouter(tiny_cfg); router.eval()
    x = torch.randn(2, 3, tiny_cfg.hidden_size)
    for layer in range(2):
        route = router.forward_layer(layer, x)
        assert not route.skipped.any()
        assert route.expert_idx.shape == (2, 3, tiny_cfg.top_k)
        assert route.expert_idx.dtype == torch.long
        assert torch.allclose(route.weights.sum(-1), torch.ones(2, 3), atol=1e-6)
        assert route.irritation.shape == (2, 3)
        assert (route.irritation >= -1e-6).all() and (route.irritation <= 1.0 + 1e-6).all()
    s = router.stats()
    assert s["silence_skips"] == 0 and s["routed_tokens"] == 12 and s["silence_skip_rate"] == 0.0
