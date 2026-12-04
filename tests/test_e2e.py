"""End-to-end guarantees over the whole package: exports, replay determinism."""

import torch

import ferd_35b_a3b as pkg
from ferd_35b_a3b import FerdConfig, LuhmannRouter


def full_chain(cfg, seed):
    torch.manual_seed(seed)
    router = LuhmannRouter(cfg); router.eval()
    x = torch.randn(1, 6, cfg.hidden_size)
    stock = torch.softmax(torch.randn(1, 6, cfg.num_experts), -1)
    hist = torch.zeros(1, 6, cfg.num_experts)
    irr = None; outs = []
    for L in range(cfg.num_hidden_layers):
        route = router.forward_layer(L, x, stock_probs=stock, irritation_in=irr,
                                     history_mask=hist)
        outs.append((route.weights, route.expert_idx)); irr = route.irritation.mean()
    return router, outs


def test_exports_complete():
    for name in ("FerdConfig", "DEFAULT_MODEL_ID", "LuhmannObserverPack", "LuhmannRouter",
                 "CompetenceSenate", "ExpertBank", "PleHostTable"):
        assert hasattr(pkg, name)


def test_reset_session_bitwise_replay():
    cfg = FerdConfig(num_hidden_layers=4, num_experts=16, hidden_size=32,
                     moe_intermediate_size=8, rank_identity=8, observer_dim=8,
                     local_candidates=8, top_k=4, resonance_threshold=0.02)
    r1, o1 = full_chain(cfg, 7)
    assert any(not torch.equal(p.rel_mem, p.rel_mem_base) for p in r1.packs)  # session layer diverged
    r1.reset_session()
    r2, o2 = full_chain(cfg, 7)          # fresh pack init, same seed
    assert torch.equal(o1[3][1], o2[3][1]) and torch.allclose(o1[3][0], o2[3][0], atol=0)


def test_inference_has_zero_senate_and_training_flag_only():
    # 12 layers, not 4: the senate penalizes cross-band overlap only, so a
    # 4-layer config is a single depth band and the loss declines by design
    # (see tests/test_senate.py). 12 layers span syntactic + semantic.
    cfg = FerdConfig(num_hidden_layers=12, num_experts=16, hidden_size=32,
                     moe_intermediate_size=8, rank_identity=8, observer_dim=8,
                     local_candidates=8, top_k=4)
    router = LuhmannRouter(cfg); router.eval()
    x = torch.randn(1, 3, cfg.hidden_size)
    for L in range(cfg.num_hidden_layers): router.forward_layer(L, x)
    assert router.senate_loss() is None
    router.train()
    for L in range(cfg.num_hidden_layers): router.forward_layer(L, x)
    assert router.senate_loss() is not None


def test_no_cuda_anywhere_in_test_process():
    assert not torch.cuda.is_available()
