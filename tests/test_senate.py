import torch, pytest
from ferd_35b_a3b.config import FerdConfig
from ferd_35b_a3b.luhmann import CompetenceSenate, LuhmannRouter

@pytest.fixture
def full_cfg():
    return FerdConfig(observer_dim=16, rank_identity=16)      # real 40-layer band structure

def test_senate_inactive_at_inference(full_cfg):
    senate = CompetenceSenate(full_cfg); senate.eval()
    assert senate(torch.randn(40, 16)) is None

def test_senate_penalizes_cross_band_overlap_only(full_cfg):
    senate = CompetenceSenate(full_cfg); senate.train()
    dup = senate(torch.ones(40, 16))
    assert dup is not None and float(dup) > 0
    sep = torch.zeros(40, 16)
    sep[:10, 0] = 1.0; sep[10:28, 1] = 1.0; sep[28:, 2] = 1.0   # one direction per band
    loss = senate(sep)
    assert float(loss) < 1e-6                                    # within-band overlap not penalized

def test_senate_loss_grads_reach_dual_poles(full_cfg):
    full_cfg.local_candidates = 8; full_cfg.top_k = 2
    router = LuhmannRouter(full_cfg); router.train()
    x = torch.randn(1, 3, full_cfg.hidden_size)
    irr = None
    for L in range(full_cfg.num_hidden_layers):
        route = router.forward_layer(L, x, irritation_in=irr)
        irr = route.irritation.mean()
    loss = router.senate_loss()
    assert loss is not None and loss.requires_grad
    loss.backward()
    assert router.packs[0].a_pos.grad is not None
    assert router.senate.W_q.weight.grad is not None

def test_senate_returns_none_for_single_band_config(tiny_cfg):
    # 4-layer configs are all one depth band: the cross-band mask is empty and
    # the mean over it would be NaN, so the senate must decline instead.
    senate = CompetenceSenate(tiny_cfg); senate.train()
    assert senate(torch.randn(4, tiny_cfg.observer_dim)) is None
    router = LuhmannRouter(tiny_cfg); router.train()
    for L in range(tiny_cfg.num_hidden_layers):
        router.forward_layer(L, torch.randn(1, 2, tiny_cfg.hidden_size))
    assert router.senate_loss() is None

def test_senate_none_at_eval_router(full_cfg):
    full_cfg.local_candidates = 8
    router = LuhmannRouter(full_cfg); router.eval()
    for L in range(full_cfg.num_hidden_layers):
        router.forward_layer(L, torch.randn(1, 2, full_cfg.hidden_size))
    assert router.senate_loss() is None
