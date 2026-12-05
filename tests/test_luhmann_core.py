import torch
from ferd_35b_a3b.luhmann import LuhmannObserverPack

def test_param_shapes_and_fixed_identity(tiny_cfg):
    pack = LuhmannObserverPack(tiny_cfg)
    E, H, ri = tiny_cfg.num_experts, tiny_cfg.hidden_size, tiny_cfg.rank_identity
    assert pack.a_pos.shape == (E, H) and pack.a_neg.shape == (E, H) and pack.a_pos.dtype == torch.float32
    assert pack.struct_e.shape == (E, ri) and pack.m.shape == (E, ri)
    assert torch.allclose(pack.m.norm(dim=-1), torch.ones(E), atol=1e-6)
    assert "m" not in dict(pack.named_parameters())
    assert pack.rel_mem.shape == (E, E) and pack.rel_mem_base.shape == (E, E)
    assert pack.rel_mem.abs().sum() > 0                      # never left zeroed
    assert torch.equal(pack.rel_mem, pack.rel_mem_base)
    assert torch.equal(pack.rel_mem, pack.rel_mem.T)

def test_clarity_formula_reference(tiny_cfg):
    import torch.nn.functional as F
    pack = LuhmannObserverPack(tiny_cfg)
    x = torch.randn(2, 3, tiny_cfg.hidden_size)
    d = pack.clarity(x)
    assert d.shape == (2, 3, tiny_cfg.num_experts)
    q = x @ pack.W_q.weight.T; P = pack.a_pos @ pack.W_q.weight.T
    N = pack.a_neg @ pack.W_q.weight.T; U = F.normalize(pack.W_id(pack.struct_e), dim=-1)
    ref = (torch.einsum("btr,er,er->bte", q, P, U)
           - tiny_cfg.beta_neg * torch.einsum("btr,er,er->bte", q, N, U))
    assert torch.allclose(d, ref, atol=1e-6)

def test_clarity_grad_flows_to_dual_poles(tiny_cfg):
    pack = LuhmannObserverPack(tiny_cfg)
    pack.clarity(torch.randn(1, 2, tiny_cfg.hidden_size)).sum().backward()
    for p in (pack.a_pos, pack.a_neg, pack.W_q.weight, pack.struct_e):
        assert p.grad is not None and p.grad.abs().sum() > 0

def test_clarity_dims_of_identity_and_observer_space_are_independent(tiny_cfg):
    tiny_cfg.rank_identity = 5
    tiny_cfg.observer_dim = 12
    pack = LuhmannObserverPack(tiny_cfg)
    d = pack.clarity(torch.randn(2, 3, tiny_cfg.hidden_size))
    assert d.shape == (2, 3, tiny_cfg.num_experts)
    assert d.dtype == torch.float32 and torch.isfinite(d).all()

def test_observer_init_is_faithful_isometry(tiny_cfg):
    """Fresh packs start as a faithful observer: W_q rows orthonormal, W_id onto,
    and expert signatures shared — so clarity begins as a scaled readout of the
    poles calibration fits, and refinement learns differentiation from there."""
    pack = LuhmannObserverPack(tiny_cfg)
    od = tiny_cfg.observer_dim
    assert torch.allclose(pack.W_q.weight @ pack.W_q.weight.T, torch.eye(od), atol=1e-5)
    assert torch.allclose(pack.W_id.weight @ pack.W_id.weight.T, torch.eye(od), atol=1e-5)

def test_fresh_pack_clarity_tracks_pole_field(tiny_cfg):
    """With observer_dim == hidden_size, fresh clarity must be the fitted-pole
    field ``<x, a_pos − β·a_neg>`` up to scale — calibration is worthless if the
    observation map scrambles the poles it just fit (rank-64 W_q did: pole/field
    correlation collapsed from +0.99 to +0.01 on real pairs)."""
    import torch.nn.functional as F
    tiny_cfg.observer_dim = tiny_cfg.hidden_size
    tiny_cfg.rank_identity = tiny_cfg.hidden_size
    pack = LuhmannObserverPack(tiny_cfg)
    x = torch.randn(1, 16, tiny_cfg.hidden_size)
    d = pack.clarity(x)[0]
    lp = x[0] @ (pack.a_pos - tiny_cfg.beta_neg * pack.a_neg).T
    d = d - d.mean(-1, keepdim=True); lp = lp - lp.mean(-1, keepdim=True)
    cos = (d * lp).sum(-1) / (d.norm(dim=-1) * lp.norm(dim=-1) + 1e-9)
    assert cos.mean() > 0.99
