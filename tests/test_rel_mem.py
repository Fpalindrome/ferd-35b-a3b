import torch, pytest
import torch.nn.functional as F
from ferd_35b_a3b.luhmann import LuhmannObserverPack, LuhmannRouter

def test_observe_update_rule_exact(tiny_cfg):
    tiny_cfg.gamma_rel = 0.5; tiny_cfg.eta_rel = 0.1
    pack = LuhmannObserverPack(tiny_cfg)
    with torch.no_grad(): pack.rel_mem.zero_()
    v = torch.zeros(1, 2, tiny_cfg.num_experts)
    v[..., 3] = 1.0; v[..., 7] = 1.0
    pack.observe_update(v)
    assert pack.rel_mem[3, 7] == pytest.approx(0.2)      # 2 votes × eta
    assert pack.rel_mem[3, 3] == pytest.approx(0.2)
    assert torch.equal(pack.rel_mem, pack.rel_mem.T)

def test_reset_session_bitwise(tiny_cfg):
    pack = LuhmannObserverPack(tiny_cfg)
    votes = F.one_hot(torch.randint(0, tiny_cfg.num_experts, (1, 4, 4)), tiny_cfg.num_experts).float()
    pack.observe_update(votes)
    assert not torch.equal(pack.rel_mem, pack.rel_mem_base)
    pack.reset_session()
    assert torch.equal(pack.rel_mem, pack.rel_mem_base)

def test_router_reset_restores_all_packs(tiny_cfg):
    router = LuhmannRouter(tiny_cfg); router.eval()
    x = torch.randn(1, 3, tiny_cfg.hidden_size)
    for L in range(tiny_cfg.num_hidden_layers):
        router.forward_layer(L, x, stock_probs=torch.softmax(torch.randn(1, 3, tiny_cfg.num_experts), -1))
    changed = any(not torch.equal(p.rel_mem, p.rel_mem_base) for p in router.packs)
    assert changed
    router.reset_session()
    assert all(torch.equal(p.rel_mem, p.rel_mem_base) for p in router.packs)

def test_session_state_roundtrips_via_state_dict(tiny_cfg, tmp_path):
    pack = LuhmannObserverPack(tiny_cfg)
    pack.observe_update(torch.rand(1, 5, tiny_cfg.num_experts))
    sd = pack.state_dict()
    assert "rel_mem" in sd and "rel_mem_base" in sd and not torch.equal(sd["rel_mem"], sd["rel_mem_base"])
    other = LuhmannObserverPack(tiny_cfg)
    other.load_state_dict(sd)
    assert torch.equal(other.rel_mem, pack.rel_mem)

def test_router_reset_zeroes_counters(tiny_cfg):
    router = LuhmannRouter(tiny_cfg); router.eval()
    x = torch.randn(1, 3, tiny_cfg.hidden_size)
    router.forward_layer(0, x)
    assert router.stats()["routed_tokens"] == 3
    router.reset_session()
    assert router.stats() == {"silence_skips": 0, "routed_tokens": 0, "silence_skip_rate": 0.0}

def test_stock_router_requires_stock_probs(tiny_cfg):
    tiny_cfg.set_stock_router(True)
    router = LuhmannRouter(tiny_cfg); router.eval()
    x = torch.randn(1, 2, tiny_cfg.hidden_size)
    with pytest.raises(ValueError, match="stock_router requires stock_probs"):
        router.forward_layer(0, x)

def test_backward_survives_streaming_buffer_updates(tiny_cfg):
    # D2 co-adaptation: stage A runs with grad, then the same routing pass
    # folds selections into ema_win and votes into rel_mem. In-place buffer
    # updates bump the version counters of tensors already saved for
    # backward, so the backward (and any checkpoint recompute) dies with a
    # version-mismatch RuntimeError.
    tiny_cfg.eta_affinity = 0.1
    pack = LuhmannObserverPack(tiny_cfg)
    x = torch.randn(1, 3, tiny_cfg.hidden_size, requires_grad=True)
    d = pack.clarity(x)
    s = pack.stage_a_scores(d)
    pack.update_ema_win(torch.randint(0, tiny_cfg.num_experts, (3, 2)))
    pack.observe_update(torch.softmax(d.detach(), dim=-1))
    s.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
