import math, torch, pytest
import torch.nn.functional as F
from ferd_35b_a3b.luhmann import LuhmannObserverPack, LuhmannRouter

def test_peer_election_picks_highest_endorsement(tiny_cfg):
    tiny_cfg.eta_affinity = 0.0; tiny_cfg.lam_pop = 0.0; tiny_cfg.alpha_f = 0.0
    r, E, H, K = tiny_cfg.observer_dim, tiny_cfg.num_experts, tiny_cfg.hidden_size, 8
    pack = LuhmannObserverPack(tiny_cfg)
    with torch.no_grad():
        W = torch.zeros(r, H); W[:, :r] = torch.eye(r); pack.W_q.weight.copy_(W)
        A = torch.zeros(E, H)
        A[:K] = F.pad(torch.eye(r), (0, H - r))          # candidates 0..7 orthogonal
        A[6, :r] = 1.0                                    # candidate 6 aligned with all
        pack.a_pos.copy_(A)
    d = torch.zeros(1, 1, E); d[0, 0, :K] = torch.arange(K, 0, -1, dtype=torch.float)
    cand = pack.screen(d)
    assert sorted(cand[0, 0].tolist()) == list(range(K))
    res = pack.elect(d[..., :K], cand, lam_r=0.0, target_mass=1.0)
    assert res.rep_idx.tolist() == [6]

def test_stance_repulsion_drops_duplicate_stance(tiny_cfg):
    tiny_cfg.top_k = 2
    pack = LuhmannObserverPack(tiny_cfg)
    with torch.no_grad():
        v = pack.a_pos[0].clone()
        pack.a_pos[1].copy_(v)                            # identical stance
        widx = torch.arange(float(tiny_cfg.hidden_size))
        pack.a_pos[2].copy_(widx - (widx @ v) / (v @ v) * v)   # exactly orthogonal
    scores = torch.tensor([[[0.0, -0.1, -0.2]]])
    cand = torch.tensor([[[0, 1, 2]]])
    repelled = pack.elect(scores, cand, lam_r=0.9, target_mass=1.0)
    plain = pack.elect(scores, cand, lam_r=0.0, target_mass=1.0)
    assert repelled.expert_idx[0, 0].tolist() == [0, 2]
    assert plain.expert_idx[0, 0].tolist() == [0, 1]

def test_weights_match_stock_top8_mass(tiny_cfg):
    pack = LuhmannObserverPack(tiny_cfg)
    router = LuhmannRouter(tiny_cfg); router.eval()
    x = torch.randn(1, 3, tiny_cfg.hidden_size)
    stock = torch.full((1, 3, tiny_cfg.num_experts), 1.0 / tiny_cfg.num_experts)
    route = router.forward_layer(0, x, stock_probs=stock)
    k = tiny_cfg.top_k
    expected = k / tiny_cfg.num_experts                  # uniform stock top-k mass
    assert route.weights.shape == (1, 3, k)
    assert torch.allclose(route.weights.sum(-1), torch.full((1, 3), expected), atol=1e-6)

def test_committee_entropy_bounds(tiny_cfg):
    pack = LuhmannObserverPack(tiny_cfg)
    K = tiny_cfg.local_candidates
    unif = pack.elect(torch.zeros(1, 1, K), torch.arange(K).view(1, 1, K), lam_r=0.0)
    assert torch.allclose(unif.entropy, torch.ones(1, 1), atol=1e-6)
    peak = pack.elect(F.one_hot(torch.tensor(0), K).float() * 50, torch.arange(K).view(1, 1, K), lam_r=0.0)
    assert 0.0 <= float(peak.entropy) <= 0.01

def test_lambda_coupling_formula(tiny_cfg):
    tiny_cfg.irritation_coupling = True; tiny_cfg.beta_irr = 0.5; tiny_cfg.lambda_repulse = 0.2
    router = LuhmannRouter(tiny_cfg)
    assert router.lambda_repulsion(1, 0.4) == pytest.approx(0.2 * 1.2)
    assert router.lambda_repulsion(1, None) == pytest.approx(0.2)
    assert router.lambda_repulsion(0, 0.4) == pytest.approx(0.2)   # layer 0: no predecessor
    tiny_cfg.irritation_coupling = False
    assert router.lambda_repulsion(1, 0.4) == pytest.approx(0.2)

def test_stock_router_matches_native_topk(tiny_cfg):
    tiny_cfg.set_stock_router(True)
    pack = LuhmannObserverPack(tiny_cfg)               # untouched stock path
    router = LuhmannRouter(tiny_cfg); router.eval()
    x = torch.randn(1, 2, tiny_cfg.hidden_size)
    stock = torch.softmax(torch.randn(1, 2, tiny_cfg.num_experts), -1)
    route = router.forward_layer(0, x, stock_probs=stock)
    top = stock.topk(tiny_cfg.top_k, dim=-1)
    assert torch.equal(route.expert_idx, top.indices)
    w_ref = top.values / top.values.sum(-1, keepdim=True)
    assert torch.allclose(route.weights, w_ref, atol=1e-7)
    assert torch.equal(router.packs[0].ema_win, torch.zeros(tiny_cfg.num_experts))
    assert torch.equal(router.packs[0].rel_mem, router.packs[0].rel_mem_base)

def test_vote_temperature_controls_selected_sharpness(tiny_cfg):
    # cfg.vote_temperature divides the candidate scores before the softmax:
    # a large T flattens the committee toward uniform 1/k, a small T sharpens
    # it onto the top-scored candidate. Weights still sum to target_mass.
    pack = LuhmannObserverPack(tiny_cfg)
    K = tiny_cfg.local_candidates
    cand = torch.arange(K).view(1, 1, K).expand(1, 1, K)
    scores = torch.zeros(1, 1, K); scores[..., 0] = 4.0
    tiny_cfg.vote_temperature = 1e4
    flat = pack.elect(scores, cand, lam_r=0.0, target_mass=1.0)
    assert torch.allclose(flat.weights,
                          torch.full_like(flat.weights, 1.0 / tiny_cfg.top_k),
                          atol=2e-3)
    tiny_cfg.vote_temperature = 0.1
    sharp = pack.elect(scores, cand, lam_r=0.0, target_mass=1.0)
    assert float(sharp.weights[..., 0]) > 0.9
    assert torch.allclose(sharp.weights.sum(-1), torch.ones(1, 1), atol=1e-6)
