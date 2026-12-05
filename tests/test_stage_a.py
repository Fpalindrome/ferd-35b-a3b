import pytest
import torch

from ferd_35b_a3b.luhmann import LuhmannObserverPack, decayed_cumsum


def test_decayed_cumsum_matches_naive_chunked():
    torch.manual_seed(1)
    mask = (torch.rand(2, 17, 5) > 0.5).float()
    F = decayed_cumsum(mask, 0.7, chunk=4)
    ref = torch.zeros_like(mask)
    ref[..., 0, :] = mask[..., 0, :]
    for t in range(1, 17):
        ref[..., t, :] = mask[..., t, :] + 0.7 * ref[..., t - 1, :]
    assert torch.allclose(F, ref, atol=1e-6)


def test_popularity_prior_penalizes_hot_experts(tiny_cfg):
    tiny_cfg.eta_affinity = 0.0; tiny_cfg.alpha_f = 0.0; tiny_cfg.lam_pop = 1.0
    pack = LuhmannObserverPack(tiny_cfg)
    with torch.no_grad():
        pack.ema_win.copy_(torch.ones(tiny_cfg.num_experts)); pack.ema_win[3] = 50.0
    s = pack.stage_a_scores(torch.zeros(1, 1, tiny_cfg.num_experts))
    assert s[0, 0, 3] < 0.0
    assert torch.allclose(s[0, 0, 0], s[0, 0, 1])


def test_alliance_affinity_uses_rel_mem(tiny_cfg):
    tiny_cfg.lam_pop = 0.0; tiny_cfg.alpha_f = 0.0; tiny_cfg.eta_affinity = 1.0
    pack = LuhmannObserverPack(tiny_cfg)
    with torch.no_grad():
        pack.rel_mem.zero_(); pack.rel_mem[:, 2] = 10.0; pack.rel_mem[2, :] = 10.0
    s = pack.stage_a_scores(torch.zeros(1, 1, tiny_cfg.num_experts))
    assert s[0, 0, 2] > s[0, 0, 0]


def test_fatigue_is_causal_and_expert_specific(tiny_cfg):
    tiny_cfg.eta_affinity = 0.0; tiny_cfg.lam_pop = 0.0
    tiny_cfg.alpha_f = 1.0; tiny_cfg.gamma_tok = 0.5
    pack = LuhmannObserverPack(tiny_cfg)
    hist = torch.zeros(1, 3, tiny_cfg.num_experts); hist[0, 1, 2] = 1.0
    s = pack.stage_a_scores(torch.zeros(1, 3, tiny_cfg.num_experts), history_mask=hist)
    assert s[0, 0, 2] == 0.0                      # causal: nothing before t=0
    assert s[0, 1, 2] == pytest.approx(-1.0)
    assert s[0, 2, 2] == pytest.approx(-0.5)      # geometric decay
    assert s[0, 1, 5] == 0.0                      # expert-specific


def test_screen_shortlists_distinct_topk(tiny_cfg):
    pack = LuhmannObserverPack(tiny_cfg)
    idx = pack.screen(torch.randn(2, 3, tiny_cfg.num_experts))
    K = tiny_cfg.local_candidates
    assert idx.shape == (2, 3, K) and (idx >= 0).all() and (idx < tiny_cfg.num_experts).all()
    for row in idx.reshape(-1, K):
        assert len(set(row.tolist())) == K


def test_ema_win_streaming_update(tiny_cfg):
    tiny_cfg.ema_win_decay = 0.5
    pack = LuhmannObserverPack(tiny_cfg)
    idx = torch.zeros(1, 2, 2, dtype=torch.long)
    pack.update_ema_win(idx)                      # idx all zeros: expert 0 won every slot
    assert pack.ema_win[0].item() == pytest.approx(1.0)
    pack.update_ema_win(idx)
    assert pack.ema_win[0].item() == pytest.approx(1.5)


def test_stage_a_scores_are_scale_invariant_in_clarity(tiny_cfg):
    # d is standardized per token before the priors land, so multiplying the
    # whole clarity field by a constant must not move the scores.
    tiny_cfg.eta_affinity = 0.0; tiny_cfg.lam_pop = 0.0; tiny_cfg.alpha_f = 0.0
    pack = LuhmannObserverPack(tiny_cfg)
    torch.manual_seed(0)
    d = torch.randn(1, 5, tiny_cfg.num_experts) * 100.0
    s1 = pack.stage_a_scores(d)
    s2 = pack.stage_a_scores(d * 7.0)
    assert torch.allclose(s1, s2, atol=1e-4)


def test_stage_a_affinity_reads_standardized_clarity(tiny_cfg):
    # The alliance affinity term consumes softmax(d) — with d standardized the
    # softmax spread is scale-free, so a 100x clarity rescale changes nothing.
    tiny_cfg.lam_pop = 0.0; tiny_cfg.alpha_f = 0.0; tiny_cfg.eta_affinity = 1.0
    pack = LuhmannObserverPack(tiny_cfg)
    torch.manual_seed(1)
    d = torch.randn(1, 4, tiny_cfg.num_experts) * 100.0
    s1 = pack.stage_a_scores(d)
    s2 = pack.stage_a_scores(d * 100.0)
    assert torch.allclose(s1, s2, atol=1e-4)
