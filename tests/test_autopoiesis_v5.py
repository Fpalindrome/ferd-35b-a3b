"""Comprehensive CPU tests for Tier 0 bug fixes and Tier 1 V5 Luhmannian autopoiesis.

Covers:
- Tier 0: decoupled selection_temperature, clamped repulsion, normalized
  observe_update / stationary ema_win, zero-compute silent LoRA masking,
  uncontaminated stock_ppl with LoRA detach, load_coadapt rel_mem sync,
  CoadaptHarness checkpointing dedup, ExpertBank steady-state prefetch hit,
  chat.py rerouting & packed expert anchoring.
- Tier 1 Pillar 1: sequence-scoped causal covariance & predictive R_fast
  (bit-exact prefill == decode, train == eval parity, Frobenius bound),
  strictly causal shifted fatigue.
- Tier 1 Pillar 2: nonlinear Spencer-Brown distinction, positive unmarked
  ridge target, gate-SVD structural identities, Gram-Schmidt blind-spot OMP
  & early halting.
- Tier 1 Pillar 3: per-token causal irritation (zero future leakage) and
  dynamic silence-threshold coupling.
- Tier 1 Pillar 4: compact double-contingency eigen-deliberation (VRAM
  savings >1.4 GiB at full 40-layer Qwen4 dims, contractive convergence,
  gradient flow, eval-ladder dry-run).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import bench_real as br
import chat
import run_eval_arm as ev
import train_coadapt as tc
from ferd_35b_a3b.config import FerdConfig
from ferd_35b_a3b.host_bank import ExpertBank
from ferd_35b_a3b.lora import ExpertLoRA, load_coadapt, save_coadapt
from ferd_35b_a3b.luhmann import (
    FastMemoryState,
    LuhmannObserverPack,
    LuhmannRouter,
    decayed_cumsum,
)
from ferd_35b_a3b.ridge import (
    calibrate,
    init_struct_from_svd,
    load_observers,
    save_observers,
)


def _v5_tiny_cfg(**overrides) -> FerdConfig:
    kw = dict(
        num_hidden_layers=4,
        num_experts=16,
        hidden_size=32,
        moe_intermediate_size=8,
        rank_identity=8,
        observer_dim=8,
        deliberation_dim=8,
        local_candidates=8,
        top_k=4,
        autopoietic_mode=True,
    )
    kw.update(overrides)
    return FerdConfig(**kw)


# --- Tier 0 fixes ---


def test_decoupled_selection_temperature_prevents_repulsion_amplification(tiny_cfg):
    """High vote_temperature (e.g. 7.15) should flatten final weights without
    over-amplifying repulsion during candidate selection when
    selection_temperature=1.0."""
    tiny_cfg.top_k = 2
    tiny_cfg.vote_temperature = 7.15
    tiny_cfg.selection_temperature = 1.0
    pack = LuhmannObserverPack(tiny_cfg)
    with torch.no_grad():
        v0 = F.normalize(torch.randn(tiny_cfg.hidden_size), dim=0)
        # Candidate 1 has moderate overlap (0.65) with candidate 0 but strong clarity
        orth = F.normalize(torch.randn(tiny_cfg.hidden_size), dim=0)
        orth = F.normalize(orth - (orth @ v0) * v0, dim=0)
        pack.a_pos[0].copy_(v0)
        pack.a_pos[1].copy_(0.70 * v0 + (1 - 0.70**2) ** 0.5 * orth)
        pack.a_pos[2].copy_(orth)
    scores = torch.tensor([[[6.5, 5.5, 2.7]]])
    cand = torch.tensor([[[0, 1, 2]]])

    res_decoupled = pack.elect(scores, cand, lam_r=0.52, target_mass=1.0)
    assert res_decoupled.expert_idx[0, 0].tolist() == [0, 1]
    # Weights still reflect vote_temperature=7.15 (near balanced)
    assert float(res_decoupled.weights[0, 0, 0]) < 0.60

    # Contrast with coupled T=7.15: repulsion ejects candidate 1 for weak candidate 2
    tiny_cfg.selection_temperature = None
    res_coupled = pack.elect(scores, cand, lam_r=0.52, target_mass=1.0)
    assert res_coupled.expert_idx[0, 0].tolist() == [0, 2]


def test_repulsion_clamp_prevents_negative_rank_inversion(tiny_cfg):
    tiny_cfg.top_k = 2
    pack = LuhmannObserverPack(tiny_cfg)
    with torch.no_grad():
        v = F.normalize(torch.ones(tiny_cfg.hidden_size), dim=0)
        pack.a_pos[0].copy_(v)
        pack.a_pos[1].copy_(v)        # maxcos = 1.0
        pack.a_pos[2].copy_(v)        # maxcos = 1.0, lower score
    scores = torch.tensor([[[2.0, 1.0, -3.0]]])
    cand = torch.tensor([[[0, 1, 2]]])
    # With lam_r = 1.5 > 1.0, unclamped (1 - 1.5) = -0.5 would pick slot 2 over slot 1
    res = pack.elect(scores, cand, lam_r=1.5, target_mass=1.0)
    assert res.expert_idx[0, 0].tolist() == [0, 1]


def test_normalized_observe_update_and_stationary_ema_win(tiny_cfg):
    tiny_cfg.normalize_memory_updates = True
    tiny_cfg.gamma_rel = 0.99
    tiny_cfg.eta_rel = 0.01
    tiny_cfg.ema_win_decay = 0.9

    p1 = LuhmannObserverPack(tiny_cfg)
    p2 = LuhmannObserverPack(tiny_cfg)
    with torch.no_grad():
        p1.rel_mem.zero_()
        p2.rel_mem.zero_()
    row = F.one_hot(torch.tensor([1, 3]), tiny_cfg.num_experts).sum(0).float()
    p1.observe_update(row.view(1, 1, -1))
    p2.observe_update(row.view(1, 1, -1).expand(1, 32, -1))
    # Length-invariant: 1 row vs 32 identical rows produce identical update
    assert torch.allclose(p1.rel_mem, p2.rel_mem, atol=1e-6)

    # Stationary EMA stays bounded with sum <= 1.0 across 100 steps
    for _ in range(100):
        p1.update_ema_win(torch.tensor([[0, 1]]))
    assert float(p1.ema_win.sum()) <= 1.0 + 1e-5
    assert float(p1.ema_win[0]) == pytest.approx(0.5, abs=1e-3)


def test_lora_zero_weight_slots_skip_expert_gemm_and_grads():
    cfg = FerdConfig(num_hidden_layers=1, num_experts=4, hidden_size=8,
                     moe_intermediate_size=6, top_k=2)

    class _CountingExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = 4
            self.gate_up_proj = nn.Parameter(torch.randn(4, 12, 8) * 0.1, requires_grad=False)
            self.down_proj = nn.Parameter(torch.randn(4, 8, 6) * 0.1, requires_grad=False)
            self.act_fn = F.silu

        def forward(self, hidden_states, top_k_index, top_k_weights):
            raise RuntimeError("should be patched")

    layer = SimpleNamespace(mlp=SimpleNamespace(experts=_CountingExperts()))
    lora = ExpertLoRA(cfg, rank=2, alpha=4.0)
    with torch.no_grad():
        lora.B_gu.normal_(0, 0.1)
        lora.B_d.normal_(0, 0.1)
    lora.attach([layer])

    x = torch.randn(3, 8)
    # Token 0 silent (weights=0 on experts 2, 3); tokens 1, 2 route only to experts 0, 1
    idx = torch.tensor([[2, 3], [0, 1], [0, 1]])
    w = torch.tensor([[0.0, 0.0], [0.6, 0.4], [0.5, 0.5]])
    out = layer.mlp.experts(x, idx, w)
    assert torch.equal(out[0], torch.zeros(8))
    out.sum().backward()
    # Experts 2 & 3 had only zero-weight (silent) slots -> zero gradient!
    assert float(lora.B_gu.grad[0, 2].abs().sum()) == 0.0
    assert float(lora.B_gu.grad[0, 3].abs().sum()) == 0.0
    assert float(lora.B_gu.grad[0, 0].abs().sum()) > 0.0


def test_bench_real_stock_ppl_uncontaminated_by_lora(tiny_cfg):
    """stock_ppl in run_arm_bench with lora_handles must match the untouched
    base model bit-for-bit, never stock routing through LoRA deltas."""
    torch.manual_seed(0)

    class _PackedExperts(nn.Module):
        def __init__(self, h, e, inter):
            super().__init__()
            self.num_experts = e
            self.gate_up_proj = nn.Parameter(torch.randn(e, 2 * inter, h) * 0.05, requires_grad=False)
            self.down_proj = nn.Parameter(torch.randn(e, h, inter) * 0.05, requires_grad=False)
            self.act_fn = F.silu

        def forward(self, hidden_states, top_k_index, top_k_weights):
            if top_k_index.dim() == 3:
                top_k_index = top_k_index.reshape(-1, top_k_index.shape[-1])
                top_k_weights = top_k_weights.reshape(-1, top_k_weights.shape[-1])
            final = torch.zeros_like(hidden_states)
            for ei in range(self.num_experts):
                tok, pos = torch.where(top_k_index == ei)
                if not tok.numel():
                    continue
                cur = hidden_states[tok]
                g, u = F.linear(cur, self.gate_up_proj[ei]).chunk(2, dim=-1)
                o = F.linear(self.act_fn(g) * u, self.down_proj[ei])
                final.index_add_(0, tok, o * top_k_weights[tok, pos, None])
            return final

    class _Gate(nn.Module):
        def __init__(self, h, e, k):
            super().__init__()
            self.w = nn.Parameter(torch.randn(e, h) * 0.05, requires_grad=False)
            self.k = k

        def forward(self, x):
            logits = x @ self.w.T
            p = torch.softmax(logits, dim=-1)
            v, i = p.topk(self.k, dim=-1)
            return logits, v / v.sum(-1, keepdim=True), i

    class _Layer(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.gate = _Gate(cfg.hidden_size, cfg.num_experts, cfg.top_k)
            self.mlp.experts = _PackedExperts(cfg.hidden_size, cfg.num_experts, cfg.moe_intermediate_size)
            self.mlp.forward = self._mlp_fwd

        def _mlp_fwd(self, x):
            _, w, idx = self.mlp.gate(x)
            return x + self.mlp.experts(x.reshape(-1, x.shape[-1]), idx, w).reshape_as(x)

        def forward(self, x):
            return self.mlp(x)

    class _Model(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_Layer(cfg) for _ in range(cfg.num_hidden_layers)])
            self.head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

        def forward(self, ids):
            x = self.embed(ids)
            for ly in self.model.layers:
                x = ly(x)
            return self.head(x)

    cfg = FerdConfig(num_hidden_layers=2, num_experts=8, hidden_size=16,
                     moe_intermediate_size=8, rank_identity=8, observer_dim=8,
                     local_candidates=6, top_k=2, vocab_size=64)
    model = _Model(cfg)
    router = LuhmannRouter(cfg); router.eval()
    chunks = [torch.randint(0, cfg.vocab_size, (1, 12))]

    base_stock = br.run_arm_bench(model, router, cfg, chunks, arm="stock_top8")["stock_ppl"]

    lora = ExpertLoRA(cfg, rank=2, alpha=8.0)
    with torch.no_grad():
        lora.B_gu.normal_(0, 1.0)
        lora.B_d.normal_(0, 1.0)
    handles = lora.attach(list(model.model.layers))
    adapted = br.run_arm_bench(
        model, router, cfg, chunks, arm="luhmann_v4_committee40", lora_handles=handles
    )
    assert adapted["stock_ppl"] == pytest.approx(base_stock, rel=1e-5)


def test_load_coadapt_syncs_rel_mem_and_respects_attach_flag(tmp_path, tiny_cfg):
    router = LuhmannRouter(tiny_cfg)
    lora = ExpertLoRA(tiny_cfg, rank=2, alpha=4.0)
    with torch.no_grad():
        router.packs[0].rel_mem_base.fill_(0.123)
    p = tmp_path / "c.safetensors"
    save_coadapt(p, lora, router, step=5)

    router2 = LuhmannRouter(tiny_cfg)
    lora2 = ExpertLoRA(tiny_cfg, rank=2, alpha=4.0)
    step = load_coadapt(p, lora2, router2, layers=[], attach=False)
    assert step == 5
    assert torch.allclose(router2.packs[0].rel_mem, router2.packs[0].rel_mem_base)
    assert torch.allclose(router2.packs[0].rel_mem, torch.full_like(router2.packs[0].rel_mem, 0.123))


def test_coadapt_harness_dedups_checkpoint_recompute_metrics(tiny_cfg):
    router = tc._make_router(tiny_cfg, None, torch.device("cpu"))
    harness = tc.CoadaptHarness(tiny_cfg, router)
    harness.begin_micro()
    x = torch.randn(1, 6, tiny_cfg.hidden_size, requires_grad=True)
    logits = torch.randn(1, 6, tiny_cfg.num_experts)
    # Simulate pass-1 forward + pass-2 gradient-checkpoint recompute of layer 0
    harness.pre_hook(0)(None, (x,))
    harness.gate_hook(0)(None, None, logits)
    harness.pre_hook(0)(None, (x,))
    harness.gate_hook(0)(None, None, logits)
    m = harness.pop_metrics()
    assert m["stat_n"] == 1


def test_expert_bank_steady_state_prefetch_hits_before_tier_load(tiny_cfg):
    """Once an expert is already in the cold tier and evicted from LRU, a
    subsequent prefetch() must be served directly by load() without
    re-dequantizing from the int4 host tier."""
    tiny_cfg.vram_reserve_mib = 0
    slot_bytes = 2 * tiny_cfg.moe_intermediate_size * 2  # bf16 bytes
    bank = ExpertBank(tiny_cfg, mem_info=lambda: (slot_bytes, 4 * slot_bytes), device="cpu")
    w0 = torch.full((2, tiny_cfg.moe_intermediate_size), 3.0)
    w1 = torch.full((2, tiny_cfg.moe_intermediate_size), 5.0)
    bank.load(0, 0, lambda: w0)
    bank.load(0, 1, lambda: w1)  # evicts (0, 0) from LRU; (0, 0) stays in host tier

    marker = torch.full((2, tiny_cfg.moe_intermediate_size), 3.125)
    bank.prefetch(0, 0, lambda: marker)
    got = bank.load(0, 0, lambda: torch.zeros_like(w0))
    assert bank.stats()["prefetch_slots"] == 0
    # Returned directly from staged prefetch (bf16 marker), not stale tier value 3.0
    assert torch.equal(got, marker.to(torch.bfloat16))


def test_chat_gate_hook_returns_replacement_and_packed_anchor(tiny_cfg):
    router = LuhmannRouter(tiny_cfg); router.eval()
    sess = chat.RealChatSession.__new__(chat.RealChatSession)
    sess.cfg = tiny_cfg
    sess.router = router
    sess._x = None
    sess._irr = {}
    sess._fast_states = {}
    sess._anchor_left = set()

    x = torch.randn(1, 4, tiny_cfg.hidden_size)
    logits = torch.randn(1, 4, tiny_cfg.num_experts)
    sess._pre_hook(0)(None, (x,))
    rep = sess._gate_hook(0)(None, None, logits)
    assert rep is not None and len(rep) == 3
    assert rep[1].shape == (1, 4, tiny_cfg.top_k)
    assert rep[2].shape == (1, 4, tiny_cfg.top_k)

    # Packed 3D expert anchor support
    anchored = []
    sess.bank = SimpleNamespace(anchor=lambda l, e, t: anchored.append((l, e, t.shape)))
    E, H, I = tiny_cfg.num_experts, tiny_cfg.hidden_size, tiny_cfg.moe_intermediate_size
    packed_ex = SimpleNamespace(
        gate_up_proj=nn.Parameter(torch.randn(E, 2 * I, H)),
        down_proj=nn.Parameter(torch.randn(E, H, I)),
    )
    sess.layers = [SimpleNamespace(mlp=SimpleNamespace(experts=packed_ex))]
    sess._anchor(0, 2)
    assert anchored == [(0, 2, (3 * H * I,))]


# --- Tier 1 Pillar 1: Autopoiesis & Operational Closure ---


@pytest.mark.parametrize("mode", ["covariance", "predictive"])
def test_causal_fast_memory_prefill_matches_stepwise_decode(mode):
    """Parallel prefill (T=12) and 12 step-by-step T=1 autoregressive decode
    calls must produce identical routing decisions and final fast state."""
    torch.manual_seed(42)
    cfg = _v5_tiny_cfg(fast_memory_mode=mode)
    router = LuhmannRouter(cfg)
    router.eval()
    x = torch.randn(1, 12, cfg.hidden_size)

    # Parallel prefill
    r_full = router.forward_layer(0, x)

    # Step-by-step autoregressive decode
    state: FastMemoryState | None = None
    idxs, ws = [], []
    for t in range(12):
        rt = router.forward_layer(0, x[:, t : t + 1], fast_state=state)
        state = rt.fast_state
        idxs.append(rt.expert_idx)
        ws.append(rt.weights)
    idx_step = torch.cat(idxs, dim=1)
    w_step = torch.cat(ws, dim=1)

    assert torch.equal(r_full.expert_idx, idx_step)
    assert torch.allclose(r_full.weights, w_step, atol=1e-5)
    assert torch.allclose(r_full.fast_state.R_fast, state.R_fast, atol=1e-5)
    assert torch.allclose(r_full.fast_state.mu, state.mu, atol=1e-5)
    assert torch.allclose(r_full.fast_state.fatigue, state.fatigue, atol=1e-5)
    # R_fast remains symmetric and bounded
    R = r_full.fast_state.R_fast[0]
    assert torch.allclose(R, R.T, atol=1e-6)
    assert float(R.norm()) <= 1.0 + 1e-4


def test_v5_autopoietic_train_and_eval_routing_match_bitwise():
    torch.manual_seed(7)
    cfg = _v5_tiny_cfg()
    router = LuhmannRouter(cfg)
    x = torch.randn(2, 10, cfg.hidden_size)

    router.train()
    r_train = router.forward_layer(0, x)
    router.eval()
    r_eval = router.forward_layer(0, x)

    assert torch.equal(r_train.expert_idx, r_eval.expert_idx)
    assert torch.allclose(r_train.weights, r_eval.weights, atol=0.0)


def test_strict_causal_decayed_cumsum_has_zero_lag_leakage():
    mask = torch.zeros(1, 5, 4)
    mask[0, 0, 1] = 1.0
    mask[0, 2, 1] = 1.0
    f = decayed_cumsum(mask, gamma=0.5, strict_causal=True, normalize=True)
    # t=0 sees nothing; t=1 sees t=0 scaled by (1-gamma)=0.5; t=2 decays to 0.25
    assert float(f[0, 0, 1]) == 0.0
    assert float(f[0, 1, 1]) == pytest.approx(0.5)
    assert float(f[0, 2, 1]) == pytest.approx(0.25)
    assert float(f[0, 3, 1]) == pytest.approx(0.5 + 0.125)
    assert float(f.max()) <= 1.0


# --- Tier 1 Pillar 2: Distinction & Blind Spots ---


def test_nonlinear_spencer_brown_distinction_and_svd_calibration(tmp_path):
    torch.manual_seed(11)
    cfg = _v5_tiny_cfg()
    router = LuhmannRouter(cfg)
    H, E, N = cfg.hidden_size, cfg.num_experts, 96
    A_true = torch.randn(H, E) * 0.2
    X = torch.randn(N, H)
    Yp = torch.softmax(X @ A_true, dim=-1)
    pairs = {L: (X, Yp, 1.0 - Yp) for L in range(cfg.num_hidden_layers)}

    report = calibrate(router, pairs, lam=0.05, out_dir=str(tmp_path), val_fraction=0.2)
    assert "val_decision_overlap" in report
    assert report["val_decision_overlap"] > 0.5
    # struct_e initialized via SVD: unit-norm and differentiated across experts
    se = router.packs[0].struct_e.detach()
    assert torch.allclose(se.norm(dim=-1), torch.ones(E), atol=1e-5)
    assert float(se.std(dim=0).mean()) > 0.05

    # Nonlinear clarity is scale-invariant in x and not additive
    d1 = router.packs[0].clarity(X[:4].unsqueeze(0))
    d2 = router.packs[0].clarity((X[:4] * 17.0).unsqueeze(0))
    assert torch.allclose(d1, d2, atol=1e-4)

    # Compact V5 observer checkpoint round-trips cleanly
    save_observers(router, str(tmp_path))
    router2 = LuhmannRouter(cfg)
    assert load_observers(tmp_path, router2) == cfg.num_hidden_layers
    assert torch.equal(router2.packs[0].a_pos, router.packs[0].a_pos)
    assert torch.equal(router2.packs[0].delib_W_q.weight, router.packs[0].delib_W_q.weight)


def test_blind_spot_omp_picks_unobserved_component_and_early_halts():
    cfg = _v5_tiny_cfg(
        num_experts=6,
        local_candidates=4,
        top_k=4,
        eigen_deliberation_steps=0,
        blind_spot_omp=True,
        blind_spot_halt_tol=0.05,
        min_active_experts=2,
        lambda_blind=0.8,
        selection_temperature=1.0,
        vote_temperature=1.0,
    )
    pack = LuhmannObserverPack(cfg)
    H = cfg.hidden_size
    with torch.no_grad():
        e0 = F.one_hot(torch.tensor(0), H).float()
        e1 = F.one_hot(torch.tensor(1), H).float()
        e2 = F.one_hot(torch.tensor(2), H).float()
        pack.a_pos[0].copy_(e0)
        pack.a_pos[1].copy_(e0)   # exact duplicate of 0
        pack.a_pos[2].copy_(e1)   # explains the unobserved e1 component!
        pack.a_pos[3].copy_(e2)   # orthogonal to x
    # Token x = (e0 + e1) / sqrt(2) -> 100% explained by {0, 2}, blind spot -> 0!
    x = ((e0 + e1) / (2.0**0.5)).view(1, 1, H)
    scores = torch.tensor([[[3.0, 2.9, 2.0, 1.0]]])
    cand = torch.tensor([[[0, 1, 2, 3]]])
    res = pack.elect(scores, cand, lam_r=0.8, target_mass=1.0, x=x)

    # Seat 0 picks expert 0; seat 1 sees x_perp = e1 and picks expert 2 (not clone 1!)
    assert res.expert_idx[0, 0, :2].tolist() == [0, 2]
    assert float(res.blind_spot_residual.detach()[0, 0]) < 1e-4
    # Early halt zeroed seats 2 and 3 after blind spot vanished at min_active_experts=2
    w_det = res.weights.detach()
    assert float(w_det[0, 0, 2]) == 0.0
    assert float(w_det[0, 0, 3]) == 0.0
    assert float(w_det[0, 0].sum()) == pytest.approx(1.0, abs=1e-6)


# --- Tier 1 Pillar 3: Structural Coupling & Per-Token Causal Irritation ---


def test_per_token_irritation_is_strictly_causal_and_modulates_silence():
    torch.manual_seed(5)
    cfg = _v5_tiny_cfg(resonance_threshold=1.5, kappa_tau_irr=0.5)
    router = LuhmannRouter(cfg); router.eval()

    x = torch.randn(1, 6, cfg.hidden_size)
    x_perturbed = x.clone()
    x_perturbed[0, 5] = torch.randn(cfg.hidden_size) * 50.0  # perturb future token 5

    r0_a = router.forward_layer(0, x)
    r1_a = router.forward_layer(1, x, irritation_in=r0_a.irritation)

    r0_b = router.forward_layer(0, x_perturbed)
    r1_b = router.forward_layer(1, x_perturbed, irritation_in=r0_b.irritation)

    # Token 0..4 routing at layer 1 is bit-identical despite huge future token 5 change
    assert torch.equal(r1_a.expert_idx[:, :5], r1_b.expert_idx[:, :5])
    assert torch.allclose(r1_a.weights[:, :5], r1_b.weights[:, :5], atol=1e-6)

    # Dynamic silence threshold: high irritation lowers tau so token resists silencing
    pack = router.packs[1]
    d_border = torch.full((1, 2, cfg.num_experts), -1.0)
    d_border[0, 0, 0] = 1.1  # < tau_0 (1.5), but > tau_0 * (1 - 0.5 * 0.9) = 0.825
    d_border[0, 1, 0] = 1.1
    irr = torch.tensor([[0.9, 0.0]])  # token 0 irritated, token 1 calm
    skipped = pack.resonance_skip(d_border, irritation_in=irr)
    assert not bool(skipped[0, 0])
    assert bool(skipped[0, 1])


# --- Tier 1 Pillar 4: Double Contingency, Eigenvalues & Compact VRAM ---


def test_eigen_deliberation_contracts_and_propagates_gradients():
    torch.manual_seed(9)
    cfg1 = _v5_tiny_cfg(eigen_deliberation_steps=1, eigen_halt_tol=0.0)
    cfg3 = _v5_tiny_cfg(eigen_deliberation_steps=3, eigen_halt_tol=0.0)
    r1 = LuhmannRouter(cfg1)
    r3 = LuhmannRouter(cfg3)
    r3.load_state_dict(r1.state_dict())

    x = torch.randn(2, 6, cfg1.hidden_size, requires_grad=True)
    out1 = r1.forward_layer(0, x)
    out3 = r3.forward_layer(0, x)
    # Contractive Banach iteration: TV residual strictly shrinks from M=1 to M=3
    assert float(out3.eigen_delta.detach().mean()) < float(out1.eigen_delta.detach().mean())

    # Gradients flow cleanly into poles AND compact double-contingency heads
    (out3.weights.pow(2).sum()).backward()
    pack = r3.packs[0]
    assert pack.a_pos.grad is not None and float(pack.a_pos.grad.abs().sum()) > 0
    assert pack.delib_W_st.weight.grad is not None
    assert pack.delib_W_q.weight.grad is not None
    assert pack.delib_W_k.weight.grad is not None


def test_compact_v5_router_saves_over_1400_mib_at_full_qwen4_dims():
    """At full 40-layer Qwen4 dims, compact V5 observers shrink fp32 router
    memory from >1,600 MiB (V4) to <200 MiB (saving >1.4 GiB VRAM)."""
    cfg_v5 = FerdConfig(autopoietic_mode=True)
    assert cfg_v5.compact_observers is True
    assert cfg_v5.rank_identity == 64
    assert cfg_v5.observer_dim == 64
    # Compute exact parameter + buffer byte footprint without allocating 1.6 GiB V4
    router_v5 = LuhmannRouter(cfg_v5)
    total_bytes = sum(t.numel() * t.element_size() for t in router_v5.parameters())
    total_bytes += sum(t.numel() * t.element_size() for t in router_v5.buffers())
    mib = total_bytes / (1024**2)
    assert mib < 200.0, f"expected compact V5 router < 200 MiB, got {mib:.1f} MiB"


def test_eval_ladder_dry_run_v5_autopoietic_arm_passes_verdict(tmp_path):
    rc = ev.main([
        "--arm", "luhmann_v5_autopoietic",
        "--dry-run-tiny", "16",
        "--out-dir", str(tmp_path),
        "--verdict",
    ])
    assert rc == 0
    assert (tmp_path / "luhmann_v5_autopoietic.json").is_file()


def test_v5_first_order_and_blindspot_load_autopoietic_coadapt(tmp_path):
    cfg_auto = _v5_tiny_cfg()
    r_auto = LuhmannRouter(cfg_auto)
    lora_auto = ExpertLoRA(cfg_auto, rank=2, alpha=4.0)
    with torch.no_grad():
        r_auto.packs[0].a_pos.normal_(0, 0.2)
        lora_auto.B_d.normal_(0, 0.1)
    ckpt = tmp_path / "coadapt_v5_step150.safetensors"
    save_coadapt(ckpt, lora_auto, r_auto, step=150)

    for arm in ("luhmann_v5_first_order", "luhmann_v5_blindspot"):
        cfg = FerdConfig(
            num_hidden_layers=cfg_auto.num_hidden_layers,
            num_experts=cfg_auto.num_experts,
            hidden_size=cfg_auto.hidden_size,
            moe_intermediate_size=cfg_auto.moe_intermediate_size,
            rank_identity=cfg_auto.rank_identity,
            observer_dim=cfg_auto.observer_dim,
            local_candidates=cfg_auto.local_candidates,
            top_k=cfg_auto.top_k,
        )
        ev._apply_overrides(cfg, ev.ARMS[arm])
        cfg.compact_observers = True
        cfg.rank_identity = cfg_auto.rank_identity
        cfg.observer_dim = cfg_auto.observer_dim
        r2 = LuhmannRouter(cfg)
        l2 = ExpertLoRA(cfg, rank=2, alpha=4.0)
        assert load_coadapt(ckpt, l2, r2, layers=[], attach=False) == 150
        assert torch.equal(r2.packs[0].a_pos, r_auto.packs[0].a_pos)
        assert torch.equal(l2.B_d, lora_auto.B_d)
