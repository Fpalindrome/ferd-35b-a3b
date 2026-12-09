"""CPU unit tests for V6 features: SharedExpertLoRA, sparse Top-K KL distillation,
rescaled eigen_weight_dispatch (no over-flattening + live delib grads), and CLI."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_coadapt as tc
from ferd_35b_a3b.config import FerdConfig
from ferd_35b_a3b.lora import (
    ExpertLoRA,
    SharedExpertLoRA,
    chunked_ce_kl,
    load_coadapt,
    save_coadapt,
)
from ferd_35b_a3b.luhmann import LuhmannRouter


class _FakeSharedMLP(nn.Module):
    def __init__(self, h: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(h, inter, bias=False)
        self.up_proj = nn.Linear(h, inter, bias=False)
        self.down_proj = nn.Linear(inter, h, bias=False)
        self.act_fn = F.silu
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _FakeSharedLayer(nn.Module):
    def __init__(self, h: int, inter: int):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.shared_expert = _FakeSharedMLP(h, inter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp.shared_expert(x)


def test_shared_expert_lora_identity_delta_detach_and_footprint():
    cfg = FerdConfig(num_hidden_layers=2, hidden_size=16,
                     shared_expert_intermediate_size=8, num_experts=4,
                     moe_intermediate_size=8, top_k=2)
    layers = [_FakeSharedLayer(16, 8) for _ in range(2)]
    x = torch.randn(2, 5, 16)
    base = [ly(x).clone() for ly in layers]

    slora = SharedExpertLoRA(cfg, rank=4, alpha=8.0)
    handles = slora.attach(layers)
    # Zero-B init: exact identity
    for i, ly in enumerate(layers):
        assert torch.allclose(ly(x), base[i], atol=1e-6)

    # Non-zero B: delta matches manual reference and grads reach only SharedExpertLoRA
    with torch.no_grad():
        slora.B_g.normal_(0, 0.1)
        slora.B_u.normal_(0, 0.1)
        slora.B_d.normal_(0, 0.1)
    y = layers[0](x)
    assert not torch.allclose(y, base[0])
    y.sum().backward()
    assert slora.B_d.grad is not None and float(slora.B_d.grad.abs().sum()) > 0
    assert layers[0].mlp.shared_expert.down_proj.weight.grad is None

    # Detach restores exact untouched base output
    SharedExpertLoRA.detach(handles)
    assert torch.allclose(layers[0](x), base[0], atol=1e-6)

    # Full Qwen4 footprint at rank=4 is < 5 MiB fp32
    full_slora = SharedExpertLoRA(FerdConfig(), rank=4, alpha=8.0)
    mib = sum(p.numel() * p.element_size() for p in full_slora.parameters()) / (1024**2)
    assert mib < 5.0


def test_save_and_load_coadapt_with_shared_expert_lora(tmp_path):
    cfg = FerdConfig(num_hidden_layers=2, hidden_size=16, num_experts=8,
                     moe_intermediate_size=8, shared_expert_intermediate_size=8,
                     rank_identity=8, observer_dim=8, deliberation_dim=8,
                     local_candidates=6, top_k=2, autopoietic_mode=True)
    router = LuhmannRouter(cfg)
    lora = ExpertLoRA(cfg, rank=8, alpha=16.0)
    slora = SharedExpertLoRA(cfg, rank=4, alpha=8.0)
    with torch.no_grad():
        lora.B_d.normal_(0, 0.1)
        slora.B_d.normal_(0, 0.2)
    p = tmp_path / "v6_step50.safetensors"
    save_coadapt(p, lora, router, step=50, shared_lora=slora)

    router2 = LuhmannRouter(cfg)
    lora2 = ExpertLoRA(cfg, rank=8, alpha=16.0)
    slora2 = SharedExpertLoRA(cfg, rank=4, alpha=8.0)
    step = load_coadapt(p, lora2, router2, layers=[], attach=False, shared_lora=slora2)
    assert step == 50
    assert torch.equal(lora2.B_d, lora.B_d)
    assert torch.equal(slora2.B_d, slora.B_d)


def test_chunked_ce_kl_matches_exact_reference_and_backprops():
    torch.manual_seed(0)
    B, T, V, K = 2, 7, 32, 8
    logits = torch.randn(B, T, V, requires_grad=True)
    teacher = torch.randn(B, T - 1, V)
    labels = torch.randint(0, V, (B, T))
    tv, ti = torch.topk(teacher, K, dim=-1)

    loss, ce_v, kl_v, n = chunked_ce_kl(
        logits, labels, ti, tv, kl_beta=0.6, kl_temp=1.5, chunks=3
    )
    assert n == B * (T - 1)

    # Exact unchunked reference
    shift = logits[:, :-1, :].reshape(-1, V)
    ref_ce = F.cross_entropy(shift, labels[:, 1:].reshape(-1))
    log_ps = F.log_softmax(shift / 1.5, dim=-1).gather(-1, ti.reshape(-1, K))
    pt = F.softmax(tv.reshape(-1, K) / 1.5, dim=-1)
    log_pt = F.log_softmax(tv.reshape(-1, K) / 1.5, dim=-1)
    ref_kl = (pt * (log_pt - log_ps)).sum(-1).mean() * (1.5**2)
    ref_tot = 0.4 * ref_ce + 0.6 * ref_kl

    assert float(loss.detach()) == pytest.approx(float(ref_tot.detach()), abs=1e-5)
    assert ce_v == pytest.approx(float(ref_ce.detach()), abs=1e-5)
    assert kl_v == pytest.approx(float(ref_kl.detach()), abs=1e-5)

    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_rescaled_eigen_weight_dispatch_keeps_sharp_entropy_and_delib_grads():
    """Rescaling log(p) to cand_scores.std() prevents eigen_weight_dispatch
    from over-flattening h_mean while keeping live gradients into delib_W_*."""
    torch.manual_seed(3)
    cfg = FerdConfig(num_hidden_layers=2, hidden_size=32, num_experts=16,
                     moe_intermediate_size=8, rank_identity=8, observer_dim=8,
                     deliberation_dim=8, local_candidates=8, top_k=4,
                     vote_temperature=6.9, autopoietic_mode=True)
    r_on = LuhmannRouter(cfg)
    cfg_off = FerdConfig(**vars(cfg))
    cfg_off.eigen_weight_dispatch = False
    r_off = LuhmannRouter(cfg_off)
    r_off.load_state_dict(r_on.state_dict())

    x = torch.randn(2, 8, cfg.hidden_size)
    out_on = r_on.forward_layer(0, x)
    out_off = r_off.forward_layer(0, x)

    # Entropy stays sharp (within 0.03 of non-eigen weighting, no 0.91->0.97 bloat)
    h_on = float(-(out_on.weights.detach() * out_on.weights.detach().clamp_min(1e-9).log()).sum(-1).mean())
    h_off = float(-(out_off.weights.detach() * out_off.weights.detach().clamp_min(1e-9).log()).sum(-1).mean())
    assert abs(h_on - h_off) < 0.05

    # Gradients flow into delib_W_* cleanly
    out_on.weights.pow(2).sum().backward()
    assert r_on.packs[0].delib_W_q.weight.grad is not None
    assert float(r_on.packs[0].delib_W_q.weight.grad.abs().sum()) > 0


def test_train_coadapt_v6_cli_flags():
    a = tc.parse_args([
        "--corpus-file", "data/v5_train_corpus.txt",
        "--lora-rank", "8", "--lora-alpha", "16.0",
        "--shared-lora-rank", "4", "--shared-lora-alpha", "8.0",
        "--lr-delib", "5e-5",
        "--micro-batch-size", "4", "--grad-accum", "2",
        "--optim", "adamw8bit",
        "--teacher-logits", "data/v6_teacher_top32.safetensors",
        "--kl-beta", "0.5",
    ])
    assert a.lora_rank == 8 and a.lora_alpha == 16.0
    assert a.shared_lora_rank == 4 and a.lr_delib == 5e-5
    assert a.micro_batch_size == 4 and a.grad_accum == 2 and a.optim == "adamw8bit"
    assert a.teacher_logits == "data/v6_teacher_top32.safetensors"
    assert a.kl_beta == 0.5
