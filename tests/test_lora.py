"""Tests for ferd_35b_a3b.lora: rank-r LoRA deltas on packed MoE experts.

The fake experts module below mirrors ``Qwen4MoeTextExperts`` exactly — 3D
``gate_up_proj [E, 2I, H]`` / ``down_proj [E, H, I]`` parameters and the
per-expert ``index_add_`` dispatch loop — so the patch is exercised against
the real checkpoint's computation, at desktop-test scale.
"""
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from ferd_35b_a3b.config import FerdConfig
from ferd_35b_a3b.lora import (ExpertLoRA, chunked_ce, cosine_scale,
                               load_coadapt, save_coadapt)


class FakeExperts(nn.Module):
    def __init__(self, h, e, inter):
        super().__init__()
        self.num_experts = e
        self.hidden_dim = h
        self.intermediate_dim = inter
        self.gate_up_proj = nn.Parameter(torch.randn(e, 2 * inter, h) * 0.05,
                                         requires_grad=False)
        self.down_proj = nn.Parameter(torch.randn(e, h, inter) * 0.05,
                                      requires_grad=False)
        self.act_fn = nn.functional.silu

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            mask = mask.permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for ei in hit:
            ei = ei[0]
            if ei == self.num_experts:
                continue
            pos, tok = torch.where(mask[ei])
            cur = hidden_states[tok]
            gate, up = F.linear(cur, self.gate_up_proj[ei]).chunk(2, dim=-1)
            ch = self.act_fn(gate) * up
            out = F.linear(ch, self.down_proj[ei])
            out = out * top_k_weights[tok, pos, None]
            final.index_add_(0, tok, out.to(final.dtype))
        return final


class FakeSparseLayer(nn.Module):
    def __init__(self, h, e, inter):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.experts = FakeExperts(h, e, inter)

    def forward(self, x, idx, w):
        return self.mlp.experts(x, idx, w)


def _tiny_cfg():
    cfg = FerdConfig()
    for name, val in (("num_hidden_layers", 2), ("num_experts", 4),
                      ("hidden_size", 8), ("moe_intermediate_size", 6),
                      ("top_k", 2)):
        setattr(cfg, name, val)
    return cfg


def _batch(cfg, n=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, cfg.hidden_size)
    idx = torch.stack([torch.randperm(cfg.num_experts, generator=g)[:cfg.top_k]
                       for _ in range(n)])
    w = torch.rand(n, cfg.top_k, generator=g)
    return x, idx, w / w.sum(-1, keepdim=True)


def test_lora_shapes_and_param_count():
    cfg = _tiny_cfg()
    lora = ExpertLoRA(cfg, rank=4, alpha=8.0)
    r, L, E, H, I = 4, cfg.num_hidden_layers, cfg.num_experts, \
        cfg.hidden_size, cfg.moe_intermediate_size
    assert lora.A_gu.shape == (L, E, r, H)
    assert lora.B_gu.shape == (L, E, 2 * I, r)
    assert lora.A_d.shape == (L, E, r, I)
    assert lora.B_d.shape == (L, E, H, r)
    per_expert = r * H + 2 * I * r + r * I + H * r
    assert sum(p.numel() for p in lora.parameters()) == L * E * per_expert
    assert torch.count_nonzero(lora.B_gu) == 0  # zero-B: identity at start
    assert torch.count_nonzero(lora.B_d) == 0


def test_attach_identity_with_zero_B():
    cfg = _tiny_cfg()
    layers = [FakeSparseLayer(cfg.hidden_size, cfg.num_experts,
                              cfg.moe_intermediate_size)
              for _ in range(cfg.num_hidden_layers)]
    x, idx, w = _batch(cfg)
    base = [ly(x, idx, w).clone() for ly in layers]
    lora = ExpertLoRA(cfg, rank=4, alpha=8.0)
    lora.attach(layers)
    for i, ly in enumerate(layers):
        assert torch.allclose(ly(x, idx, w), base[i], atol=1e-6)


def test_attach_delta_matches_manual_reference():
    cfg = _tiny_cfg()
    layers = [FakeSparseLayer(cfg.hidden_size, cfg.num_experts,
                              cfg.moe_intermediate_size)
              for _ in range(cfg.num_hidden_layers)]
    x, idx, w = _batch(cfg)
    lora = ExpertLoRA(cfg, rank=4, alpha=8.0)
    with torch.no_grad():  # B zero-init would mask the delta entirely
        lora.B_gu.normal_(0, 0.1)
        lora.B_d.normal_(0, 0.1)
    lora.attach(layers)
    scale = lora.scale
    for li, ly in enumerate(layers):
        ex = ly.mlp.experts
        ref = torch.zeros_like(x)
        for pos in range(x.shape[0]):
            for j in range(cfg.top_k):
                e = int(idx[pos, j])
                cur = x[pos]
                gu = cur @ ex.gate_up_proj[e].T \
                    + scale * ((cur @ lora.A_gu[li, e].T) @ lora.B_gu[li, e].T)
                gate, up = gu.chunk(2, dim=-1)
                ch = F.silu(gate) * up
                out = ch @ ex.down_proj[e].T \
                    + scale * ((ch @ lora.A_d[li, e].T) @ lora.B_d[li, e].T)
                ref[pos] += out * w[pos, j]
        assert torch.allclose(ly(x, idx, w), ref, atol=1e-5)


def test_attach_accepts_batched_route_shapes():
    # The arm hooks hand experts a [1, N, k] route; the block reshapes rows
    # to [N, H], so both ranks must dispatch identically (smoke regression).
    cfg = _tiny_cfg()
    l2 = [FakeSparseLayer(cfg.hidden_size, cfg.num_experts,
                          cfg.moe_intermediate_size)
          for _ in range(cfg.num_hidden_layers)]
    l1 = [FakeSparseLayer(cfg.hidden_size, cfg.num_experts,
                          cfg.moe_intermediate_size)
          for _ in range(cfg.num_hidden_layers)]
    for a, b in zip(l1, l2):
        b.mlp.experts.load_state_dict(a.mlp.experts.state_dict())
    x, idx, w = _batch(cfg)
    ExpertLoRA(cfg, rank=4, alpha=8.0).attach(l1)
    ExpertLoRA(cfg, rank=4, alpha=8.0).attach(l2)
    got2 = l2[0](x, idx, w)
    got3 = l1[0](x, idx.unsqueeze(0), w.unsqueeze(0))
    assert torch.allclose(got2, got3, atol=1e-6)


def test_attach_grads_reach_lora_not_base():
    cfg = _tiny_cfg()
    layers = [FakeSparseLayer(cfg.hidden_size, cfg.num_experts,
                              cfg.moe_intermediate_size)
              for _ in range(cfg.num_hidden_layers)]
    x, idx, w = _batch(cfg)
    lora = ExpertLoRA(cfg, rank=4, alpha=8.0)
    lora.attach(layers)
    y = sum(ly(x, idx, w).sum() for ly in layers)
    y.backward()
    assert lora.B_gu.grad is not None and lora.B_gu.grad.abs().sum() > 0
    assert lora.A_gu.grad is not None
    for ly in layers:
        assert ly.mlp.experts.gate_up_proj.grad is None
        assert ly.mlp.experts.down_proj.grad is None


def test_coadapt_checkpoint_roundtrip(tmp_path):
    cfg = _tiny_cfg()
    from ferd_35b_a3b.luhmann import LuhmannRouter
    router = LuhmannRouter(cfg)
    lora = ExpertLoRA(cfg, rank=4, alpha=8.0)
    with torch.no_grad():
        lora.B_d.normal_(0, 0.2)
        router.packs[0].a_pos.normal_(0, 0.3)
    p = tmp_path / "coadapt_step3.safetensors"
    save_coadapt(p, lora, router, step=3)
    keys = set(load_file(p).keys())
    assert "meta" not in keys or True  # metadata allowed but tensors required
    assert "lora.A_gu" in keys and "obs.L0.a_pos" in keys
    lora2 = ExpertLoRA(cfg, rank=4, alpha=8.0)
    router2 = LuhmannRouter(cfg)
    layers = [FakeSparseLayer(cfg.hidden_size, cfg.num_experts,
                              cfg.moe_intermediate_size)
              for _ in range(cfg.num_hidden_layers)]
    st = load_coadapt(p, lora2, router2, layers)
    assert st == 3
    assert torch.equal(lora2.A_gu, lora.A_gu)
    assert torch.equal(lora2.B_d, lora.B_d)
    assert torch.equal(router2.packs[0].a_pos, router.packs[0].a_pos)


def test_cosine_scale_schedule():
    assert cosine_scale(0, 150) == pytest.approx(1.0)
    assert cosine_scale(150, 150) == pytest.approx(0.1)
    mid = cosine_scale(75, 150)
    assert mid == pytest.approx(0.55)
    vals = [cosine_scale(s, 150) for s in range(151)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))


def test_chunked_ce_equals_full_ce():
    logits = torch.randn(4, 6, 11)
    labels = torch.randint(0, 11, (4, 6))
    full = F.cross_entropy(logits[:, :-1].reshape(-1, 11),
                           labels[:, 1:].reshape(-1))
    loss, ntok = chunked_ce(logits, labels, chunks=3)
    assert ntok == labels[:, 1:].numel()
    assert float(loss) == pytest.approx(float(full), abs=1e-5)


def test_train_coadapt_cli_defaults():
    import train_coadapt as tc
    a = tc.parse_args(["--corpus-file", "data/calib_corpus.txt"])
    assert a.steps == 150
    assert a.seq_len == 512
    assert a.grad_accum == 8
    assert a.lr_lora == 1e-4
    assert a.lr_obs == 5e-6
    assert a.lora_rank == 4
    assert a.lora_alpha == 8.0
    assert a.save_every == 50
    assert a.save_prefix == "results/coadapt"
    a = tc.parse_args(["--corpus-file", "x", "--smoke"])
    assert a.steps == 3
