"""Tests for scripts/bench_real.py: the real-model per-arm bench runner.

The fake model below mimics the Qwen4 hook surface exactly — layers[i].mlp.gate
returns ``(router_logits, router_scores, router_indices)`` and the block
dispatches ``experts[idx] * weights`` — so the arm hooks are exercised against
the same tuple contract the checkpoint uses, without a 105 GiB download.
"""
import os
import pytest
import torch
import torch.nn as nn

import bench_real as br
from ferd_35b_a3b.luhmann import LuhmannRouter


class FakeGate(nn.Module):
    def __init__(self, h, e, top_k):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(e, h) * 0.02, requires_grad=False)
        self.top_k = top_k

    def forward(self, x):
        logits = x @ self.weight.T
        probs = torch.softmax(logits, dim=-1)
        vals, idx = torch.topk(probs, self.top_k, dim=-1)
        vals = vals / vals.sum(-1, keepdim=True)
        return logits, vals, idx


class FakeMLP(nn.Module):
    """Sparse block: a per-expert value vector replaces the expert MLPs."""

    def __init__(self, h, e, top_k):
        super().__init__()
        self.gate = FakeGate(h, e, top_k)
        self.expert_w = nn.Parameter(torch.randn(e, h) * 0.05,
                                     requires_grad=False)
        self.seen_idx = None

    def forward(self, x):
        _, weights, idx = self.gate(x)
        self.seen_idx = idx
        contrib = (weights.unsqueeze(-1) * self.expert_w[idx]).sum(-2)
        return x + contrib


class FakeLayer(nn.Module):
    def __init__(self, h, e, top_k):
        super().__init__()
        self.mlp = FakeMLP(h, e, top_k)

    def forward(self, x):
        return self.mlp(x)


class FakeModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        inner = nn.ModuleList(
            FakeLayer(cfg.hidden_size, cfg.num_experts, cfg.top_k)
            for _ in range(cfg.num_hidden_layers))
        self.norm = nn.LayerNorm(cfg.hidden_size)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.model = nn.Module()
        self.model.layers = inner

    def forward(self, input_ids):
        x = self.embed(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        return self.lm_head(self.norm(x))


def _setup(tiny_cfg):
    torch.manual_seed(3)
    cfg = tiny_cfg
    model = FakeModel(cfg)
    router = LuhmannRouter(cfg)
    router.eval()
    return cfg, model, router


def test_install_hooks_replace_dispatch_and_metrics(tiny_cfg):
    cfg, model, router = _setup(tiny_cfg)
    ids = torch.randint(0, cfg.vocab_size, (1, 24))
    with torch.no_grad():
        plain = model(ids)
        plain_idx = model.model.layers[1].mlp.seen_idx.clone()

        harness = br.ArmHarness(cfg, router, mode="replace")
        handles = br.install_hooks(model, harness)
        try:
            hooked = model(ids)
            hooked_idx = model.model.layers[1].mlp.seen_idx
        finally:
            for h in handles:
                h.remove()

    assert not torch.allclose(plain, hooked)          # arm actually rerouted
    assert hooked_idx.shape == (1, 24, cfg.top_k)
    assert not torch.equal(plain_idx, hooked_idx)     # committee != stock top-k
    m = harness.finish()
    assert 0.0 <= m["h_mean"] <= 1.0
    assert m["stance_cos"] <= 1.0
    assert harness.n_tokens == 24


def test_observe_mode_leaves_dispatch_stock(tiny_cfg):
    cfg, model, router = _setup(tiny_cfg)
    ids = torch.randint(0, cfg.vocab_size, (1, 24))
    with torch.no_grad():
        plain = model(ids)
        plain_idx = model.model.layers[0].mlp.seen_idx.clone()
        harness = br.ArmHarness(cfg, router, mode="observe")
        handles = br.install_hooks(model, harness)
        try:
            watched = model(ids)
            watched_idx = model.model.layers[0].mlp.seen_idx
        finally:
            for h in handles:
                h.remove()
    assert torch.allclose(plain, watched)             # pure stock model
    assert torch.equal(plain_idx, watched_idx)
    assert 0.0 <= harness.finish()["h_mean"] <= 1.0   # still scores committees


def test_random_mode_uniform_distinct(tiny_cfg):
    cfg, model, router = _setup(tiny_cfg)
    ids = torch.randint(0, cfg.vocab_size, (1, 24))
    with torch.no_grad():
        harness = br.ArmHarness(cfg, router, mode="random", seed=7)
        handles = br.install_hooks(model, harness)
        try:
            model(ids)
            idx = model.model.layers[0].mlp.seen_idx
        finally:
            for h in handles:
                h.remove()
    assert idx.shape == (1, 24, cfg.top_k)
    rows = idx[0]
    assert all(len(set(r.tolist())) == cfg.top_k for r in rows)  # distinct per token
    assert int(rows.max()) < cfg.num_experts


def test_run_arm_bench_metrics_complete(tiny_cfg):
    cfg, model, router = _setup(tiny_cfg)
    chunks = [torch.randint(0, cfg.vocab_size, (1, 20)) for _ in range(2)]
    metrics = br.run_arm_bench(model, router, cfg, chunks,
                               arm="luhmann_v4_committee40", seed=1)
    for key in ("bench", "arm", "ppl", "stock_ppl", "h_mean", "stance_cos",
                "peak_mib", "tok_s", "n_tokens"):
        assert key in metrics, key
    assert metrics["ppl"] > 0 and metrics["stock_ppl"] > 0
    # scored tokens = label positions, i.e. seq_len-1 per chunk
    assert metrics["n_tokens"] == sum(c.shape[1] - 1 for c in chunks) == 38
    assert metrics["peak_mib"] >= 0


def test_main_refuses_without_ferd_arm(monkeypatch, tmp_path):
    import run_eval_arm  # noqa: F401  (paths must be importable)
    monkeypatch.delenv("FERD_ARM", raising=False)
    corpus = tmp_path / "c.txt"
    corpus.write_text("hello world. " * 50, encoding="utf-8")
    rc = br.main(["--bench", "ppl", "--corpus-file", str(corpus)])
    assert rc == 2


def test_apply_tunings_sets_vote_temperature_and_silent_threshold(tiny_cfg):
    cfg = tiny_cfg
    tun = {"tau_silence": 0.75, "vote_temperature": 2.5,
           "stock_topk_entropy": 0.8, "tau_percentile": 15}
    br.apply_tunings(cfg, "luhmann_v4_committee40", tun)
    assert cfg.vote_temperature == pytest.approx(2.5)
    assert cfg.resonance_threshold == 0.0          # untouched for non-silent arms
    cfg.resonance_threshold = 0.05                 # the ARMS dry-run fallback
    br.apply_tunings(cfg, "luhmann_v4_silent_gate", tun)
    assert cfg.resonance_threshold == pytest.approx(0.75)   # calibrated tau wins


def test_main_refuses_luhmann_arm_without_tunings(monkeypatch, tmp_path):
    # A fitted-but-untuned observer pack routes at the wrong scale; the bench
    # must refuse before loading the 105 GiB checkpoint, not run a doomed arm.
    monkeypatch.setenv("FERD_ARM", "luhmann_v4_committee40")
    observers = tmp_path / "observers.safetensors"
    observers.write_bytes(b"")
    corpus = tmp_path / "c.txt"
    corpus.write_text("hello world. " * 50, encoding="utf-8")

    def boom(*a, **k):
        raise AssertionError("model load must not run before the tunings check")

    monkeypatch.setattr(br, "_load_model", boom)
    rc = br.main(["--bench", "ppl", "--corpus-file", str(corpus),
                  "--observers", str(observers)])
    assert rc == 2


def test_main_stock_arm_needs_no_tunings(monkeypatch, tmp_path):
    monkeypatch.setenv("FERD_ARM", "stock_top8")
    observers = tmp_path / "observers.safetensors"
    observers.write_bytes(b"")
    corpus = tmp_path / "c.txt"
    corpus.write_text("hello world. " * 50, encoding="utf-8")
    real = br.FerdConfig
    monkeypatch.setattr(br, "FerdConfig",
                        type("Stub", (), {"from_pretrained":
                                          staticmethod(lambda mid: real())}))
    called = []

    def boom(*a, **k):
        called.append(True)
        raise RuntimeError("reached model load")

    monkeypatch.setattr(br, "_load_model", boom)
    with pytest.raises(RuntimeError, match="reached model load"):
        br.main(["--bench", "ppl", "--corpus-file", str(corpus),
                 "--observers", str(observers)])
    assert called == [True]


def test_main_refuses_missing_coadapt_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setenv("FERD_ARM", "luhmann_v4_committee40")
    observers = tmp_path / "observers.safetensors"
    (tmp_path / "calibration_tunings.json").write_text(
        '{"tau_silence": 0.7, "vote_temperature": 2.0, '
        '"stock_topk_entropy": 0.8, "tau_percentile": 15}', encoding="utf-8")
    observers.write_bytes(b"")
    corpus = tmp_path / "c.txt"
    corpus.write_text("hello world. " * 50, encoding="utf-8")

    def boom(*a, **k):
        raise AssertionError("model load must not run before the coadapt check")

    monkeypatch.setattr(br, "_load_model", boom)
    rc = br.main(["--bench", "ppl", "--corpus-file", str(corpus),
                  "--observers", str(observers),
                  "--coadapt", str(tmp_path / "missing.safetensors")])
    assert rc == 2


def test_ppl_bench_name_roundtrip(tiny_cfg):
    import run_eval_arm as ev
    assert "ppl" in ev.BENCH_ARMS
