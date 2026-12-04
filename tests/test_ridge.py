import json, math, torch, pytest
from pathlib import Path
from ferd_35b_a3b.config import FerdConfig
from ferd_35b_a3b.luhmann import LuhmannRouter
from ferd_35b_a3b.ridge import ridge_solve, collect_pairs, calibrate, save_observers

def test_ridge_solve_recovers_linear_map():
    torch.manual_seed(0)
    H, E, N, lam = 12, 6, 600, 1e-3
    A0 = torch.randn(H, E)
    X = torch.randn(N, H)
    Y = X @ A0 + 0.01 * torch.randn(N, E)
    A = ridge_solve(X, Y, lam)
    assert torch.allclose(X @ A, Y, atol=0.2)
    assert float((A - A0).abs().mean()) < 0.1

def test_ridge_lambda_ridge_penalty_shrinks():
    X = torch.randn(20, 4); Y = torch.randn(20, 3)
    loose = ridge_solve(X, Y, 0.0); tight = ridge_solve(X, Y, 50.0)
    assert (tight.norm() < loose.norm()).item()

def test_collect_pairs_shapes_and_persistence(tiny_cfg, tmp_path):
    router = LuhmannRouter(tiny_cfg); router.eval()
    batches = [torch.randn(2, 4, tiny_cfg.hidden_size) for _ in range(3)]
    pairs = collect_pairs(router, batches, str(tmp_path), competence_alpha=0.5,
                          calib_tokens=8)                       # stops mid-stream at 8 tokens
    for L in range(tiny_cfg.num_hidden_layers):
        X, Yp, Yn = pairs[L]
        assert X.shape == (8, tiny_cfg.hidden_size) and Yp.shape == (8, tiny_cfg.num_experts)
        assert X.dtype == torch.float32
        assert torch.allclose(Yp + Yn, torch.ones_like(Yp), atol=1e-6)
        assert (tmp_path / f"layer_{L}.safetensors").exists()

def test_calibrate_overwrites_poles_and_reports(tiny_cfg, tmp_path):
    router = LuhmannRouter(tiny_cfg); router.eval()
    torch.manual_seed(2)
    A_true = torch.randn(tiny_cfg.hidden_size, tiny_cfg.num_experts)
    pairs = {L: (X := torch.randn(64, tiny_cfg.hidden_size), X @ A_true, 1 - X @ A_true)
             for L in range(tiny_cfg.num_hidden_layers)}
    before = router.packs[0].a_pos.clone()
    # lam=1e-3 (not the CLI default 1.0): the ruling's penalty is relative to
    # tr(XᵀX)/H, so lam=1.0 shrinks this 64x32 fit by ~0.46 relative and no
    # atol near 0.2 could hold.
    report = calibrate(router, pairs, lam=1e-3, out_dir=str(tmp_path))
    assert not torch.equal(router.packs[0].a_pos, before)
    X, Yp, _ = pairs[0]
    assert torch.allclose(X @ router.packs[0].a_pos.T, Yp, atol=0.2)
    assert report["total_tokens"] == 64 * tiny_cfg.num_hidden_layers
    save_observers(router, str(tmp_path))
    from safetensors.torch import load_file
    sd = load_file(tmp_path / "observers.safetensors")
    assert f"L0.a_pos" in sd and f"L0.rel_mem_base" in sd
    assert (tmp_path / "struct_e.pt").exists()


def test_collect_pairs_blends_stock_probs(tiny_cfg, tmp_path):
    router = LuhmannRouter(tiny_cfg); router.eval()
    x = torch.randn(2, 4, tiny_cfg.hidden_size)
    probs = torch.softmax(torch.randn(2, 4, tiny_cfg.num_experts), dim=-1)
    pairs = collect_pairs(router, [x], str(tmp_path), competence_alpha=1.0,
                          calib_tokens=8, stock_probs_iter=[probs])
    X, Yp, Yn = pairs[0]
    assert torch.allclose(Yp, probs.reshape(8, -1), atol=1e-6)  # alpha=1 -> pure stock probs
    assert torch.allclose(Yp + Yn, torch.ones_like(Yp), atol=1e-6)


def test_calibrate_writes_report_json_with_residuals(tiny_cfg, tmp_path):
    router = LuhmannRouter(tiny_cfg); router.eval()
    torch.manual_seed(3)
    A_true = torch.randn(tiny_cfg.hidden_size, tiny_cfg.num_experts)
    pairs = {L: (X := torch.randn(32, tiny_cfg.hidden_size), X @ A_true, 1 - X @ A_true)
             for L in range(tiny_cfg.num_hidden_layers)}
    report = calibrate(router, pairs, lam=0.1, out_dir=str(tmp_path), competence_alpha=0.75)
    for L, entry in report["layers"].items():
        assert entry["n_tokens"] == 32 and entry["lam"] == 0.1
        assert 0.0 <= entry["residual_pos"] < 0.5               # noiseless linear target
        assert 0.0 <= entry["residual_neg"] < 0.5              # carries an unmarkable constant
    assert report["wall_seconds"] >= 0.0 and report["competence_alpha"] == 0.75
    save_observers(router, str(tmp_path))
    on_disk = json.loads((tmp_path / "calibration_report.json").read_text())
    assert on_disk["total_tokens"] == 32 * tiny_cfg.num_hidden_layers
    st = torch.load(tmp_path / "struct_e.pt")
    assert st.shape == (tiny_cfg.num_hidden_layers, tiny_cfg.num_experts, tiny_cfg.rank_identity)


def test_calibrate_refinement_noop_when_senate_inactive(tiny_cfg, tmp_path):
    # 4-layer config is single-band: the senate guard makes refinement a no-op
    # (no NaN loss, no crash) even with steps requested, in eval mode too.
    router = LuhmannRouter(tiny_cfg); router.train()
    for L in range(tiny_cfg.num_hidden_layers):
        router.forward_layer(L, torch.randn(1, 2, tiny_cfg.hidden_size))
    a_before = router.packs[0].a_pos.detach().clone()
    pairs = {L: (torch.randn(16, tiny_cfg.hidden_size),
                 torch.rand(16, tiny_cfg.num_experts),
                 torch.rand(16, tiny_cfg.num_experts))
             for L in range(tiny_cfg.num_hidden_layers)}
    report = calibrate(router, pairs, lam=1.0, out_dir=str(tmp_path),
                       senate_refine_steps=3)
    assert torch.isfinite(router.packs[0].a_pos).all()
    assert report["total_tokens"] == 16 * tiny_cfg.num_hidden_layers
    assert router.training  # prior mode restored


def test_calibrate_cli_tiny_debug_smoke(tmp_path):
    import calibrate as calibrate_cli

    rc = calibrate_cli.main([
        "--tiny-debug", "4",
        "--calib-tokens", "2048",
        "--competence-alpha", "0.5",
        "--lam", "1.0",
        "--pairs-dir", str(tmp_path / "pairs_v2"),
        "--out-dir", str(tmp_path),
    ])
    assert rc == 0
    assert (tmp_path / "observers.safetensors").exists()
    assert (tmp_path / "struct_e.pt").exists()
    report = json.loads((tmp_path / "calibration_report.json").read_text())
    assert report["total_tokens"] == 2048 * 4
    for entry in report["layers"].values():
        assert math.isfinite(entry["residual_pos"]) and math.isfinite(entry["residual_neg"])
    assert list((tmp_path / "pairs_v2").glob("layer_*.safetensors"))


def test_calibrate_cli_refuses_real_model_without_cuda(tmp_path, monkeypatch):
    import calibrate as calibrate_cli

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as exc:
        calibrate_cli.main(["--out-dir", str(tmp_path)])
    assert "CUDA" in str(exc.value)
