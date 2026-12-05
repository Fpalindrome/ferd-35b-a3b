import json, math, os, subprocess, sys, torch, pytest
from pathlib import Path
from types import SimpleNamespace
from ferd_35b_a3b.config import FerdConfig
from ferd_35b_a3b.luhmann import LuhmannRouter, _standardize_d
from ferd_35b_a3b.ridge import (
    ridge_solve, collect_pairs, calibrate, save_observers, load_observers,
)
from safetensors.torch import load_file, save_file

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
    # Y_pos is a probability distribution (what collect_pairs caches), and the
    # decision target is the centered probability itself: loss mass sits on the
    # marked experts, which is what the ranking must reproduce.
    router = LuhmannRouter(tiny_cfg); router.eval()
    torch.manual_seed(2)
    # Soft, stock-like competence: saturated one-hot targets are not linear in
    # X at any sample size, and the real stock router is near-uniform.
    A_true = torch.randn(tiny_cfg.hidden_size, tiny_cfg.num_experts) * 0.1
    pairs = {L: (X := torch.randn(64, tiny_cfg.hidden_size),
                 torch.softmax(0.5 * (X @ A_true), dim=-1), None)
             for L in range(tiny_cfg.num_hidden_layers)}
    before = router.packs[0].a_pos.clone()
    # lam=1e-3 (not the CLI default 1.0): the ruling's penalty is relative to
    # tr(XᵀX)/H, so lam=1.0 shrinks this 64x32 fit by ~0.46 relative and no
    # atol near 0.2 could hold.
    report = calibrate(router, pairs, lam=1e-3, out_dir=str(tmp_path))
    assert not torch.equal(router.packs[0].a_pos, before)
    X, Yp, _ = pairs[0]
    Yt = Yp - Yp.mean(dim=-1, keepdim=True)
    # probabilities saturate (softmax is nonlinear in X), so unlike the old
    # log target this fit keeps a real relative residual; what must hold is
    # that the poles land on the decision target at probability scale.
    assert float((X @ router.packs[0].a_pos.T - Yt).norm() / Yt.norm()) < 0.5
    assert report["layers"][0]["residual_pos"] < 0.5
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
    pairs = {L: (X := torch.randn(32, tiny_cfg.hidden_size),
                 torch.softmax(0.3 * (X @ A_true), dim=-1), None)
             for L in range(tiny_cfg.num_hidden_layers)}
    report = calibrate(router, pairs, lam=0.1, out_dir=str(tmp_path), competence_alpha=0.75)
    for entry in report["layers"].values():
        assert entry["n_tokens"] == 32 and entry["lam"] == 0.1
        # centered-logit targets are smooth in X: a lam=0.1 ridge fits them to
        # well under their own scale; the neg target keeps its masked zero band.
        assert 0.0 <= entry["residual_pos"] < 1.0
        assert 0.0 <= entry["residual_neg"] < 1.0
    assert report["wall_seconds"] >= 0.0 and report["competence_alpha"] == 0.75
    save_observers(router, str(tmp_path))
    on_disk = json.loads((tmp_path / "calibration_report.json").read_text())
    assert on_disk["total_tokens"] == 32 * tiny_cfg.num_hidden_layers
    st = torch.load(tmp_path / "struct_e.pt")
    assert st.shape == (tiny_cfg.num_hidden_layers, tiny_cfg.num_experts, tiny_cfg.rank_identity)


def test_calibrate_refinement_runs_without_senate(tiny_cfg, tmp_path):
    # 4-layer config is single-band: the senate term is vacuous, but refinement
    # still aligns d with the stock logit targets (clarity term alone), stays
    # finite, and restores prior mode.
    router = LuhmannRouter(tiny_cfg); router.train()
    for L in range(tiny_cfg.num_hidden_layers):
        router.forward_layer(L, torch.randn(1, 2, tiny_cfg.hidden_size))
    a_before = router.packs[0].a_pos.detach().clone()
    pairs = {L: (torch.randn(16, tiny_cfg.hidden_size),
                 torch.softmax(torch.randn(16, tiny_cfg.num_experts), dim=-1), None)
             for L in range(tiny_cfg.num_hidden_layers)}
    report = calibrate(router, pairs, lam=1.0, out_dir=str(tmp_path),
                       senate_refine_steps=3)
    assert report["senate_refine"]["steps_run"] == 3
    assert torch.isfinite(router.packs[0].a_pos).all()
    assert not torch.equal(a_before, router.packs[0].a_pos)
    assert report["total_tokens"] == 16 * tiny_cfg.num_hidden_layers
    assert router.training  # prior mode restored


def _decision_fixture(H, E, N, seed=0, decay=1.0):
    """Hidden states with a Qwen-like decaying singular spectrum and a linear
    softmax teacher — the regime the calibration must identify in. The teacher
    stays soft (per-logit std 1, stock competence near-uniform): saturated
    one-hot targets are not linear in X at any sample size."""
    torch.manual_seed(seed)
    s = torch.tensor([(i + 1.0) ** -decay for i in range(H)])
    X = torch.randn(N, H) @ torch.diag(s) @ torch.linalg.qr(torch.randn(H, H))[0]
    p = torch.softmax(X @ (torch.randn(H, E) / H ** 0.5), dim=-1)
    return X, p


def _full_geom_cfg():
    """Observer geometry matching the locked Qwen4 defaults (od == ri == H):
    the clarity readout is then an isometry, so closed-form poles transfer to
    the clarity field exactly. tiny_cfg's od=8 subspace cannot carry it."""
    return FerdConfig(num_hidden_layers=4, hidden_size=32, num_experts=16,
                      num_experts_per_tok=4, top_k=4, moe_intermediate_size=8,
                      rank_identity=32, observer_dim=32)


def test_calibrate_reports_decision_overlap(tmp_path):
    """The calibration report must carry the decision-level fidelity the ladder
    actually measures: top-k overlap between the clarity ranking and the stock
    top-k on the calibration stream. Residuals at logit scale hid the failure
    mode (residual 0.15 while only 2/8 experts per token agreed)."""
    cfg = _full_geom_cfg()
    router = LuhmannRouter(cfg); router.eval()
    X, p = _decision_fixture(cfg.hidden_size, cfg.num_experts, 64, decay=0.4)
    pairs = {L: (X, p, None) for L in range(cfg.num_hidden_layers)}
    report = calibrate(router, pairs, lam=0.05, out_dir=str(tmp_path),
                       senate_refine_steps=0)
    assert 0.0 <= report["decision_overlap"] <= 1.0
    assert report["decision_overlap"] > 0.5
    for L in range(cfg.num_hidden_layers):
        assert 0.0 <= report["layers"][L]["decision_overlap"] <= 1.0


def test_senate_refine_sees_beyond_the_first_window(tmp_path):
    """Refinement must cycle through the calibration stream, not polish the
    same leading window 200 times: at od=H the poles have ~4k parameters per
    layer, and 200 Adam steps on 64 tokens memorizes them while dragging the
    closed-form fit for every other token (round-2 post-refinements destroyed
    bare-pole overlap exactly this way)."""
    cfg = _full_geom_cfg()
    torch.manual_seed(5)
    r1 = LuhmannRouter(cfg)
    torch.manual_seed(5)
    r2 = LuhmannRouter(cfg)
    assert torch.equal(r1.packs[0].a_pos, r2.packs[0].a_pos)
    X, p = _decision_fixture(cfg.hidden_size, cfg.num_experts, 128,
                             seed=1, decay=0.4)
    X2, p2 = _decision_fixture(cfg.hidden_size, cfg.num_experts, 128,
                               seed=7, decay=0.4)
    # identical leading 64 tokens, disjoint remainder
    pairs1 = {0: (X, p, None)}
    pairs2 = {0: (torch.cat([X[:64], X2[64:]]),
                  torch.cat([p[:64], p2[64:]]), None)}
    from ferd_35b_a3b.ridge import _senate_refine
    _senate_refine(r1, pairs1, 40)
    _senate_refine(r2, pairs2, 40)
    assert not torch.equal(r1.packs[0].a_pos, r2.packs[0].a_pos), \
        "refine ignored every token outside the first window"


def test_senate_refine_does_not_degrade_decision_overlap(tmp_path):
    """Cosine/logit-scale alignment can raise field correlation while shredding
    the top-k ranking (real pairs: cos +0.88 but overlap 0.26). Refinement must
    not leave the decision overlap below the closed-form fit — including on the
    tail of the stream, which a leading-window-only polish never sees."""
    cfg = _full_geom_cfg()
    X, p = _decision_fixture(cfg.hidden_size, cfg.num_experts, 256,
                             seed=1, decay=0.4)
    mk = lambda: {L: (X.clone(), p.clone(), None)
                  for L in range(cfg.num_hidden_layers)}
    r0 = LuhmannRouter(cfg); r0.eval()
    fit = calibrate(r0, mk(), lam=0.05, out_dir=str(tmp_path), senate_refine_steps=0)
    r1 = LuhmannRouter(cfg); r1.eval()
    ref = calibrate(r1, mk(), lam=0.05, out_dir=str(tmp_path), senate_refine_steps=120)
    assert ref["decision_overlap"] > 0.9
    assert ref["decision_overlap"] >= fit["decision_overlap"] - 0.02
    from ferd_35b_a3b.ridge import _topk_overlap
    with torch.no_grad():
        tail = X[128:]
        ov_fit = _topk_overlap(r0.packs[0].clarity(tail.unsqueeze(0))[0], p[128:], 4)
        ov_ref = _topk_overlap(r1.packs[0].clarity(tail.unsqueeze(0))[0], p[128:], 4)
    assert ov_ref >= ov_fit - 0.02


def test_senate_refine_restores_clarity_faithfulness(tmp_path):
    """Refinement must actually pull the clarity field back onto the stock-logit
    field. Starting from scrambled expert signatures, MSE + lr-1e-3 SGD cannot
    do it (the field rides at init scale; the loss moves ~1e-4 in 200 steps),
    so the pass needs a scale-free loss and a real optimizer."""
    cfg = FerdConfig(num_hidden_layers=1, hidden_size=16, num_experts=8,
                     num_experts_per_tok=8, top_k=4, moe_intermediate_size=8,
                     rank_identity=16, observer_dim=16)
    torch.manual_seed(3)
    router = LuhmannRouter(cfg)
    with torch.no_grad():
        router.packs[0].struct_e.normal_(std=1.0)      # scramble the signatures
    A_true = torch.randn(16, 8)
    X = torch.randn(96, 16)
    p = torch.softmax(X @ A_true, dim=-1)
    pairs = {0: (X, p, p.clone())}
    calibrate(router, pairs, lam=1.0, out_dir=str(tmp_path), senate_refine_steps=200)
    lp = torch.log(p.clamp_min(torch.finfo(torch.float32).tiny))
    t = lp - lp.mean(dim=-1, keepdim=True)
    with torch.no_grad():
        d = router.packs[0].clarity(X.unsqueeze(0))[0]
    d = d - d.mean(dim=-1, keepdim=True)
    cos = (d * t).sum(-1) / (d.norm(dim=-1) * t.norm(dim=-1) + 1e-9)
    assert float(cos.mean()) > 0.9


def test_calibrate_cli_warns_below_decision_token_floor(tmp_path):
    """N >= 8192 is a measured floor, not a preference: at N=2048 == H the
    ridge is underdetermined and heldout top-8 overlap tops out near 0.7;
    decision fidelity needs ~8x the tokens (round-3 GPU ladder evidence)."""
    import calibrate as calibrate_cli

    with pytest.warns(UserWarning, match="8192"):
        rc = calibrate_cli.main([
            "--tiny-debug", "4",
            "--calib-tokens", "2048",
            "--competence-alpha", "0.5",
            "--lam", "1.0",
            "--pairs-dir", str(tmp_path / "pairs_floor"),
            "--out-dir", str(tmp_path),
        ])
    assert rc == 0


def test_calibrate_cli_tiny_debug_smoke(tmp_path):
    import calibrate as calibrate_cli

    rc = calibrate_cli.main([
        "--tiny-debug", "4",
        "--calib-tokens", "8192",
        "--competence-alpha", "0.5",
        "--lam", "1.0",
        "--pairs-dir", str(tmp_path / "pairs_v2"),
        "--out-dir", str(tmp_path),
    ])
    assert rc == 0
    assert (tmp_path / "observers.safetensors").exists()
    assert (tmp_path / "struct_e.pt").exists()
    report = json.loads((tmp_path / "calibration_report.json").read_text())
    assert report["total_tokens"] == 8192 * 4
    for entry in report["layers"].values():
        assert math.isfinite(entry["residual_pos"]) and math.isfinite(entry["residual_neg"])
    assert list((tmp_path / "pairs_v2").glob("layer_*.safetensors"))


def test_calibrate_cli_refuses_real_model_without_cuda(tmp_path, monkeypatch, capsys):
    import calibrate as calibrate_cli

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as exc:
        calibrate_cli.main(["--out-dir", str(tmp_path)])
    assert exc.value.code == 2
    assert "CUDA" in capsys.readouterr().err


def test_calibrate_cli_refuses_missing_corpus_with_rc2(tmp_path, monkeypatch, capsys):
    import calibrate as calibrate_cli

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(SystemExit) as exc:
        calibrate_cli.main(["--out-dir", str(tmp_path)])
    assert exc.value.code == 2
    assert "--corpus-file" in capsys.readouterr().err


def test_calibrate_cli_no_cuda_refusal_exits_2_as_a_process(tmp_path):
    """The documented CLI contract: a refusal is exit 2, measured in a real
    subprocess. ``-1`` (not "") because an empty CUDA_VISIBLE_DEVICES is ignored
    by the CUDA runtime on Windows."""
    script = Path(__file__).resolve().parents[1] / "scripts" / "calibrate.py"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1",
               PYTHONPATH=str(script.parents[1] / "src"))
    proc = subprocess.run([sys.executable, str(script), "--out-dir", str(tmp_path)],
                          capture_output=True, text=True, env=env)
    assert proc.returncode == 2, proc.stderr
    assert "CUDA" in proc.stderr and "Traceback" not in proc.stderr
    assert not list(tmp_path.glob("observers.safetensors"))


def test_load_observers_roundtrip_is_bitwise(tiny_cfg, tmp_path):
    """save -> load reproduces the observer's inputs bit for bit, and the live
    session delta stays out of the file (rel_mem comes back as rel_mem_base)."""
    torch.manual_seed(3)
    src = LuhmannRouter(tiny_cfg); src.eval()
    for pack in src.packs:
        pack.a_pos.data = pack.a_pos.data + 0.05
        pack.W_id.weight.data = pack.W_id.weight.data * 1.3
    save_observers(src, str(tmp_path))
    for pack in src.packs:
        pack.rel_mem.add_(0.5)                      # a session the file must not carry

    torch.manual_seed(9)
    dst = LuhmannRouter(tiny_cfg); dst.eval()
    assert load_observers(tmp_path / "observers.safetensors", dst) == tiny_cfg.num_hidden_layers

    x = torch.randn(1, 4, tiny_cfg.hidden_size)
    for L in range(tiny_cfg.num_hidden_layers):
        assert torch.equal(dst.packs[L].clarity(x), src.packs[L].clarity(x))
        assert torch.equal(dst.packs[L].rel_mem_base, src.packs[L].rel_mem_base)
        assert torch.equal(dst.packs[L].rel_mem, dst.packs[L].rel_mem_base)
        assert torch.equal(dst.packs[L].m, src.packs[L].m)
    assert not torch.equal(dst.packs[0].rel_mem, src.packs[0].rel_mem)


def test_load_observers_accepts_a_directory(tiny_cfg, tmp_path):
    src = LuhmannRouter(tiny_cfg)
    save_observers(src, str(tmp_path))
    dst = LuhmannRouter(tiny_cfg)
    assert load_observers(tmp_path, dst) == tiny_cfg.num_hidden_layers


def test_load_observers_missing_key_raises(tiny_cfg, tmp_path):
    src = LuhmannRouter(tiny_cfg)
    save_observers(src, str(tmp_path))
    path = tmp_path / "observers.safetensors"
    tensors = load_file(path)
    del tensors[f"L{tiny_cfg.num_hidden_layers - 1}.W_id.weight"]
    save_file(tensors, path)
    with pytest.raises(KeyError, match="W_id.weight"):
        load_observers(path, LuhmannRouter(tiny_cfg))


def test_load_observers_rejects_a_bigger_model_file(tiny_cfg, tmp_path):
    """A 6-layer checkpoint's observers must not load into a 4-layer router with
    two layers silently dropped: the extra layers are the whole point of the
    mismatch."""
    big = FerdConfig(
        num_hidden_layers=tiny_cfg.num_hidden_layers + 2,
        num_experts=tiny_cfg.num_experts, hidden_size=tiny_cfg.hidden_size,
        moe_intermediate_size=tiny_cfg.moe_intermediate_size,
        rank_identity=tiny_cfg.rank_identity, observer_dim=tiny_cfg.observer_dim,
        local_candidates=tiny_cfg.local_candidates, top_k=tiny_cfg.top_k,
    )
    save_observers(LuhmannRouter(big), str(tmp_path))
    with pytest.raises(ValueError, match=r"carries 6 layers for a 4-layer router"):
        load_observers(tmp_path / "observers.safetensors", LuhmannRouter(tiny_cfg))


def test_load_observers_shape_mismatch_raises(tiny_cfg, tmp_path):
    src = LuhmannRouter(tiny_cfg)
    save_observers(src, str(tmp_path))
    path = tmp_path / "observers.safetensors"
    tensors = load_file(path)
    tensors["L0.a_pos"] = torch.zeros(3, 3)
    save_file(tensors, path)
    with pytest.raises(ValueError, match="L0.a_pos"):
        load_observers(path, LuhmannRouter(tiny_cfg))


# --- senate refinement (spec 4): the pass must actually run


def _band_cfg():
    """12 layers spans the syntactic and semantic depth bands, so the senate is
    active; tiny dims keep the refinement forwards cheap on CPU."""
    return FerdConfig(num_hidden_layers=12, num_experts=16, hidden_size=32,
                      moe_intermediate_size=8, rank_identity=8, observer_dim=8,
                      local_candidates=8, top_k=4)


def _shared_pairs(cfg):
    """One hidden stream shared by every layer: the fitted poles come out the
    same everywhere, so the senate's cross-band penalty is real (cos ~ 1)
    instead of an empty relu."""
    torch.manual_seed(1)
    X = torch.randn(48, cfg.hidden_size)
    Yp = torch.rand(48, cfg.num_experts)
    return {L: (X, Yp, 1.0 - Yp) for L in range(cfg.num_hidden_layers)}


def test_calibrate_senate_refinement_actually_refines(tmp_path):
    cfg = _band_cfg()
    pairs = _shared_pairs(cfg)

    def build():
        torch.manual_seed(0)
        router = LuhmannRouter(cfg)
        router.eval()                       # inference-time calibration
        return router

    plain = build()
    calibrate(plain, pairs, lam=1.0, out_dir=str(tmp_path / "plain"),
              senate_refine_steps=0)
    refined = build()
    report = calibrate(refined, pairs, lam=1.0, out_dir=str(tmp_path / "refined"),
                       senate_refine_steps=2)

    refine = report["senate_refine"]
    assert refine["steps_requested"] == 2 and refine["steps_run"] == 2
    assert refine["loss_start"] > 0.0
    assert refine["loss_end"] <= refine["loss_start"]
    # Same seed, same pairs: any pole difference is the refinement, and it needs
    # a live rep graph per step (a second backward through the first graph raises).
    assert not torch.equal(plain.packs[0].a_pos, refined.packs[0].a_pos)
    assert not refined.training                     # prior mode restored


def test_calibrate_refinement_reports_loss_when_senate_declines(tmp_path, tiny_cfg):
    """Single-band (4-layer) config: the cross-band mask is empty, so only the
    clarity term drives refinement — it still runs the requested steps and
    reports a finite loss."""
    torch.manual_seed(0)
    router = LuhmannRouter(tiny_cfg); router.eval()
    pairs = {L: (torch.randn(24, tiny_cfg.hidden_size),
                 torch.softmax(torch.randn(24, tiny_cfg.num_experts), dim=-1), None)
             for L in range(tiny_cfg.num_hidden_layers)}
    report = calibrate(router, pairs, lam=1.0, out_dir=str(tmp_path),
                       senate_refine_steps=2)
    assert report["senate_refine"]["steps_requested"] == 2
    assert report["senate_refine"]["steps_run"] == 2
    assert report["senate_refine"]["loss_start"] is not None
    assert math.isfinite(report["senate_refine"]["loss_start"])
    assert torch.isfinite(router.packs[0].a_pos).all()


def test_calibrate_clamps_refine_steps_instead_of_raising(tmp_path):
    cfg = _band_cfg()
    torch.manual_seed(0)
    router = LuhmannRouter(cfg); router.eval()
    report = calibrate(router, _shared_pairs(cfg), lam=1.0, out_dir=str(tmp_path),
                       senate_refine_steps=9)
    assert report["senate_refine"]["steps_requested"] == 9
    assert report["senate_refine"]["steps_run"] == 9     # 9 < the 0..200 window

    import ferd_35b_a3b.ridge as ridge_mod
    assert ridge_mod._MAX_SENATE_REFINE_STEPS == 200

    torch.manual_seed(0)
    router = LuhmannRouter(cfg); router.eval()
    report = calibrate(router, _shared_pairs(cfg), lam=1.0, out_dir=str(tmp_path),
                       senate_refine_steps=-2)
    assert report["senate_refine"]["steps_requested"] == -2
    assert report["senate_refine"]["steps_run"] == 0


def test_calibrate_cli_model_load_failure_exits_2(tmp_path, monkeypatch, capsys):
    """A checkpoint that cannot be loaded is a refusal (rc 2, one line), not a
    traceback from inside transformers."""
    import calibrate as calibrate_cli

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("hello there general kenobi", encoding="utf-8")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(SystemExit) as exc:
        calibrate_cli.main(["--model", "nowhere/nope", "--corpus-file", str(corpus),
                            "--out-dir", str(tmp_path)])
    err = capsys.readouterr().err
    assert exc.value.code == 2
    assert "nowhere/nope" in err and "Traceback" not in err

# --- calibrate CLI: memory-feasible checkpoint loading (--load auto|bf16) ---

def _calibrate_cli():
    import calibrate
    return calibrate


def test_cli_load_auto_uses_device_map_and_disk_offload(tmp_path, monkeypatch):
    import transformers, torch as t
    cli = _calibrate_cli()
    seen = {}

    class FakeModel:
        def to(self, device):
            seen["to"] = device
            return self

        def eval(self):
            return self

    def fake_model_fp(cls, model_id, **kw):
        seen["model_kwargs"] = kw
        return FakeModel()

    def fake_tok_fp(cls, model_id, **kw):
        return SimpleNamespace(id=model_id)

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        classmethod(fake_model_fp))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        classmethod(fake_tok_fp))
    args = cli.parse_args(["--model", "M", "--corpus-file", "c.txt",
                           "--load", "auto", "--offload-dir", str(tmp_path / "off")])
    tok, model = cli._load_model(args)
    kw = seen["model_kwargs"]
    assert kw["device_map"] == "auto"
    assert kw["dtype"] is t.bfloat16
    assert kw["offload_folder"] == str(tmp_path / "off")
    assert set(kw["max_memory"]) == {0, "cpu"}
    assert "to" not in seen  # auto mode must NOT force the whole model onto one device


def test_cli_load_bf16_moves_whole_model_to_cuda(monkeypatch):
    import transformers
    cli = _calibrate_cli()
    seen = {}

    class FakeModel:
        def to(self, device):
            seen["to"] = device
            return self

        def eval(self):
            return self

    def fake_model_fp(cls, mid, **kw):
        seen["model_kwargs"] = kw
        return FakeModel()

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        classmethod(fake_model_fp))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        classmethod(lambda cls, mid, **kw: SimpleNamespace(id=mid)))
    args = cli.parse_args(["--model", "M", "--corpus-file", "c.txt", "--load", "bf16"])
    tok, model = cli._load_model(args)
    assert seen["to"] == "cuda"
    assert "device_map" not in seen["model_kwargs"]


def test_cli_load_defaults_to_auto():
    cli = _calibrate_cli()
    assert cli.parse_args([]).load == "auto"


def test_decoder_layers_resolution_variants():
    cli = _calibrate_cli()
    L = ["layer0", "layer1"]
    for shape in (
        SimpleNamespace(model=SimpleNamespace(layers=L)),                          # ForCausalLM
        SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(layers=L))),  # multimodal wrapper
        SimpleNamespace(language_model=SimpleNamespace(layers=L)),
    ):
        assert cli._decoder_layers(shape) == L
    with pytest.raises(ValueError, match="no decoder layer list"):
        cli._decoder_layers(SimpleNamespace())

def test_cli_tokenizer_trust_remote_code_flag(monkeypatch):
    import transformers
    cli = _calibrate_cli()
    seen = {}

    class FakeModel:
        def to(self, d): return self
        def eval(self): return self

    def fake_tok_fp(cls, mid, **kw):
        seen["tok_kwargs"] = kw
        return SimpleNamespace(id=mid)

    def fake_model_fp(cls, mid, **kw):
        return FakeModel()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        classmethod(fake_tok_fp))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        classmethod(fake_model_fp))
    cli._load_model(cli.parse_args(["--model", "M", "--corpus-file", "c.txt"]))
    assert seen["tok_kwargs"]["trust_remote_code"] is False
    cli._load_model(cli.parse_args(["--model", "M", "--corpus-file", "c.txt",
                                    "--trust-remote-code"]))
    assert seen["tok_kwargs"]["trust_remote_code"] is True


# --- logit-scale targets + calibration tunings (post-ladder remediation)


def _prob_pairs(cfg, n=48, seed=7):
    torch.manual_seed(seed)
    X = torch.randn(n, cfg.hidden_size)
    Yp = torch.softmax(torch.randn(n, cfg.num_experts), dim=-1)
    return {L: (X, Yp, 1.0 - Yp) for L in range(cfg.num_hidden_layers)}


def test_calibrate_fits_decision_targets(tiny_cfg, tmp_path, monkeypatch):
    import ferd_35b_a3b.ridge as ridge_mod

    router = LuhmannRouter(tiny_cfg); router.eval()
    pairs = _prob_pairs(tiny_cfg)
    captured = []
    orig = ridge_mod.ridge_solve

    def spy(X, Y, lam):
        captured.append(Y.clone())
        return orig(X, Y, lam)

    monkeypatch.setattr(ridge_mod, "ridge_solve", spy)
    calibrate(router, pairs, lam=1e-3, out_dir=str(tmp_path))

    _, Yp, _ = pairs[0]
    expected_pos = Yp - Yp.mean(dim=-1, keepdim=True)
    sel = torch.zeros_like(Yp, dtype=torch.bool)
    sel.scatter_(-1, Yp.topk(tiny_cfg.top_k, dim=-1).indices, True)
    expected_neg = expected_pos.masked_fill(sel, 0.0)
    assert len(captured) == 2 * tiny_cfg.num_hidden_layers
    for i in range(0, len(captured), 2):
        assert torch.allclose(captured[i], expected_pos, atol=1e-5)
        assert torch.allclose(captured[i + 1], expected_neg, atol=1e-5)


def test_calibrate_writes_tunings_json(tiny_cfg, tmp_path):
    router = LuhmannRouter(tiny_cfg); router.eval()
    pairs = _prob_pairs(tiny_cfg, n=64)
    report = calibrate(router, pairs, lam=1e-3, out_dir=str(tmp_path))
    tun = json.loads((tmp_path / "calibration_tunings.json").read_text())
    assert tun["tau_percentile"] == 15
    assert tun["tau_silence"] > 0.0 and tun["vote_temperature"] > 0.0
    assert 0.0 < tun["stock_topk_entropy"] < 1.0
    assert report["tunings"]["tau_silence"] == pytest.approx(tun["tau_silence"])

    # tau_silence is the 15th percentile of per-token max(d_norm): roughly 15%
    # of calibration tokens must fall below it, per the fitted clarity.
    X = pairs[0][0]
    fracs = []
    with torch.no_grad():
        for L in range(tiny_cfg.num_hidden_layers):
            mx = _standardize_d(router.packs[L].clarity(X.unsqueeze(0)))[0].amax(-1)
            fracs.append(float((mx < tun["tau_silence"]).float().mean()))
    assert 0.05 < sum(fracs) / len(fracs) < 0.35


def test_vote_temperature_matches_stock_topk_sharpness(tiny_cfg, tmp_path):
    router = LuhmannRouter(tiny_cfg); router.eval()
    pairs = _prob_pairs(tiny_cfg, n=64)
    calibrate(router, pairs, lam=1e-3, out_dir=str(tmp_path))
    tun = json.loads((tmp_path / "calibration_tunings.json").read_text())
    tiny_cfg.vote_temperature = tun["vote_temperature"]

    X = pairs[0][0]
    K = min(tiny_cfg.local_candidates, tiny_cfg.num_experts)
    ents = []
    with torch.no_grad():
        for L in range(tiny_cfg.num_hidden_layers):
            pack = router.packs[L]
            s = pack.stage_a_scores(_standardize_d(pack.clarity(X.unsqueeze(0))))
            cand = s.topk(K, dim=-1).indices
            res = pack.elect(s.gather(-1, cand), cand, lam_r=0.0, target_mass=1.0)
            ents.append(float(res.entropy.mean()))
    assert abs(sum(ents) / len(ents) - tun["stock_topk_entropy"]) < 0.2


def test_calibrate_cli_solve_only_refits_cached_pairs(tmp_path):
    import calibrate as calibrate_cli

    pairs_dir = tmp_path / "pairs"; pairs_dir.mkdir()
    torch.manual_seed(6)
    H, E, N = 16, 8, 24
    X = torch.randn(N, H)
    Yp = torch.softmax(torch.randn(N, E), dim=-1)
    for L in range(2):
        save_file({"X": X, "Y_pos": Yp, "Y_neg": 1.0 - Yp},
                  pairs_dir / f"layer_{L}.safetensors")
    out = tmp_path / "out"
    rc = calibrate_cli.main(["--solve-only", "--pairs-dir", str(pairs_dir),
                             "--out-dir", str(out)])
    assert rc == 0
    assert (out / "observers.safetensors").exists()
    tun = json.loads((out / "calibration_tunings.json").read_text())
    assert tun["tau_silence"] > 0.0 and tun["vote_temperature"] > 0.0
    sd = load_file(out / "observers.safetensors")
    assert "L1.a_pos" in sd and sd["L0.a_pos"].shape == (E, H)
    report = json.loads((out / "calibration_report.json").read_text())
    assert report["total_tokens"] == 2 * N and "tunings" in report


def test_calibrate_cli_solve_only_refuses_incomplete_pairs(tmp_path, capsys):
    import calibrate as calibrate_cli

    pairs_dir = tmp_path / "pairs"; pairs_dir.mkdir()
    save_file({"X": torch.randn(8, 8), "Y_pos": torch.softmax(torch.randn(8, 4), -1),
               "Y_neg": torch.rand(8, 4)}, pairs_dir / "layer_0.safetensors")
    save_file({"X": torch.randn(8, 8), "Y_pos": torch.softmax(torch.randn(8, 4), -1),
               "Y_neg": torch.rand(8, 4)}, pairs_dir / "layer_2.safetensors")
    rc = calibrate_cli.main(["--solve-only", "--pairs-dir", str(pairs_dir),
                             "--out-dir", str(tmp_path / "out")])
    assert rc == 2
    assert "Traceback" not in capsys.readouterr().err
