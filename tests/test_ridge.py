import json, math, os, subprocess, sys, torch, pytest
from pathlib import Path
from types import SimpleNamespace
from ferd_35b_a3b.config import FerdConfig
from ferd_35b_a3b.luhmann import LuhmannRouter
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


def test_calibrate_refinement_breaks_when_senate_declines(tmp_path, tiny_cfg):
    """Single-band (4-layer) config: reps exist but the cross-band mask is empty,
    so the pass is a reported no-op rather than an error or a NaN."""
    torch.manual_seed(0)
    router = LuhmannRouter(tiny_cfg); router.eval()
    pairs = {L: (torch.randn(24, tiny_cfg.hidden_size),
                 torch.rand(24, tiny_cfg.num_experts),
                 torch.rand(24, tiny_cfg.num_experts))
             for L in range(tiny_cfg.num_hidden_layers)}
    report = calibrate(router, pairs, lam=1.0, out_dir=str(tmp_path),
                       senate_refine_steps=2)
    assert report["senate_refine"]["steps_requested"] == 2
    assert report["senate_refine"]["steps_run"] == 0
    assert report["senate_refine"]["loss_start"] is None
    assert torch.isfinite(router.packs[0].a_pos).all()


def test_calibrate_clamps_refine_steps_instead_of_raising(tmp_path):
    cfg = _band_cfg()
    torch.manual_seed(0)
    router = LuhmannRouter(cfg); router.eval()
    report = calibrate(router, _shared_pairs(cfg), lam=1.0, out_dir=str(tmp_path),
                       senate_refine_steps=9)
    assert report["senate_refine"]["steps_requested"] == 9
    assert report["senate_refine"]["steps_run"] == 3      # clamped to the 0..3 window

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
    assert kw["torch_dtype"] is t.bfloat16
    assert kw["offload_folder"] == str(tmp_path / "off")
    assert set(kw["max_memory"]) == {"cuda", "cpu"}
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
