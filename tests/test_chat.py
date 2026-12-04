import pathlib
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

import chat
from ferd_35b_a3b.config import FerdConfig
from ferd_35b_a3b.luhmann import LuhmannRouter

SCRIPT = str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "chat.py")

def test_argparser_flags():
    ap = chat.build_argparser()
    a = ap.parse_args(["--stock", "--no-thinking", "--resonance-threshold", "0.05",
                       "--vram-budget", "auto"])
    assert a.stock and a.no_thinking
    assert a.resonance_threshold == 0.05 and a.vram_budget == "auto"

def test_streaming_stats_rate():
    s = chat.StreamingStats(); s.start()
    assert s.tok_s() == 0.0
    for _ in range(5): s.tick()
    assert s.n_tokens == 5 and s.tok_s() > 0.0

def test_format_status_line():
    line = chat.format_status({"tok_s": 12.5}, {"silence_skip_rate": 0.25}, {"hit_rate": 0.8})
    assert "tok/s=12.5" in line and "silence_skip_rate=0.25" in line and "vram_cache_hit_rate=0.80" in line

def test_dry_run_stream_subprocess():
    r = subprocess.run([sys.executable, SCRIPT, "--dry-run", "--no-thinking",
                        "--prompt", "hello"], capture_output=True, text=True,
                       env={"CUDA_VISIBLE_DEVICES": "", "PATH": ""})
    assert r.returncode == 0
    assert "silence_skip_rate=" in r.stdout and "tok/s=" in r.stdout


# --- rc 2 on load/setup failures, calibrated observers, hook cleanup

def _tiny_chat_cfg():
    return FerdConfig(num_hidden_layers=2, num_experts=4, hidden_size=8,
                      moe_intermediate_size=4, rank_identity=4, observer_dim=4,
                      local_candidates=4, top_k=2,
                      ngram_vocab_size_base=64, ple_embed_dim=8)


def _stub_real_path(monkeypatch):
    """Open the real-path gates without touching CUDA or the hub, and keep the
    host structures cheap: these tests assert on CLI exit codes and messages."""
    class _Cfg:
        @staticmethod
        def from_pretrained(model_id):
            return _tiny_chat_cfg()

    monkeypatch.setattr(chat, "FerdConfig", _Cfg)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(chat, "_make_bank",
                        lambda cfg, budget: SimpleNamespace(pin_budget_bytes=1 << 20))
    monkeypatch.setattr(chat, "_build_ple",
                        lambda cfg, pin: (SimpleNamespace(), "paged"))


def test_model_load_failure_exits_2_without_traceback(monkeypatch, capsys):
    import transformers

    _stub_real_path(monkeypatch)

    def _boom(cls, *args, **kwargs):
        raise OSError("hub connection refused")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(_boom))
    rc = chat.main(["--model", "nowhere/nope", "--prompt", "hi"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "could not load nowhere/nope" in err and "Traceback" not in err


def test_decoder_layer_count_mismatch_exits_2(monkeypatch, capsys):
    import transformers

    _stub_real_path(monkeypatch)

    class _FakeModel:
        def __init__(self):
            self.model = SimpleNamespace(layers=[SimpleNamespace(mlp=None)] * 3)

        def to(self, _device):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        classmethod(lambda cls, *a, **k: SimpleNamespace()))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        classmethod(lambda cls, *a, **k: _FakeModel()))
    rc = chat.main(["--prompt", "hi"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "expected 2 decoder layers" in err and "Traceback" not in err


def test_missing_mlp_gate_exits_2(monkeypatch, capsys):
    import transformers

    _stub_real_path(monkeypatch)

    class _FakeModel:
        def __init__(self):
            self.model = SimpleNamespace(layers=[SimpleNamespace(mlp=None)] * 2)

        def to(self, _device):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        classmethod(lambda cls, *a, **k: SimpleNamespace()))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        classmethod(lambda cls, *a, **k: _FakeModel()))
    rc = chat.main(["--prompt", "hi"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "no .mlp.gate" in err and "Traceback" not in err


def test_cli_exits_2_and_cleans_up_when_a_hook_faults(monkeypatch, capsys):
    class _Boom:
        def __init__(self):
            self.closed = 0

        def reply(self, text):
            raise chat.ChatSetupError("layer 7 expert weights are unreadable")

        def close(self):
            self.closed += 1

    session = _Boom()
    monkeypatch.setattr(chat, "_build_real", lambda args: session)
    rc = chat.main(["--prompt", "hi"])
    err = capsys.readouterr().err
    assert rc == 2 and session.closed == 1
    assert "layer 7 expert weights" in err and "Traceback" not in err


def test_cli_removes_hooks_on_the_clean_path(monkeypatch):
    class _Ok:
        def __init__(self):
            self.closed = 0
            self.router = None
            self.stats = chat.StreamingStats()
            self.bank = SimpleNamespace(stats=lambda: {"cache": {}})

        def reply(self, text):
            print("answer")

        def close(self):
            self.closed += 1

    session = _Ok()
    monkeypatch.setattr(chat, "_build_real", lambda args: session)
    assert chat.main(["--prompt", "hi"]) == 0
    assert session.closed == 1


def test_anchor_fault_is_a_setup_error(tiny_cfg):
    session = chat.RealChatSession.__new__(chat.RealChatSession)
    session.cfg = tiny_cfg
    session.layers = [SimpleNamespace(mlp=SimpleNamespace(experts=[SimpleNamespace()]))]
    session.bank = SimpleNamespace(anchor=lambda *args: None)
    with pytest.raises(chat.ChatSetupError, match="cannot read expert weights"):
        session._anchor(0, 3)


def test_generate_fault_surfaces_from_the_worker_thread():
    session = chat.RealChatSession.__new__(chat.RealChatSession)
    session._gen_error = None

    def _boom(**kwargs):
        raise RuntimeError("expert weights unreadable")

    session.model = SimpleNamespace(generate=_boom)
    session._generate()
    assert isinstance(session._gen_error, RuntimeError)


def test_observers_default_lookup_only_when_checkpoints_exists(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = chat.build_argparser().parse_args([])
    assert chat._resolve_observers(args) is None
    (tmp_path / "checkpoints").mkdir()
    assert chat._resolve_observers(args) == pathlib.Path("checkpoints") / "observers.safetensors"


def test_apply_observers_restores_packs_and_notes(tmp_path, tiny_cfg):
    from ferd_35b_a3b.ridge import save_observers

    torch.manual_seed(3)
    src = LuhmannRouter(tiny_cfg); src.eval()
    for pack in src.packs:
        pack.a_pos.data = pack.a_pos.data + 0.05
    save_observers(src, str(tmp_path))

    torch.manual_seed(9)
    dst = LuhmannRouter(tiny_cfg); dst.eval()
    args = chat.build_argparser().parse_args(
        ["--observers", str(tmp_path / "observers.safetensors")])
    note = chat._apply_observers(dst, args)
    assert note.startswith("calibrated") and "observers.safetensors" in note

    x = torch.randn(1, 3, tiny_cfg.hidden_size)
    assert all(torch.equal(dst.packs[L].clarity(x), src.packs[L].clarity(x))
               for L in range(tiny_cfg.num_hidden_layers))


def test_apply_observers_accepts_the_calibration_output_dir(tmp_path, tiny_cfg):
    from ferd_35b_a3b.ridge import save_observers

    src = LuhmannRouter(tiny_cfg)
    save_observers(src, str(tmp_path))
    dst = LuhmannRouter(tiny_cfg)
    note = chat._apply_observers(dst, chat.build_argparser().parse_args(
        ["--observers", str(tmp_path)]))
    assert note.startswith("calibrated")

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(chat.ChatSetupError, match="cannot load observers"):
        chat._apply_observers(dst, chat.build_argparser().parse_args(
            ["--observers", str(empty)]))


def test_apply_observers_uncalibrated_note_and_missing_path(tiny_cfg, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    router = LuhmannRouter(tiny_cfg); router.eval()
    note = chat._apply_observers(router, chat.build_argparser().parse_args([]))
    assert "uncalibrated" in note

    bad = chat.build_argparser().parse_args(["--observers", str(tmp_path / "gone.safetensors")])
    with pytest.raises(chat.ChatSetupError, match="not found"):
        chat._apply_observers(router, bad)


def test_missing_observers_file_exits_2_before_any_model_load(monkeypatch, capsys, tmp_path):
    _stub_real_path(monkeypatch)
    rc = chat.main(["--observers", str(tmp_path / "gone.safetensors"), "--prompt", "hi"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "not found" in err and "Traceback" not in err


def test_status_payload_carries_calibration_note():
    payload = chat.status_payload({"tok_s": 2.0, "n_tokens": 4}, {}, {"cache": {}}, "paged",
                                  "uncalibrated (no observers file)")
    assert payload["calibration"].startswith("uncalibrated")
