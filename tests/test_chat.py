import pathlib
import subprocess
import sys
import threading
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


def _bare_stream_session():
    """A session wired just enough for ``reply()``: stub tokenizer, no model."""
    session = chat.RealChatSession.__new__(chat.RealChatSession)
    session.conv = []
    session.args = chat.build_argparser().parse_args([])
    session.stats = chat.StreamingStats()
    session._irr = {}
    session._gen_error = None
    prompt = SimpleNamespace(to=lambda _device: torch.zeros(1, 2, dtype=torch.long))
    session.tokenizer = SimpleNamespace(
        apply_chat_template=lambda *args, **kwargs: prompt)
    return session


def _stub_real_path(monkeypatch, tmp_path):
    """Open the real-path gates without touching CUDA or the hub, and keep the
    host structures cheap: these tests assert on CLI exit codes and messages.
    The cwd moves into ``tmp_path`` so no test can pick up a repo-local
    ``checkpoints/`` observer file."""
    class _Cfg:
        @staticmethod
        def from_pretrained(model_id):
            return _tiny_chat_cfg()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(chat, "FerdConfig", _Cfg)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(chat, "_make_bank",
                        lambda cfg, budget: SimpleNamespace(pin_budget_bytes=1 << 20))
    # _build_ple is deliberately NOT stubbed: with no --ple-host-table it builds
    # nothing, which is exactly the default these tests must keep.


def test_model_load_failure_exits_2_without_traceback(monkeypatch, capsys, tmp_path):
    import transformers

    _stub_real_path(monkeypatch, tmp_path)

    def _boom(cls, *args, **kwargs):
        raise OSError("hub connection refused")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(_boom))
    rc = chat.main(["--model", "nowhere/nope", "--prompt", "hi"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "could not load nowhere/nope" in err and "Traceback" not in err


def test_decoder_layer_count_mismatch_exits_2(monkeypatch, capsys, tmp_path):
    import transformers

    _stub_real_path(monkeypatch, tmp_path)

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


def test_missing_mlp_gate_exits_2(monkeypatch, capsys, tmp_path):
    import transformers

    _stub_real_path(monkeypatch, tmp_path)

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
    ended = []

    def _boom(**kwargs):
        raise RuntimeError("expert weights unreadable")

    session.model = SimpleNamespace(generate=_boom)
    streamer = SimpleNamespace(end=lambda: ended.append(True))
    session._generate(streamer=streamer)
    assert isinstance(session._gen_error, RuntimeError)
    assert ended == [True]                       # the consumer must be released


def test_generation_fault_ends_the_stream_and_raises():
    """reply() must return, not block: transformers calls ``streamer.end()``
    only when ``generate()`` returns, so a fault in the worker thread has to
    close the queue itself or the consumer waits in ``text_queue.get()``."""
    session = _bare_stream_session()

    def _boom(**kwargs):
        raise chat.ChatSetupError("layer 3 exposes no .mlp.gate")

    session.model = SimpleNamespace(generate=_boom)
    faults = []

    def _run():
        try:
            session.reply("hi")
        except BaseException as err:            # asserted below
            faults.append(err)

    consumer = threading.Thread(target=_run, daemon=True)
    consumer.start()
    consumer.join(timeout=5)
    assert not consumer.is_alive(), "reply() never returned: the stream stayed open"
    assert isinstance(faults[0], chat.ChatSetupError)
    assert session.conv == [{"role": "user", "content": "hi"}]   # fault: no half-turn kept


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
    _stub_real_path(monkeypatch, tmp_path)
    rc = chat.main(["--observers", str(tmp_path / "gone.safetensors"), "--prompt", "hi"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "not found" in err and "Traceback" not in err


def test_status_payload_carries_calibration_note():
    payload = chat.status_payload({"tok_s": 2.0, "n_tokens": 4}, {}, {"cache": {}}, "paged",
                                  "uncalibrated (no observers file)")
    assert payload["calibration"].startswith("uncalibrated")


# --- PLE host offload: explicit opt-in, budget-guarded, actually wired

def test_build_ple_off_by_default_and_guarded_when_opted_in():
    cfg = _tiny_chat_cfg()                     # 64 rows x 8 dim bf16 = 1024 B
    table, mode = chat._build_ple(cfg, 1 << 20, None)
    assert table is None and mode == "off"     # no allocation without the flag

    table, mode = chat._build_ple(cfg, 1 << 20, "auto")
    assert (table.rows, table.dim) == (cfg.ngram_vocab_size_base, cfg.ple_embed_dim)
    assert mode in ("pinned", "paged")         # paged: no CUDA in the test process

    with pytest.raises(ValueError, match="host-pin budget exceeded"):
        chat._build_ple(cfg, 512, "auto")      # guard fires before any allocation


def test_ple_opt_in_refuses_over_budget_before_allocating(monkeypatch, capsys, tmp_path):
    """The stock n-gram table is 10,000,000 x 2048 bf16 = 40.96 GB: the guard must
    refuse it (rc 2, PLE-specific) instead of committing 41 GB of host RAM."""
    class _StockPleCfg:
        @staticmethod
        def from_pretrained(model_id):
            cfg = _tiny_chat_cfg()
            cfg.ngram_vocab_size_base = 10_000_000
            cfg.ple_embed_dim = 2048
            return cfg

    _stub_real_path(monkeypatch, tmp_path)      # bank stub pins budget at 1 MiB
    monkeypatch.setattr(chat, "FerdConfig", _StockPleCfg)
    rc = chat.main(["--ple-host-table", "auto", "--prompt", "hi"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "PLE host table refused" in err and "could not load" not in err
    assert "Traceback" not in err


class _PleModule(torch.nn.Module):
    """Embedding-shaped module carrying non-zero rows, as a checkpoint does."""

    def __init__(self, rows: int, dim: int):
        super().__init__()
        self.register_buffer(
            "weight",
            torch.arange(rows * dim, dtype=torch.float32).reshape(rows, dim) + 1.0)

    def forward(self, ids):
        return self.weight[ids]


class _PleNet(torch.nn.Module):
    def __init__(self, rows: int, dim: int):
        super().__init__()
        self.ple = _PleModule(rows, dim)
        self.gate = torch.nn.Linear(3, 3)


def test_ple_file_rows_override_the_checkpoint_rows():
    """``--ple-host-table PATH`` exists to substitute a table: the file's rows win,
    but wiring still requires a module of that shape in the model."""
    from ferd_35b_a3b.ple_offload import PleHostTable

    rows, dim = 12, 4
    table = PleHostTable(rows, dim, torch.float32, pin_memory=False, budget_gb=1.0)
    table.embeddings.copy_(-torch.arange(rows * dim, dtype=torch.float32).reshape(rows, dim))
    net = _PleNet(rows, dim)
    checkpoint_rows = net.ple.weight.detach().clone()

    assert chat._wire_ple_host_table(net, table, seed=False) == 1
    ids = torch.tensor([[0, 5, 11]])
    out = net.ple(ids)
    assert torch.equal(out, table.embeddings[ids])           # served from host DRAM
    assert not torch.equal(out, checkpoint_rows[ids])        # checkpoint rows not read


def test_auto_seed_refuses_ambiguous_matching_modules():
    """Two distinct learned tables of the same shape cannot both be seeded into
    one host table; serving the first module's rows for the second is the same
    wrong-rows corruption an unseeded auto table was."""
    from ferd_35b_a3b.ple_offload import PleHostTable

    class TwoPleNet(torch.nn.Module):
        def __init__(self, rows: int, dim: int):
            super().__init__()
            self.ple_a = _PleModule(rows, dim)
            self.ple_b = _PleModule(rows, dim)
            self.ple_b.weight = self.ple_b.weight + 100.0

    rows, dim = 12, 4
    table = PleHostTable(rows, dim, torch.float32, pin_memory=False, budget_gb=1.0)
    net = TwoPleNet(rows, dim)
    with pytest.raises(chat.ChatSetupError, match="several"):
        chat._wire_ple_host_table(net, table, seed=True)
    # the PATH mode is unambiguous by construction: one file, both modules share it
    assert chat._wire_ple_host_table(net, table, seed=False) == 2


def test_auto_ple_table_is_seeded_from_the_checkpoint_weights():
    """``--ple-host-table auto`` moves the model's own rows into host DRAM. A
    zero-filled table wired over a learned embedding is semantic corruption that
    still reports a working tier, so the matched module's weights seed the table
    before the forward is replaced."""
    from ferd_35b_a3b.ple_offload import PleHostTable

    rows, dim = 12, 4
    table = PleHostTable(rows, dim, torch.float32, pin_memory=False, budget_gb=1.0)
    net = _PleNet(rows, dim)
    checkpoint_rows = net.ple.weight.detach().clone()
    assert torch.count_nonzero(table.embeddings) == 0        # freshly allocated, empty

    assert chat._wire_ple_host_table(net, table, seed=True) == 1
    ids = torch.tensor([[0, 5, 11]])
    out = net.ple(ids)
    assert torch.equal(out, checkpoint_rows[ids])            # learned rows, not zeros
    assert torch.equal(table.embeddings, checkpoint_rows)


def test_unusable_ple_file_exits_2_without_traceback(monkeypatch, capsys, tmp_path):
    """A named --ple-host-table path that cannot be used is a refusal (rc 2, one
    line on stderr), not a ChatSetupError escaping through main as a traceback."""
    _stub_real_path(monkeypatch, tmp_path)
    rc = chat.main(["--ple-host-table", str(tmp_path / "absent.safetensors"),
                    "--prompt", "hi"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "PLE table" in err and "absent.safetensors" in err and "Traceback" not in err


def test_wire_ple_host_table_refuses_a_model_without_one():
    from ferd_35b_a3b.ple_offload import PleHostTable

    table = PleHostTable(12, 4, torch.float32, pin_memory=False, budget_gb=1.0)
    with pytest.raises(chat.ChatSetupError, match="no PLE embedding"):
        chat._wire_ple_host_table(_PleNet(6, 3), table, seed=True)


def test_status_reports_ple_off_by_default():
    payload = chat.status_payload({"tok_s": 1.0}, {}, {"cache": {}}, "off", "uncalibrated")
    assert payload["ple_mode"] == "off"


def test_auto_ple_offload_moves_the_loaded_model_rows(monkeypatch, tmp_path):
    """The real call site: ``--ple-host-table auto`` must offload the rows the
    checkpoint loaded, not wire a zero table over them."""
    import transformers

    _stub_real_path(monkeypatch, tmp_path)
    cfg = _tiny_chat_cfg()
    rows, dim = cfg.ngram_vocab_size_base, cfg.ple_embed_dim

    class _FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ple = _PleModule(rows, dim)
            backbone = torch.nn.Module()
            backbone.layers = torch.nn.ModuleList([
                torch.nn.ModuleDict({"mlp": torch.nn.ModuleDict(
                    {"gate": torch.nn.Linear(2, 2)})})
                for _ in range(cfg.num_hidden_layers)])
            self.model = backbone

        def to(self, _device):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        classmethod(lambda cls, *a, **k: SimpleNamespace()))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        classmethod(lambda cls, *a, **k: _FakeModel()))
    session = chat._build_real(chat.build_argparser().parse_args(
        ["--ple-host-table", "auto", "--prompt", "hi"]))
    try:
        assert session is not None
        assert session.ple_mode == "paged"          # pinned refused without CUDA
        assert torch.count_nonzero(session.ple.embeddings) > 0   # not the zeros
        ids = torch.tensor([[0, 5, 11]])
        gathered = session.model.ple(ids)
        assert torch.equal(gathered, session.ple.embeddings[ids])
        session.model.ple.weight.fill_(0.0)         # the parameter is never read again
        assert torch.equal(session.model.ple(ids), gathered)
    finally:
        session.close()
