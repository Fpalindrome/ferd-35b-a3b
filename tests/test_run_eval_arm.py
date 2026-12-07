import json, os, sys, pytest
import run_eval_arm as ev

def test_arms_registry_exact():
    assert set(ev.ARMS) == {
        "stock_top8",
        "luhmann_v4_committee40",
        "luhmann_v4_silent_gate",
        "luhmann_first_order",
        "random8",
        "luhmann_v5_first_order",
        "luhmann_v5_blindspot",
        "luhmann_v5_autopoietic",
    }
    assert ev.ARMS["stock_top8"] == {"stock_router": True}

def test_check_verdict_gates():
    good = dict(ppl=100.0, stock_ppl=95.0, h_mean=0.9, stance_cos=0.2, peak_mib=20000)
    assert ev.check_verdict(good) == []
    bad = dict(good, ppl=104.0, h_mean=0.5, stance_cos=0.9, peak_mib=99999)
    assert len(ev.check_verdict(bad)) == 4
    assert any("h_mean" in m for m in ev.check_verdict({"ppl": 1.0}))   # fails closed

def test_write_atomic(tmp_path):
    p = tmp_path / "r.json"
    ev.write_atomic(str(p), {"a": 1})
    assert json.loads(p.read_text()) == {"a": 1}
    assert not (tmp_path / "r.json.tmp").exists()
    ev.write_atomic(str(p), {"a": 2})
    assert json.loads(p.read_text()) == {"a": 2}

def test_parse_nvidia_smi():
    assert ev.parse_nvidia_smi_used_mib("300\n512\n") == [300, 512]

def test_dry_run_arm_writes_and_verdicts(tmp_path):
    rc = ev.main(["--arm", "luhmann_v4_committee40", "--dry-run-tiny", "16",
                  "--out-dir", str(tmp_path), "--verdict"])
    assert rc == 0
    out = json.loads((tmp_path / "luhmann_v4_committee40.json").read_text())
    assert out["arm"] == "luhmann_v4_committee40" and out["peak_mib"] <= 20480

def test_run_bench_injected_and_guards():
    seen = []
    def stub(bench, ctx_len=None):
        seen.append((bench, ctx_len))
        return {"score": 0.8}
    assert ev.run_bench("gsm8k", stub) == {"score": 0.8}
    assert ev.run_bench("mrcr", stub, ctx_len=32768) == {"score": 0.8}
    assert seen == [("gsm8k", None), ("mrcr", 32768)]
    with pytest.raises(ValueError):
        ev.run_bench("mrcr", stub)                 # needs ctx_len
    with pytest.raises(ValueError):
        ev.run_bench("nope", stub)                 # not on the ladder

def test_real_path_refuses_without_cuda(tmp_path, capsys, monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    rc = ev.main(["--arm", "random8", "--out-dir", str(tmp_path)])
    assert rc == 2
    assert "GPU busy or absent" in capsys.readouterr().err
    assert not list(tmp_path.glob("*.json"))        # nothing written

def test_verdict_per_bench_ratio_fails():
    # Reviewer scenario: an aggregate max-ppl/first-stock_ppl gate would pass
    # this pair; bench B's own 25/20 = 1.25 ratio must fail the 1.08 gate.
    a = dict(ppl=100.0, stock_ppl=100.0, h_mean=0.9, stance_cos=0.2, peak_mib=20000)
    b = dict(ppl=25.0, stock_ppl=20.0, h_mean=0.9, stance_cos=0.2, peak_mib=20000)
    fails = ev.check_bench_verdict({"mmlu_redux": a, "gsm8k": b})
    assert any("gsm8k" in m and "ppl" in m for m in fails)
    assert not any("mmlu_redux" in m for m in fails)

def test_verdict_per_bench_missing_key_fails_closed():
    a = dict(ppl=100.0, stock_ppl=100.0, h_mean=0.9, stance_cos=0.2, peak_mib=20000)
    incomplete = {k: v for k, v in a.items() if k != "h_mean"}
    fails = ev.check_bench_verdict({"mmlu_redux": a, "gsm8k": incomplete})
    assert any("gsm8k" in m and "h_mean missing" in m for m in fails)

def test_check_verdict_rejects_nonpositive_stock_ppl():
    m = dict(ppl=0.0, stock_ppl=0.0, h_mean=0.9, stance_cos=0.2, peak_mib=1)
    assert any("stock_ppl" in f for f in ev.check_verdict(m))

def test_smoke_irritation_masks_skipped(tmp_path, monkeypatch):
    import torch
    from ferd_35b_a3b.luhmann import LayerRoute
    seen = []
    class SilentRouter:
        def __init__(self, cfg):
            self.packs = [None] * cfg.num_hidden_layers
        def eval(self):
            return self
        def forward_layer(self, layer, x, *, stock_probs=None, irritation_in=None):
            seen.append(irritation_in)
            t = x.shape[1]
            return LayerRoute(
                torch.zeros(1, t, 0, dtype=torch.long),
                torch.zeros(1, t, 0),
                torch.ones(1, t, dtype=torch.bool),
                torch.full((1, t), 0.9),   # pre-zeroing entropy of silent rows
            )
    monkeypatch.setattr(ev, "LuhmannRouter", SilentRouter)
    rc = ev.main(["--arm", "luhmann_v4_committee40", "--dry-run-tiny", "4",
                  "--out-dir", str(tmp_path)])
    assert rc == 0
    assert seen[0] is None
    assert all(v is None for v in seen[1:])  # all-silent layer leaks no irritation

def test_command_template_runner():
    ok = "import json; print(json.dumps({'score': 0.8}))"
    exe = sys.executable.replace(os.sep, "/")
    r = ev.run_bench("gsm8k", f'"{exe}" -c "{ok}"')       # shlex-split template
    assert r == {"score": 0.8}
    with pytest.raises(RuntimeError):
        ev.run_bench("gsm8k", f'"{exe}" -c "import sys; sys.exit(3)"')
    with pytest.raises(ValueError):                        # no literal "None"
        ev.run_bench("gsm8k", f'"{exe}" -c "{ok}" {{ctx_len}}')

def test_ppl_bench_on_ladder_carries_arm_env():
    probe = ("import os, json; print(json.dumps("
             "{'arm': os.environ.get('FERD_ARM')}))")
    exe = sys.executable.replace(os.sep, "/")
    r = ev.run_bench("ppl", f'"{exe}" -c "{probe}"', arm="random8")
    assert r == {"arm": "random8"}                      # subprocess sees the arm
    r2 = ev.run_bench("ppl", f'"{exe}" -c "{probe}"')
    assert r2 == {"arm": None}                          # default: unset
