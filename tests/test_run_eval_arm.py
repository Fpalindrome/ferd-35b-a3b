import json, os, sys, pytest
import run_eval_arm as ev

def test_arms_registry_exact():
    assert set(ev.ARMS) == {"stock_top8", "luhmann_v4_committee40", "luhmann_v4_silent_gate",
                            "luhmann_first_order", "random8"}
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
