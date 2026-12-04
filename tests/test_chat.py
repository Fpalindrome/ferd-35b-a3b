import subprocess, sys, pathlib
import chat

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
