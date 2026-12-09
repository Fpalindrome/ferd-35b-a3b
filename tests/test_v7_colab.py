"""CPU unit tests for V7 temperature calibration, pole-orthogonality guard,
coadapt metadata parity, leakage-free Chat+Prose+Code corpus builder, and
Colab A100/H100-80GB runner + notebook.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

import build_v7_corpus as b7
import run_v7_colab as r7
import train_coadapt as tc
from ferd_35b_a3b.config import FerdConfig
from ferd_35b_a3b.lora import (
    ExpertLoRA,
    SharedExpertLoRA,
    load_coadapt,
    pole_orthogonality_loss,
    save_coadapt,
)
from ferd_35b_a3b.luhmann import LuhmannRouter
from ferd_35b_a3b.ridge import calibrate


def _tiny_cfg(**overrides) -> FerdConfig:
    kw = dict(
        num_hidden_layers=2,
        hidden_size=16,
        num_experts=8,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        rank_identity=4,
        observer_dim=4,
        local_candidates=6,
        top_k=2,
        autopoietic_mode=True,
    )
    kw.update(overrides)
    return FerdConfig(**kw)


def test_calibrate_tunings_uses_heldout_val_slice(tmp_path: Path):
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    router = LuhmannRouter(cfg)
    N = 80
    pairs = {}
    for L in range(cfg.num_hidden_layers):
        X = torch.randn(N, cfg.hidden_size)
        W = torch.randn(cfg.hidden_size, cfg.num_experts)
        Yp = torch.softmax(X @ W, dim=-1)
        pairs[L] = (X, Yp, 1.0 - Yp)

    rep_val = calibrate(router, pairs, lam=1.0, out_dir=str(tmp_path / "val"), val_fraction=0.2)
    assert rep_val["tunings"]["calibrated_on_val"] is True
    # 20% of 80 tokens * 2 layers = 32 validation tokens
    assert rep_val["tunings"]["n_tokens"] == 32
    assert 0.02 <= rep_val["tunings"]["vote_temperature"] <= 64.0

    rep_full = calibrate(router, pairs, lam=1.0, out_dir=str(tmp_path / "full"), val_fraction=0.0)
    assert rep_full["tunings"]["calibrated_on_val"] is False
    assert rep_full["tunings"]["n_tokens"] == 160


def test_pole_orthogonality_loss_penalizes_rank1_collapse():
    cfg = _tiny_cfg()
    router = LuhmannRouter(cfg)

    # Orthogonal poles -> near-zero off-diagonal cosine^2
    with torch.no_grad():
        for pack in router.packs:
            q, _ = torch.linalg.qr(torch.randn(cfg.hidden_size, cfg.num_experts))
            pack.a_pos.copy_(q.T)
    loss_ortho = pole_orthogonality_loss(router)
    assert float(loss_ortho.detach()) < 1e-5

    # Rank-1 collapsed poles -> off-diagonal cosine^2 == 1.0 + live gradient
    with torch.no_grad():
        v = torch.randn(1, cfg.hidden_size)
        for pack in router.packs:
            pack.a_pos.copy_(v.expand(cfg.num_experts, -1) + 1e-3 * torch.randn_like(pack.a_pos))
    loss_collapsed = pole_orthogonality_loss(router)
    assert float(loss_collapsed.detach()) > 0.95
    loss_collapsed.backward()
    assert router.packs[0].a_pos.grad is not None
    assert float(router.packs[0].a_pos.grad.norm()) > 0.0


def test_save_coadapt_persists_extra_meta_for_eval_parity(tmp_path: Path):
    cfg = _tiny_cfg()
    router = LuhmannRouter(cfg)
    lora = ExpertLoRA(cfg, rank=2, alpha=4.0)
    slora = SharedExpertLoRA(cfg, rank=2, alpha=4.0)
    ckpt = tmp_path / "v7_step10.safetensors"

    save_coadapt(
        ckpt,
        lora,
        router,
        step=10,
        shared_lora=slora,
        extra_meta={
            "vote_temperature": "2.000000",
            "blind_spot_halt_tol": "0.940000",
            "min_active_experts": "4",
        },
    )
    with safe_open(str(ckpt), framework="pt") as sf:
        meta = sf.metadata() or {}
    assert float(meta["vote_temperature"]) == pytest.approx(2.0)
    assert float(meta["blind_spot_halt_tol"]) == pytest.approx(0.94)
    assert int(meta["min_active_experts"]) == 4

    router2 = LuhmannRouter(cfg)
    lora2 = ExpertLoRA(cfg, rank=2, alpha=4.0)
    slora2 = SharedExpertLoRA(cfg, rank=2, alpha=4.0)
    step = load_coadapt(ckpt, lora2, router2, layers=[], attach=False, shared_lora=slora2)
    assert step == 10


def test_train_coadapt_v7_cli_flags():
    args = tc.parse_args(
        [
            "--corpus-file", "dummy.txt",
            "--vote-temperature", "2.0",
            "--blind-spot-halt-tol", "0.92",
            "--min-active-experts", "4",
            "--pole-ortho-beta", "0.05",
            "--no-empty-cache-between-micros",
        ]
    )
    assert args.vote_temperature == pytest.approx(2.0)
    assert args.blind_spot_halt_tol == pytest.approx(0.92)
    assert args.min_active_experts == 4
    assert args.pole_ortho_beta == pytest.approx(0.05)
    assert args.empty_cache_between_micros is False


def test_v7_corpus_chat_format_and_leakage_guard(tmp_path: Path):
    holdout = tmp_path / "holdout.txt"
    secret = "This exact held-out evaluation paragraph must never appear in the V7 training corpus at all."
    holdout.write_text(secret + "\n" + ("filler sentence " * 20), encoding="utf-8")

    chat_ok = b7.format_chat_dialogue(
        [
            {"role": "user", "content": "What is 2 + 2?"},
            {"role": "assistant", "content": "2 + 2 equals 4. " + ("detail " * 15)},
        ]
    )
    assert "<|im_start|>system\nReasoning effort is set to off.<|im_end|>" in chat_ok
    assert "<|im_start|>assistant\n<think></think>2 + 2 equals 4." in chat_ok

    prose_clean = "Clean encyclopedic training paragraph about astronomy and planetary orbits. " * 4
    prose_leaky = "Prefix text before leak. " + secret + " Suffix text after leak."
    code_clean = "def add(a: int, b: int) -> int:\n    '''Add two integers cleanly.'''\n    return a + b\n" * 3

    text, stats = b7.mix_segments(
        [chat_ok] * 5,
        [prose_leaky, prose_clean] * 3,
        [code_clean] * 5,
        target_chars=4000,
        holdout_paths=[holdout],
        seed=7,
    )
    assert stats["dropped_for_leakage"] >= 1
    assert b7.verify_no_leakage(text, [holdout]) == 0
    assert secret not in text


def test_colab_gpu_profile_and_notebook_json():
    p80 = r7.detect_gpu_profile(80.0)
    assert p80["tier"] == "80gb_full_vram"
    assert p80["lora_rank"] == 16
    assert p80["shared_lora_rank"] == 8
    assert p80["empty_cache_between_micros"] is False

    p40 = r7.detect_gpu_profile(40.0)
    assert p40["tier"] == "40gb_hybrid"
    assert p40["lora_rank"] == 8

    p24 = r7.detect_gpu_profile(24.0)
    assert p24["tier"] == "24gb_consumer"
    assert p24["gpu_budget"] == 7

    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "colab_v7_train.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 5
    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "run_v7_colab.py" in joined
    assert "Fpalindrome/ferd-35b-a3b" in joined
