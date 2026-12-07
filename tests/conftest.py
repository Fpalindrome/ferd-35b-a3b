import os
import pathlib
import sys

import pytest

# The suite must never see a GPU. An empty ``CUDA_VISIBLE_DEVICES`` is *ignored*
# by the CUDA runtime on Windows (torch still reports the RTX 3090), so the
# suite pins the variable to ``-1`` — before any test module imports torch — and
# ``tests/test_e2e.py`` asserts that no CUDA is reachable in the test process.
# Also force offline HF Hub before any import reads ``HF_HUB_OFFLINE`` at
# module load time (monkeypatch.setenv inside a test is too late once
# huggingface_hub has cached its constants).
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

_root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root / "src"))
sys.path.insert(0, str(_root / "scripts"))

from ferd_35b_a3b.config import FerdConfig


@pytest.fixture
def tiny_cfg():
    return FerdConfig(num_hidden_layers=4, num_experts=16, hidden_size=32,
                      moe_intermediate_size=8, rank_identity=8, observer_dim=8,
                      local_candidates=8, top_k=4)
