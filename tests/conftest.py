import pathlib
import sys

import pytest

_root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root / "src"))
sys.path.insert(0, str(_root / "scripts"))

from ferd_35b_a3b.config import FerdConfig


@pytest.fixture
def tiny_cfg():
    return FerdConfig(num_hidden_layers=4, num_experts=16, hidden_size=32,
                      moe_intermediate_size=8, rank_identity=8, observer_dim=8,
                      local_candidates=8, top_k=4)
