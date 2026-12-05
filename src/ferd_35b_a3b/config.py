"""Architecture + router constants for ``Qwen/Qwen4-35B-A3B``.

Single source of truth: every later module reads dimensions and hyperparameters
from a :class:`FerdConfig` instance, never from literals. Stdlib only, so tests
and CLIs can build a config without importing torch.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, fields
from typing import Any

DEFAULT_MODEL_ID = "Qwen/Qwen4-35B-A3B"

# HF ``text_config`` key -> FerdConfig field name, only where the names differ.
_HF_RENAMES = {
    "indexer_n_heads": "qsa_index_heads",
    "indexer_head_dim": "qsa_indexer_head_dim",
    "indexer_compress_ratio": "qsa_compress_ratio",
}


def _load_text_config(model_id: str) -> dict[str, Any]:
    """Return the HF ``text_config`` of ``model_id`` as a plain dict.

    ``transformers`` is imported lazily: it is an optional extra, and callers
    fall back to the locked defaults when it is missing or offline.
    """
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_id)
    text_config = getattr(config, "text_config", config)
    if isinstance(text_config, dict):
        return text_config
    return text_config.to_dict()


@dataclass
class FerdConfig:
    # Backbone — verbatim from the verified HF config.json.
    num_hidden_layers: int = 40
    hidden_size: int = 2048
    num_experts: int = 256
    num_experts_per_tok: int = 8
    top_k: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    vocab_size: int = 248320
    max_position_embeddings: int = 1_048_576
    full_attention_interval: int = 4
    qsa_index_heads: int = 4
    qsa_indexer_head_dim: int = 128
    qsa_compress_ratio: int = 4
    qsa_budget_blocks: int = 512
    ple_embed_dim: int = 2048
    ngram_vocab_size_base: int = 10_000_000
    ngram_size: int = 3
    dtype: str = "bfloat16"

    # V4 Luhmannian observation core.
    rank_identity: int = 2048
    observer_dim: int = 2048
    beta_neg: float = 0.5
    resonance_threshold: float = 0.0
    vote_temperature: float = 1.0
    local_candidates: int = 40
    alpha_f: float = 0.1
    gamma_tok: float = 0.99
    fatigue_chunk: int = 1024
    lambda_repulse: float = 0.35
    beta_irr: float = 0.5
    irritation_coupling: bool = True
    gamma_rel: float = 0.995
    eta_rel: float = 0.01
    lam_pop: float = 0.25
    ema_win_decay: float = 0.99
    eta_affinity: float = 0.15
    senate_margin: float = 0.2
    senate_loss_coef: float = 0.01

    # Memory hierarchy budgets, binary units: *_gb is GiB (2**30 bytes), *_mib is MiB (2**20).
    vram_reserve_mib: int = 1536
    host_pin_budget_gb: float = 16.0
    host_pin_hard_cap_gb: float = 24.0

    # Bit-exact stock-router baseline switch.
    stock_router: bool = False

    def set_stock_router(self, value: bool = True) -> None:
        self.stock_router = bool(value)

    def layer_kind(self, layer: int) -> str:
        """Attention type of ``layer``: 3 Gated DeltaNet then 1 Qwen Sparse Attention."""
        if (layer + 1) % self.full_attention_interval == 0:
            return "qsa"
        return "gdn"

    def depth_band(self, layer: int) -> str:
        """Senate specialisation band: 0-9 syntactic, 10-27 semantic, 28-39 reasoning."""
        if layer < 10:
            return "syntactic"
        if layer < 28:
            return "semantic"
        return "reasoning"

    @classmethod
    def from_dict(cls, text_config: dict[str, Any]) -> FerdConfig:
        """Map an HF ``text_config`` dict onto a config; unknown keys are ignored."""
        cfg = cls()
        known = {field.name for field in fields(cls)}
        for key, value in text_config.items():
            name = _HF_RENAMES.get(key, key)
            if name in known and value is not None:
                setattr(cfg, name, value)
        ratio = text_config.get("indexer_compress_ratio")
        budget = text_config.get("indexer_budget")
        if budget is not None and ratio:
            cfg.qsa_budget_blocks = int(budget) // int(ratio)
        return cfg

    @classmethod
    def from_pretrained(cls, model_id: str = DEFAULT_MODEL_ID) -> FerdConfig:
        """Load from the Hub, falling back to the locked defaults when offline."""
        try:
            text_config = _load_text_config(model_id)
        except Exception as err:
            warnings.warn(f"FERD_CONFIG_FALLBACK: {err}")
            return cls()
        return cls.from_dict(text_config)
