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

    # Tier 0 decoupled selection / stationary memory switches (None/False keep V4 bit-exact).
    selection_temperature: float | None = None
    normalize_memory_updates: bool = False

    # V5 Luhmannian autopoiesis & second-order deliberation (Part 2 Pillars 1-4).
    # Setting ``autopoietic_mode=True`` activates the coherent V5 preset.
    autopoietic_mode: bool = False
    compact_observers: bool = False
    deliberation_dim: int = 64
    # Pillar 1: sequence-scoped causal fast memory ("off" | "covariance" | "predictive")
    fast_memory_mode: str = "off"
    fast_memory_decay: float = 0.95
    eta_fast: float = 0.15
    fast_memory_chunk: int = 16
    causal_fatigue: bool = False
    # Pillar 2: nonlinear Spencer-Brown distinction & Gram-Schmidt blind-spot OMP
    nonlinear_distinction: bool = False
    distinction_sharpness: float = 1.0
    blind_spot_omp: bool = False
    lambda_blind: float = 0.35
    blind_spot_halt_tol: float = 0.0
    min_active_experts: int = 4
    # Pillar 3: per-token causal irritation coupling
    per_token_irritation: bool = False
    kappa_tau_irr: float = 0.25
    # Pillar 4: token-conditioned double contingency & eigen-deliberation
    eigen_deliberation_steps: int = 0
    eigen_alpha: float = 0.35
    eigen_red_beta: float = 0.5
    eigen_halt_tol: float = 0.02
    eigen_weight_dispatch: bool = False

    def __post_init__(self) -> None:
        if self.autopoietic_mode:
            self.apply_autopoietic_preset()

    def apply_autopoietic_preset(self) -> None:
        """Activate the coherent V5 autopoietic & second-order deliberation preset.

        Called automatically when ``autopoietic_mode=True`` at construction or
        when an eval/training arm enables ``autopoietic_mode``. Leaves explicit
        non-default user overrides intact where already configured.
        """
        self.autopoietic_mode = True
        self.compact_observers = True
        if self.rank_identity > self.deliberation_dim:
            self.rank_identity = self.deliberation_dim
        if self.observer_dim > self.deliberation_dim:
            self.observer_dim = self.deliberation_dim
        if self.selection_temperature is None:
            self.selection_temperature = 1.0
        self.normalize_memory_updates = True
        if self.fast_memory_mode == "off":
            self.fast_memory_mode = "covariance"
        self.causal_fatigue = True
        self.nonlinear_distinction = True
        self.blind_spot_omp = True
        self.per_token_irritation = True
        if self.eigen_deliberation_steps == 0:
            self.eigen_deliberation_steps = 2
        self.eigen_weight_dispatch = True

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
