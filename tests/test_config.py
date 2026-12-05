import pytest, warnings
from ferd_35b_a3b.config import FerdConfig, DEFAULT_MODEL_ID

def test_defaults_match_locked_qwen4_values():
    c = FerdConfig()
    assert DEFAULT_MODEL_ID == "Qwen/Qwen4-35B-A3B"
    for k, v in dict(num_hidden_layers=40, num_experts=256, num_experts_per_tok=8, top_k=8,
                     hidden_size=2048, moe_intermediate_size=512, vocab_size=248320,
                     max_position_embeddings=1_048_576, full_attention_interval=4,
                     qsa_index_heads=4, qsa_budget_blocks=512, ple_embed_dim=2048,
                     ngram_vocab_size_base=10_000_000, dtype="bfloat16",
                     rank_identity=2048, observer_dim=2048,
                     local_candidates=40, resonance_threshold=0.0, fatigue_chunk=1024,
                     irritation_coupling=True, stock_router=False,
                     eta_affinity=0.15, vote_temperature=1.0).items():
        assert getattr(c, k) == v

def test_layer_pattern_is_3to1_and_bands():
    c = FerdConfig()
    kinds = [c.layer_kind(i) for i in range(40)]
    assert kinds == ["gdn", "gdn", "gdn", "qsa"] * 10
    assert c.depth_band(0) == "syntactic" and c.depth_band(9) == "syntactic"
    assert c.depth_band(10) == "semantic" and c.depth_band(27) == "semantic"
    assert c.depth_band(28) == "reasoning" and c.depth_band(39) == "reasoning"

def test_set_stock_router_roundtrip():
    c = FerdConfig(); c.set_stock_router(True)
    assert c.stock_router is True
    c.set_stock_router(False); assert c.stock_router is False

def test_from_dict_maps_hf_text_config():
    c = FerdConfig.from_dict({"num_hidden_layers": 40, "hidden_size": 2048, "num_experts": 256,
        "num_experts_per_tok": 8, "moe_intermediate_size": 512, "indexer_n_heads": 4,
        "indexer_head_dim": 128, "indexer_compress_ratio": 4, "indexer_budget": 2048,
        "nonsense_key": 1})
    assert c.qsa_index_heads == 4 and c.qsa_budget_blocks == 512
    assert c.hidden_size == 2048 and c.moe_intermediate_size == 512

def test_from_pretrained_falls_back_on_failure(monkeypatch):
    from ferd_35b_a3b import config as cfg_mod
    def boom(mid): raise ImportError("no transformers / no network")
    monkeypatch.setattr(cfg_mod, "_load_text_config", boom)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        c = FerdConfig.from_pretrained("Qwen/Qwen4-35B-A3B")
    assert any("FERD_CONFIG_FALLBACK" in str(x.message) for x in w)
    assert c.num_hidden_layers == 40 and c.num_experts == 256

def test_from_pretrained_uses_text_config(monkeypatch):
    from ferd_35b_a3b import config as cfg_mod
    monkeypatch.setattr(cfg_mod, "_load_text_config",
                        lambda mid: {"hidden_size": 1024, "num_experts": 128})
    c = FerdConfig.from_pretrained("some/model")
    assert c.hidden_size == 1024 and c.num_experts == 128
