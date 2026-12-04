# FERD 35B-A3B — V4 Luhmannian MoE (HGL-PPV) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Clean PyTorch repo implementing the V4 Complete Luhmannian MoE (HGL-PPV) router, ridge calibration, three-tier memory hierarchy, atomic eval ladder, and streaming chat CLI for `Qwen/Qwen4-35B-A3B`.

**Architecture:** One config dataclass pinned to HF `qwen4_moe` constants; a per-layer `LuhmannObserverPack` (dual-pole distinction clarity, silence gate, Stage A screening, Stage B1 peer election) orchestrated by `LuhmannRouter` with a training-only `CompetenceSenate`; host-pinned int4 + VRAM LRU + anchor tiers; closed-form ridge calibration; thin CLIs over testable pure functions.

**Tech Stack:** Python 3.11, torch (CPU for all tests), safetensors, setuptools, pytest. `transformers>=5.23` optional extra `[hf]`.

**Spec:** `docs/superpowers/specs/2026-12-04-ferd-35b-a3b-v4-luhmann-moe-spec.md` — read it alongside this plan; conflicts resolve against the spec.

## Global Constraints

- Every `pytest` or CLI smoke command runs with `CUDA_VISIBLE_DEVICES=""` prefix (never touch the RTX 3090). `make test` enforces it.
- Strict TDD per task: failing test first → implement → green → commit. Small atomic commits.
- Zero legacy shims: no aliases, compat re-exports, TODO stubs, or placeholder bodies.
- Locked defaults verbatim from HF config.json: `num_hidden_layers=40`, `num_experts=256`, `num_experts_per_tok=8`, `top_k=8`, `hidden_size=2048`, `moe_intermediate_size=512`, `shared_expert_intermediate_size=512`, `vocab_size=248320`, `max_position_embeddings=1048576`, `full_attention_interval=4`, `qsa_index_heads=4`, `qsa_indexer_head_dim=128`, `qsa_compress_ratio=4`, `qsa_budget_blocks=512`, `ple_embed_dim=2048`, `ngram_vocab_size_base=10000000`, `ngram_size=3`, `dtype="bfloat16"`.
- Package `src/ferd_35b_a3b/`, project name `ferd-35b-a3b`, version `0.4.0`, requires-python `>=3.11`, hard deps `torch>=2.7`, `safetensors>=0.5`.
- Tests: no network, no CUDA, tiny dims via `tiny_cfg` fixture; full-scale defaults asserted as values only.
- Windows host-pin: total pinned memory budget default 16 GiB (`--host-pin-budget-gb`), hard cap 24 GiB; guard raises **before** allocating.
- `rel_mem [E,E]` never left zeroed on fresh init; symmetric; `reset_session()` restores `rel_mem_base.clone()` bitwise.
- Senate (`Stage B2`) runs only when `module.training is True`; inference has zero cross-layer blocking.
- All observer math float32; expert weights bf16; config default dtype bf16.

## Review Focus

1. HF config load failure (no network / unknown model id) → falls back to locked defaults with warning containing `FERD_CONFIG_FALLBACK`; never crashes (Task 2).
2. Silence gate: `τ_silence <= 0` never skips (lossless baseline); a skipped token routes **zero** routed experts (`expert_idx`/`weights` length 0) without crashing — shared expert only (Task 4).
3. `reset_session()` → bitwise-identical routing logits on identical inputs across runs (benchmark determinism) (Tasks 7, 14).
4. Crash mid-write never leaves a half-written results file; `check_verdict` fails closed on missing metrics (Task 12).
5. Host-pin over-budget raises before allocation; int4 round-trip error per row ≤ `scale/7` (Tasks 9, 10).

## File Structure

```
pyproject.toml  Makefile  README.md  .gitignore
src/ferd_35b_a3b/__init__.py  config.py  luhmann.py  host_bank.py  ple_offload.py  ridge.py
scripts/calibrate.py  scripts/run_eval_arm.py  scripts/chat.py
tests/conftest.py + test_package, test_config, test_luhmann_core, test_resonance,
      test_stage_a, test_stage_b1, test_rel_mem, test_senate, test_host_bank,
      test_ple_offload, test_ridge, test_run_eval_arm, test_chat, test_e2e
```

---

### Task 1: Repo scaffold + importable package

**Files:**
- Create: `pyproject.toml`, `Makefile`, `.gitignore`, `src/ferd_35b_a3b/__init__.py`, `tests/conftest.py`, `tests/test_package.py`

**Interfaces:**
- Consumes: nothing.
- Produces: importable package `ferd_35b_a3b` (`__version__ == "0.4.0"`); `pytest` resolves `src/` via `tests/conftest.py` (no install needed); `make test` runs `CUDA_VISIBLE_DEVICES="" python -m pytest -q`.

- [ ] **Step 1: Write failing test `tests/test_package.py`**

```python
import ferd_35b_a3b

def test_package_version():
    assert ferd_35b_a3b.__version__ == "0.4.0"
```

- [ ] **Step 2: Run to verify it fails** — Run: `CUDA_VISIBLE_DEVICES="" python -m pytest -q` → FAIL (`ModuleNotFoundError: ferd_35b_a3b`).
- [ ] **Step 3: Implement scaffold.**
  - `src/ferd_35b_a3b/__init__.py`: `__version__ = "0.4.0"`.
  - `tests/conftest.py`: insert `str(pathlib.Path(__file__).resolve().parents[1] / "src")` at `sys.path[0]`.
  - `pyproject.toml`: setuptools backend; `[project] name="ferd-35b-a3b", version="0.4.0", requires-python=">=3.11", dependencies=["torch>=2.7","safetensors>=0.5"]`; `[project.optional-dependencies] hf=["transformers>=5.23"]`; `[tool.setuptools.packages.find] where=["src"]`; `[tool.pytest.ini_options] testpaths=["tests"]`.
  - `Makefile` (bash recipes): `test: CUDA_VISIBLE_DEVICES="" python -m pytest -q`; `smoke: CUDA_VISIBLE_DEVICES="" python scripts/chat.py --dry-run --no-thinking --prompt "hello"`; `install: python -m pip install -e ".[hf]"`; `.PHONY` all.
  - `.gitignore`: `__pycache__/`, `.pytest_cache/`, `results/`, `pairs_v2/`, `.superpowers/`, `*.egg-info/`, `build/`.
- [ ] **Step 4: Green** — `CUDA_VISIBLE_DEVICES="" python -m pytest -q` → 1 passed.
- [ ] **Step 5: Commit** — `git add -A && git commit -m "chore: scaffold ferd-35b-a3b package, makefile, pytest harness"`

---

### Task 2: Config-driven `Qwen4-35B-A3B` backbone config

**Files:**
- Create: `src/ferd_35b_a3b/config.py`, `tests/test_config.py`
- Modify: `src/ferd_35b_a3b/__init__.py` (re-export `DEFAULT_MODEL_ID`, `FerdConfig`)

**Interfaces:**
- Consumes: Task 1 package.
- Produces: `DEFAULT_MODEL_ID = "Qwen/Qwen4-35B-A3B"`; mutable `@dataclass FerdConfig` with locked fields from Global Constraints plus Luhmann V4 fields: `rank_identity=64`, `observer_dim=64`, `beta_neg=0.5`, `resonance_threshold=0.0`, `local_candidates=40`, `alpha_f=0.1`, `gamma_tok=0.99`, `fatigue_chunk=1024`, `lambda_repulse=0.35`, `beta_irr=0.5`, `irritation_coupling=True`, `gamma_rel=0.995`, `eta_rel=0.01`, `lam_pop=0.25`, `ema_win_decay=0.99`, `eta_affinity=0.05`, `senate_margin=0.2`, `senate_loss_coef=0.01`, `vram_reserve_mib=1536`, `host_pin_budget_gb=16.0`, `host_pin_hard_cap_gb=24.0`, `stock_router=False`. Methods: `set_stock_router(value: bool = True) -> None`; `layer_kind(layer: int) -> str` (`"qsa"` iff `(layer+1) % full_attention_interval == 0`, else `"gdn"`); `depth_band(layer: int) -> str` (`"syntactic"` 0–9, `"semantic"` 10–27, `"reasoning"` 28–39); `@classmethod from_dict(text_config: dict) -> FerdConfig` (maps HF keys: `indexer_n_heads→qsa_index_heads`, `indexer_head_dim→qsa_indexer_head_dim`, `indexer_budget // indexer_compress_ratio → qsa_budget_blocks`, plus the locked-name keys; unknown keys ignored); `@classmethod from_pretrained(model_id: str = DEFAULT_MODEL_ID) -> FerdConfig` (tries `_load_text_config(model_id)`; on **any** exception `warnings.warn("FERD_CONFIG_FALLBACK: <err>")` and returns `FerdConfig()` defaults). Module-level `_load_text_config(model_id) -> dict` imports transformers inside the function and reads `AutoConfig.from_pretrained(model_id).text_config` (dict-ified).

- [ ] **Step 1: Write failing `tests/test_config.py`**

```python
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
                     local_candidates=40, resonance_threshold=0.0, fatigue_chunk=1024,
                     irritation_coupling=True, stock_router=False).items():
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
```

- [ ] **Step 2: Verify fail** — `CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_config.py -q` → collection error (`No module named ferd_35b_a3b.config`).
- [ ] **Step 3: Implement `config.py`** per Interfaces (plain stdlib; torch not needed here). Re-export in `__init__.py`.
- [ ] **Step 4: Green** — same command → 6 passed.
- [ ] **Step 5: Commit** — `"feat: config-driven Qwen4-35B-A3B backbone with stock-router switch and HF fallback"`

---

### Task 3: Observer core — two-sided distinction, clarity, grad flow, rel_mem buffers

**Files:**
- Create: `src/ferd_35b_a3b/luhmann.py`, `tests/test_luhmann_core.py`
- Modify: `tests/conftest.py` (append fixture)

**Interfaces:**
- Consumes: `FerdConfig` (Task 2).
- Produces: `class LuhmannObserverPack(nn.Module)` with `__init__(cfg)`; Parameters float32 `a_pos [E,H]`, `a_neg [E,H]` (`randn*0.02`), `struct_e [E, rank_identity]`, `W_q nn.Linear(H, observer_dim, bias=False)`, `W_id nn.Linear(rank_identity, observer_dim, bias=False)`; buffers `m [E, rank_identity]` (fixed L2-unit rows; `register_buffer`, no grad), `rel_mem [E,E]`, `rel_mem_base [E,E]` (equal, symmetric, **nonzero**: `1e-2 * symmetric randn`, seeded `torch.Generator`), `ema_win [E]` zeros. Methods used by later tasks: `clarity(x: [B,T,H]) -> [B,T,E]`, `resonance_skip(d) -> [B,T] bool`, `stage_a_scores(d, history_mask=None) -> [B,T,E]`, `screen(d, history_mask=None) -> [B,T,K]`, `update_ema_win(expert_idx: LongTensor [B,T,k])`, `elect(scores [B,T,K], cand LongTensor [B,T,K], lam_r, target_mass=1.0) -> ElectResult`, `observe_update(votes [.. , E])`, `reset_session()`. `ElectResult = NamedTuple(expert_idx [B,T,top_k], weights [B,T,top_k], rep_idx [B,T], rep_state [B,T,r], entropy [B,T])`. Semantics of `clarity`: `q = x @ W_q.weight.T`; `P = a_pos @ W_q.weight.T`; `N = a_neg @ W_q.weight.T`; `U = F.normalize(struct_e, dim=-1)`; `d = einsum("btr,er,er->bte", q, P, U) − cfg.beta_neg * einsum("btr,er,er->bte", q, N, U)` — s_pos/s_neg are the token's observation through the expert's marked/unmarked form, u_e the normalized structural signature (ruling: `struct_e` defines `u_e`; `m` feeds alliance affinity).
- `tests/conftest.py` fixture:

```python
@pytest.fixture
def tiny_cfg():
    return FerdConfig(num_hidden_layers=4, num_experts=16, hidden_size=32,
                      moe_intermediate_size=8, rank_identity=8, observer_dim=8,
                      local_candidates=8, top_k=4)
```

- [ ] **Step 1: Write failing `tests/test_luhmann_core.py`**

```python
import torch, pytest
from ferd_35b_a3b.luhmann import LuhmannObserverPack

def test_param_shapes_and_fixed_identity(tiny_cfg):
    pack = LuhmannObserverPack(tiny_cfg)
    E, H, ri = tiny_cfg.num_experts, tiny_cfg.hidden_size, tiny_cfg.rank_identity
    assert pack.a_pos.shape == (E, H) and pack.a_neg.shape == (E, H) and pack.a_pos.dtype == torch.float32
    assert pack.struct_e.shape == (E, ri) and pack.m.shape == (E, ri)
    assert torch.allclose(pack.m.norm(dim=-1), torch.ones(E), atol=1e-6)
    assert "m" not in dict(pack.named_parameters())
    assert pack.rel_mem.shape == (E, E) and pack.rel_mem_base.shape == (E, E)
    assert pack.rel_mem.abs().sum() > 0                      # never left zeroed
    assert torch.equal(pack.rel_mem, pack.rel_mem_base)
    assert torch.equal(pack.rel_mem, pack.rel_mem.T)

def test_clarity_formula_reference(tiny_cfg):
    import torch.nn.functional as F
    pack = LuhmannObserverPack(tiny_cfg)
    x = torch.randn(2, 3, tiny_cfg.hidden_size)
    d = pack.clarity(x)
    assert d.shape == (2, 3, tiny_cfg.num_experts)
    q = x @ pack.W_q.weight.T; P = pack.a_pos @ pack.W_q.weight.T
    N = pack.a_neg @ pack.W_q.weight.T; U = F.normalize(pack.struct_e, dim=-1)
    ref = (torch.einsum("btr,er,er->bte", q, P, U)
           - tiny_cfg.beta_neg * torch.einsum("btr,er,er->bte", q, N, U))
    assert torch.allclose(d, ref, atol=1e-6)

def test_clarity_grad_flows_to_dual_poles(tiny_cfg):
    pack = LuhmannObserverPack(tiny_cfg)
    pack.clarity(torch.randn(1, 2, tiny_cfg.hidden_size)).sum().backward()
    for p in (pack.a_pos, pack.a_neg, pack.W_q.weight, pack.struct_e):
        assert p.grad is not None and p.grad.abs().sum() > 0
```

- [ ] **Step 2: Verify fail** — `CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_luhmann_core.py -q` → import error.
- [ ] **Step 3: Implement pack init + `clarity` + buffer init** (methods owned by later tasks do not exist yet; do not add `NotImplementedError` placeholders beyond those tasks).
- [ ] **Step 4: Green** → 3 passed.
- [ ] **Step 5: Commit** — `"feat: LuhmannObserverPack dual-pole distinction core with graded clarity"`

---

### Task 4: Selective resonance / operational silence gate

**Files:**
- Modify: `src/ferd_35b_a3b/luhmann.py` (add `resonance_skip`, router skeleton `LuhmannRouter`, `LayerRoute`), `tests/test_resonance.py`
- Modify: `src/ferd_35b_a3b/__init__.py` (export `LuhmannObserverPack`, `LuhmannRouter`)

**Interfaces:**
- Consumes: pack from Task 3.
- Produces: `pack.resonance_skip(d: [B,T,E]) -> [B,T] bool` — `False` everywhere if `cfg.resonance_threshold <= 0`, else `(d.amax(-1) < cfg.resonance_threshold)`. `LayerRoute = NamedTuple(expert_idx [B,T,k], weights [B,T,k], skipped [B,T] bool, irritation [B,T])`. `class LuhmannRouter(nn.Module)`: `__init__(cfg)` builds `self.packs = nn.ModuleList(LuhmannObserverPack(cfg) for _ in range(cfg.num_hidden_layers))`; `forward_layer(layer: int, x, *, history_mask=None, stock_probs=None, irritation_in=None) -> LayerRoute`; `stats() -> dict` keys `silence_skips`, `routed_tokens`, `silence_skip_rate` (float, `skips / max(1, skips + routed_tokens)`). Routing pipeline (full pipeline lands in Task 6; here skipped tokens short-circuit): if skip row → `expert_idx`/`weights` width 0 (`torch.full(..., -1)` not used — empty tensors), `weights` sum 0, counter increments. `cfg.stock_router is True` path (stock softmax top-k) lands in Task 6 — not here.
- `tiny_cfg` for the silence test sets `resonance_threshold` on the fixture's cfg instance.

- [ ] **Step 1: Write failing `tests/test_resonance.py`**

```python
import torch
from ferd_35b_a3b.luhmann import LuhmannObserverPack, LuhmannRouter

def test_default_gate_never_skips(tiny_cfg):
    assert tiny_cfg.resonance_threshold == 0.0
    pack = LuhmannObserverPack(tiny_cfg)
    d = torch.full((2, 3, tiny_cfg.num_experts), -10.0)
    assert not pack.resonance_skip(d).any()

def test_tau_skips_unmarked_tokens(tiny_cfg):
    tiny_cfg.resonance_threshold = 0.5
    pack = LuhmannObserverPack(tiny_cfg)
    d = torch.full((2, 3, tiny_cfg.num_experts), -10.0)
    d[0, 0, 5] = 1.0
    skip = pack.resonance_skip(d)
    assert skip.shape == (2, 3)
    assert not bool(skip[0, 0])
    assert bool(skip[1, 1]) and bool(skip[0, 1, ]) if False else True  # see next asserts

def test_skipped_token_routes_zero_experts(tiny_cfg):
    tiny_cfg.resonance_threshold = 10.0          # force total silence
    router = LuhmannRouter(tiny_cfg); router.eval()
    route = router.forward_layer(0, torch.zeros(1, 2, tiny_cfg.hidden_size))
    assert route.skipped.all()
    assert route.expert_idx.shape == (1, 2, 0) and route.weights.shape == (1, 2, 0)
    assert float(route.weights.sum()) == 0.0
    s = router.stats()
    assert s["silence_skips"] == 2 and s["routed_tokens"] == 0 and s["silence_skip_rate"] == 1.0
```

(`test_tau_skips_unmarked_tokens`: drop the placeholder line; keep the three skip asserts — reviewer gate.)

- [ ] **Step 2: Verify fail** — `CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_resonance.py -q` → `ImportError: LuhmannRouter` / missing method.
- [ ] **Step 3: Implement** `resonance_skip`, `LayerRoute`, `LuhmannRouter.__init__` + skip short-circuit in `forward_layer` + counters. Non-skipped rows may run the minimal Task-3-era selection (softmax clarity top-k) until Task 6 replaces it — no dead branches left behind after Task 6.
- [ ] **Step 4: Green** → 3 passed.
- [ ] **Step 5: Commit** — `"feat: selective resonance gate with operational silence and skip-rate stats"`

---

### Task 5: Stage A — competence screening (popularity, alliance affinity, causal fatigue, Top-40)

**Files:**
- Modify: `src/ferd_35b_a3b/luhmann.py` (add `decayed_cumsum`, `stage_a_scores`, `screen`, `update_ema_win`), `tests/test_stage_a.py`

**Interfaces:**
- Consumes: pack, buffers (`ema_win`, `rel_mem`) from Task 3.
- Produces: `decayed_cumsum(mask: Tensor, gamma: float, chunk: int = 1024, dim: int = -3) -> Tensor` (any leading dims, chunked scan along `dim`, result == `m[t] + gamma*prev`, assert `chunk >= 1`); `pack.stage_a_scores(d: [B,T,E], history_mask: [B,T,E]|None) -> [B,T,E]`:
  `s = d − cfg.lam_pop * torch.log1p(ema_win) + cfg.eta_affinity * (softmax(d,-1) @ rel_mem) − cfg.alpha_f * decayed_cumsum(history_mask, cfg.gamma_tok, cfg.fatigue_chunk)` (fatigue term only when `history_mask` given; affinity term only when `cfg.eta_affinity != 0`; `history_mask` values 1.0 = expert won that token slot).
  `pack.screen(d, history_mask=None) -> LongTensor [B,T,K]`, `K = min(cfg.local_candidates, E)`, top-K of `stage_a_scores`, distinct per row; `pack.update_ema_win(expert_idx [B,T,k])`: `ema_win ← ema_win * cfg.ema_win_decay + bincount(counts per token)`.

- [ ] **Step 1: Write failing `tests/test_stage_a.py`**

```python
import torch
from ferd_35b_a3b.luhmann import LuhmannObserverPack, decayed_cumsum

def test_decayed_cumsum_matches_naive_chunked():
    torch.manual_seed(1)
    mask = (torch.rand(2, 17, 5) > 0.5).float()
    F = decayed_cumsum(mask, 0.7, chunk=4)
    ref = torch.zeros_like(mask)
    ref[..., 0, :] = mask[..., 0, :]
    for t in range(1, 17):
        ref[..., t, :] = mask[..., t, :] + 0.7 * ref[..., t - 1, :]
    assert torch.allclose(F, ref, atol=1e-6)

def test_popularity_prior_penalizes_hot_experts(tiny_cfg):
    tiny_cfg.eta_affinity = 0.0; tiny_cfg.alpha_f = 0.0; tiny_cfg.lam_pop = 1.0
    pack = LuhmannObserverPack(tiny_cfg)
    with torch.no_grad():
        pack.ema_win.copy_(torch.ones(tiny_cfg.num_experts)); pack.ema_win[3] = 50.0
    s = pack.stage_a_scores(torch.zeros(1, 1, tiny_cfg.num_experts))
    assert s[0, 0, 3] < 0.0
    assert torch.allclose(s[0, 0, 0], s[0, 0, 1])

def test_alliance_affinity_uses_rel_mem(tiny_cfg):
    tiny_cfg.lam_pop = 0.0; tiny_cfg.alpha_f = 0.0; tiny_cfg.eta_affinity = 1.0
    pack = LuhmannObserverPack(tiny_cfg)
    with torch.no_grad():
        pack.rel_mem.zero_(); pack.rel_mem[:, 2] = 10.0; pack.rel_mem[2, :] = 10.0
    s = pack.stage_a_scores(torch.zeros(1, 1, tiny_cfg.num_experts))
    assert s[0, 0, 2] > s[0, 0, 0]

def test_fatigue_is_causal_and_expert_specific(tiny_cfg):
    tiny_cfg.eta_affinity = 0.0; tiny_cfg.lam_pop = 0.0
    tiny_cfg.alpha_f = 1.0; tiny_cfg.gamma_tok = 0.5
    pack = LuhmannObserverPack(tiny_cfg)
    hist = torch.zeros(1, 3, tiny_cfg.num_experts); hist[0, 1, 2] = 1.0
    s = pack.stage_a_scores(torch.zeros(1, 3, tiny_cfg.num_experts), history_mask=hist)
    assert s[0, 0, 2] == 0.0                      # causal: nothing before t=0
    assert s[0, 1, 2] == pytest.approx(-1.0)
    assert s[0, 2, 2] == pytest.approx(-0.5)      # geometric decay
    assert s[0, 1, 5] == 0.0                      # expert-specific

def test_screen_shortlists_distinct_topk(tiny_cfg):
    pack = LuhmannObserverPack(tiny_cfg)
    idx = pack.screen(torch.randn(2, 3, tiny_cfg.num_experts))
    K = tiny_cfg.local_candidates
    assert idx.shape == (2, 3, K) and (idx >= 0).all() and (idx < tiny_cfg.num_experts).all()
    for row in idx.reshape(-1, K):
        assert len(set(row.tolist())) == K

def test_ema_win_streaming_update(tiny_cfg):
    tiny_cfg.ema_win_decay = 0.5
    pack = LuhmannObserverPack(tiny_cfg)
    idx = torch.zeros(1, 2, 2, dtype=torch.long)
    pack.update_ema_win(idx)                      # experts 3? no: zeros = expert 0 twice
    assert pack.ema_win[0].item() == pytest.approx(1.0)
    pack.update_ema_win(idx)
    assert pack.ema_win[0].item() == pytest.approx(1.5)
```

Add `import pytest` at top. Fix the expert id in `test_ema_win_streaming` to `0` consistently (idx all zeros).

- [ ] **Step 2: Verify fail** — `CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_stage_a.py -q` → import error.
- [ ] **Step 3: Implement** the four functions. `decayed_cumsum` approach: iterate chunks of `chunk` along `dim`, carry `prev` running decayed value (`prev = m_c + gamma*prev_c` via `torch.cumsum` trick or simple in-chunk loop); must never build a `[T,T]` matrix.
- [ ] **Step 4: Green** → 6 passed.
- [ ] **Step 5: Commit** — `"feat: Stage A competence screening with popularity, alliance affinity, causal fatigue"`

---

### Task 6: Stage B1 — peer election, top-8 stance repulsion, weights, irritation coupling

**Files:**
- Modify: `src/ferd_35b_a3b/luhmann.py` (add `elect`, `lambda_repulsion`, finish router pipeline + stock-router path), `tests/test_stage_b1.py`

**Interfaces:**
- Consumes: `screen`, `clarity` from Tasks 3/5; router from Task 4.
- Produces: `pack.elect(scores: [B,T,K], cand: LongTensor [B,T,K], lam_r: float, target_mass: float = 1.0) -> ElectResult`. Algorithm (exact):
  1. `probs = softmax(scores, dim=-1)` (committee probabilities).
  2. Peer election: `Pc = a_pos[cand] @ W_q.weight.T` → `[B,T,K,r]`; `L0_local = Pc @ Pc.transpose(-1,-2) / sqrt(observer_dim)`; `endorse = L0_local.mean(dim=-2)`; `rep_slot = endorse.argmax(-1)`; `rep_idx = cand.gather(-1, rep_slot.unsqueeze(-1)).squeeze(-1)`; `rep_state = Pc` gathered at `rep_slot`.
  3. Greedy top-k with stance repulsion: `stance = normalize(a_pos, dim=-1)`; loop k times: `adj = probs * (1 − lam_r * maxcos)` where `maxcos[b,t,slot] = max over already-picked slots of stance(cand_slot)·stance(cand_picked)` (0 on first pick); argmax → pick; mark picked (`adj[..., picked] = -inf` on later rounds).
  4. `weights = probs_sel / probs_sel.sum(-1, keepdim) * target_mass` (renormalized to stock active energy).
  5. `entropy = −(p_norm * log p_norm).sum(-1) / log(k)` over the selected renormalized weights (`p_norm = weights / weights.sum()`); returned as `[B,T]` in `ElectResult.entropy` (this is `I_L`).
  `router.lambda_repulsion(layer, irritation_in: float|Tensor|None) -> float`: `cfg.lambda_repulse` if `layer == 0` or `irritation_in is None` or `not cfg.irritation_coupling`, else `cfg.lambda_repulse * (1 + cfg.beta_irr * float(irritation_in))` (spec: `λ_r(L+1) = λ_r * (1 + β_irr * I_L)`).
  `router.forward_layer` full pipeline: `d = clarity(x)` → `resonance_skip` (silent rows) → `screen` → `elect(stage_a_scores at cand slots, cand, lambda_repulsion(layer, irritation_in), target_mass)` with `target_mass = topk(stock_probs, top_k).values.sum(-1) if stock_probs is not None else 1.0` (per-token tensor or float); `observe_update(one-hot of selected)`; `update_ema_win(selected)`. **Stock path:** when `cfg.stock_router` — `probs = softmax(stock_probs)`, `topk` k, weights renormalized; **no** `observe_update` / `update_ema_win` calls; `entropy` = normalized top-k entropy.

- [ ] **Step 1: Write failing `tests/test_stage_b1.py`**

```python
import math, torch, pytest
import torch.nn.functional as F
from ferd_35b_a3b.luhmann import LuhmannObserverPack, LuhmannRouter

def test_peer_election_picks_highest_endorsement(tiny_cfg):
    tiny_cfg.eta_affinity = 0.0; tiny_cfg.lam_pop = 0.0; tiny_cfg.alpha_f = 0.0
    r, E, H, K = tiny_cfg.observer_dim, tiny_cfg.num_experts, tiny_cfg.hidden_size, 8
    pack = LuhmannObserverPack(tiny_cfg)
    with torch.no_grad():
        W = torch.zeros(r, H); W[:, :r] = torch.eye(r); pack.W_q.weight.copy_(W)
        A = torch.zeros(E, H)
        A[:K] = F.pad(torch.eye(r), (0, H - r))          # candidates 0..7 orthogonal
        A[6, :r] = 1.0                                    # candidate 6 aligned with all
        pack.a_pos.copy_(A)
    d = torch.zeros(1, 1, E); d[0, 0, :K] = torch.arange(K, 0, -1, dtype=torch.float)
    cand = pack.screen(d)
    assert sorted(cand[0, 0].tolist()) == list(range(K))
    res = pack.elect(d[..., :K], cand, lam_r=0.0, target_mass=1.0)
    assert res.rep_idx.tolist() == [6]

def test_stance_repulsion_drops_duplicate_stance(tiny_cfg):
    tiny_cfg.top_k = 2
    pack = LuhmannObserverPack(tiny_cfg)
    with torch.no_grad():
        v = pack.a_pos[0].clone()
        pack.a_pos[1].copy_(v)                            # identical stance
        widx = torch.arange(float(tiny_cfg.hidden_size))
        pack.a_pos[2].copy_(widx - (widx @ v) / (v @ v) * v)   # exactly orthogonal
    scores = torch.tensor([[[0.0, -0.1, -0.2]]])
    cand = torch.tensor([[[0, 1, 2]]])
    repelled = pack.elect(scores, cand, lam_r=0.9, target_mass=1.0)
    plain = pack.elect(scores, cand, lam_r=0.0, target_mass=1.0)
    assert repelled.expert_idx[0, 0].tolist() == [0, 2]
    assert plain.expert_idx[0, 0].tolist() == [0, 1]

def test_weights_match_stock_top8_mass(tiny_cfg):
    pack = LuhmannObserverPack(tiny_cfg)
    router = LuhmannRouter(tiny_cfg); router.eval()
    x = torch.randn(1, 3, tiny_cfg.hidden_size)
    stock = torch.full((1, 3, tiny_cfg.num_experts), 1.0 / tiny_cfg.num_experts)
    route = router.forward_layer(0, x, stock_probs=stock)
    k = tiny_cfg.top_k
    expected = k / tiny_cfg.num_experts                  # uniform stock top-k mass
    assert route.weights.shape == (1, 3, k)
    assert torch.allclose(route.weights.sum(-1), torch.full((1, 3), expected), atol=1e-6)

def test_committee_entropy_bounds(tiny_cfg):
    pack = LuhmannObserverPack(tiny_cfg)
    K = tiny_cfg.local_candidates
    unif = pack.elect(torch.zeros(1, 1, K), torch.arange(K).view(1, 1, K), lam_r=0.0)
    assert torch.allclose(unif.entropy, torch.ones(1, 1), atol=1e-6)
    peak = pack.elect(F.one_hot(torch.tensor(0), K).float() * 50, torch.arange(K).view(1, 1, K), lam_r=0.0)
    assert 0.0 <= float(peak.entropy) <= 0.01

def test_lambda_coupling_formula(tiny_cfg):
    tiny_cfg.irritation_coupling = True; tiny_cfg.beta_irr = 0.5; tiny_cfg.lambda_repulse = 0.2
    router = LuhmannRouter(tiny_cfg)
    assert router.lambda_repulsion(1, 0.4) == pytest.approx(0.2 * 1.2)
    assert router.lambda_repulsion(1, None) == pytest.approx(0.2)
    assert router.lambda_repulsion(0, 0.4) == pytest.approx(0.2)   # layer 0: no predecessor
    tiny_cfg.irritation_coupling = False
    assert router.lambda_repulsion(1, 0.4) == pytest.approx(0.2)

def test_stock_router_matches_native_topk(tiny_cfg):
    tiny_cfg.set_stock_router(True)
    pack = LuhmannObserverPack(tiny_cfg)               # untouched stock path
    router = LuhmannRouter(tiny_cfg); router.eval()
    x = torch.randn(1, 2, tiny_cfg.hidden_size)
    stock = torch.softmax(torch.randn(1, 2, tiny_cfg.num_experts), -1)
    route = router.forward_layer(0, x, stock_probs=stock)
    top = stock.topk(tiny_cfg.top_k, dim=-1)
    assert torch.equal(route.expert_idx, top.indices)
    w_ref = top.values / top.values.sum(-1, keepdim=True)
    assert torch.allclose(route.weights, w_ref, atol=1e-7)
    assert torch.equal(router.packs[0].ema_win, torch.zeros(tiny_cfg.num_experts))
    assert torch.equal(router.packs[0].rel_mem, router.packs[0].rel_mem_base)
```

- [ ] **Step 2: Verify fail** — `CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_stage_b1.py -q` → missing `elect`.
- [ ] **Step 3: Implement** `elect`, `lambda_repulsion`, router pipeline (silent rows keep width-0 selection from Task 4), stock-router path. Replace Task 4's temporary "softmax clarity top-k" non-silent path with the full pipeline (delete the temporary branch — no shims).
- [ ] **Step 4: Green** → 6 passed.
- [ ] **Step 5: Commit** — `"feat: Stage B1 peer election, top-8 stance repulsion, stock router parity, irritation coupling"`

---

### Task 7: Two-timescale autopoietic closure — rel_mem update, session reset, persistence

**Files:**
- Modify: `src/ferd_35b_a3b/luhmann.py` (finish `observe_update`, `reset_session`; `LuhmannRouter.reset_session`), `tests/test_rel_mem.py`

**Interfaces:**
- Consumes: pack buffers (Task 3), router selection (Task 6).
- Produces: `pack.observe_update(votes: [.., E])` → `rel_mem ← cfg.gamma_rel * rel_mem + cfg.eta_rel * (votesᵀ @ votes)` (sum over all leading rows; votes may be one-hot or soft). Symmetry invariant: input symmetrized (`M + Mᵀ)/2`). `pack.reset_session()` → `rel_mem.copy_(rel_mem_base)` (bitwise). `router.reset_session()` → all packs. `pack.state_dict()` includes `rel_mem` and `rel_mem_base` (default persistent buffers — do not opt out).

- [ ] **Step 1: Write failing `tests/test_rel_mem.py`**

```python
import torch, pytest
import torch.nn.functional as F
from ferd_35b_a3b.luhmann import LuhmannObserverPack, LuhmannRouter

def test_observe_update_rule_exact(tiny_cfg):
    tiny_cfg.gamma_rel = 0.5; tiny_cfg.eta_rel = 0.1
    pack = LuhmannObserverPack(tiny_cfg)
    with torch.no_grad(): pack.rel_mem.zero_()
    v = torch.zeros(1, 2, tiny_cfg.num_experts)
    v[..., 3] = 1.0; v[..., 7] = 1.0
    pack.observe_update(v)
    assert pack.rel_mem[3, 7] == pytest.approx(0.2)      # 2 votes × eta
    assert pack.rel_mem[3, 3] == pytest.approx(0.2)
    assert torch.equal(pack.rel_mem, pack.rel_mem.T)

def test_reset_session_bitwise(tiny_cfg):
    pack = LuhmannObserverPack(tiny_cfg)
    votes = F.one_hot(torch.randint(0, tiny_cfg.num_experts, (1, 4, 4)), tiny_cfg.num_experts).float()
    pack.observe_update(votes)
    assert not torch.equal(pack.rel_mem, pack.rel_mem_base)
    pack.reset_session()
    assert torch.equal(pack.rel_mem, pack.rel_mem_base)

def test_router_reset_restores_all_packs(tiny_cfg):
    router = LuhmannRouter(tiny_cfg); router.eval()
    x = torch.randn(1, 3, tiny_cfg.hidden_size)
    for L in range(tiny_cfg.num_hidden_layers):
        router.forward_layer(L, x, stock_probs=torch.softmax(torch.randn(1, 3, tiny_cfg.num_experts), -1))
    changed = any(not torch.equal(p.rel_mem, p.rel_mem_base) for p in router.packs)
    assert changed
    router.reset_session()
    assert all(torch.equal(p.rel_mem, p.rel_mem_base) for p in router.packs)

def test_session_state_roundtrips_via_state_dict(tiny_cfg, tmp_path):
    pack = LuhmannObserverPack(tiny_cfg)
    pack.observe_update(torch.rand(1, 5, tiny_cfg.num_experts))
    sd = pack.state_dict()
    assert "rel_mem" in sd and "rel_mem_base" in sd and not torch.equal(sd["rel_mem"], sd["rel_mem_base"])
    other = LuhmannObserverPack(tiny_cfg)
    other.load_state_dict(sd)
    assert torch.equal(other.rel_mem, pack.rel_mem)
```

- [ ] **Step 2: Verify fail** — `CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_rel_mem.py -q` → `observe_update` missing or wrong.
- [ ] **Step 3: Implement** per Interfaces (`votesᵀ @ votes` = Σ outer products over leading dims).
- [ ] **Step 4: Green** → 4 passed.
- [ ] **Step 5: Commit** — `"feat: two-timescale relational memory with session reset and persistence"`

---

### Task 8: Stage B2 — training-only cross-layer Competence Senate

**Files:**
- Modify: `src/ferd_35b_a3b/luhmann.py` (add `CompetenceSenate`, router rep capture + `senate_loss`), `tests/test_senate.py`

**Interfaces:**
- Consumes: `elect` rep states (Task 6), `depth_band` (Task 2).
- Produces: `class CompetenceSenate(nn.Module)`: `__init__(cfg)` — `W_q: Linear(observer_dim, observer_dim, bias=False)`, `W_k: Linear(observer_dim + 8, observer_dim, bias=False)` (8 = band-embedding dim), buffer `band_emb [num_hidden_layers, 8]` (randn*0.1). `forward(reps: [L, r]) -> Tensor | None` — returns `None` when `not self.training`; else `Q = reps @ W_q.T`, `Kv = cat([reps, band_emb], -1) @ W_k.T`, `L0 = softmax(Q @ Kv.T / sqrt(r))` (drawn for gradient path — spec `K = [S_40 ‖ E_40]·W_k`), `cos = normalize(reps) @ normalize(reps).T`, pair mask `mask[i,j] = 1` iff `cfg.depth_band(i) != cfg.depth_band(j)` and `i != j`, `loss = relu(cos − cfg.senate_margin)[mask].mean()`. Router: during `self.training`, `forward_layer` stores `pack._last_rep = res.rep_state.mean(dim=(0,1))` (`[r]`); `router.senate_loss() -> Tensor | None` — `None` if not training or any pack lacks `_last_rep`; else `cfg.senate_loss_coef * senate.stack(reps).` compute: stack reps into `[L, r]` (keeps autograd graph to `a_pos`), call senate. Senate module is `self.senate` on the router. Zero cost when eval: no rep capture, `senate_loss()` → `None`.

- [ ] **Step 1: Write failing `tests/test_senate.py`**

```python
import torch, pytest
from ferd_35b_a3b.config import FerdConfig
from ferd_35b_a3b.luhmann import CompetenceSenate, LuhmannRouter

@pytest.fixture
def full_cfg():
    return FerdConfig(observer_dim=16, rank_identity=16)      # real 40-layer band structure

def test_senate_inactive_at_inference(full_cfg):
    senate = CompetenceSenate(full_cfg); senate.eval()
    assert senate(torch.randn(40, 16)) is None

def test_senate_penalizes_cross_band_overlap_only(full_cfg):
    senate = CompetenceSenate(full_cfg); senate.train()
    dup = senate(torch.ones(40, 16))
    assert dup is not None and float(dup) > 0
    sep = torch.zeros(40, 16)
    sep[:10, 0] = 1.0; sep[10:28, 1] = 1.0; sep[28:, 2] = 1.0   # one direction per band
    loss = senate(sep)
    assert float(loss) < 1e-6                                    # within-band overlap not penalized

def test_senate_loss_grads_reach_dual_poles(full_cfg):
    full_cfg.local_candidates = 8; full_cfg.top_k = 2
    router = LuhmannRouter(full_cfg); router.train()
    x = torch.randn(1, 3, full_cfg.hidden_size)
    irr = None
    for L in range(full_cfg.num_hidden_layers):
        route = router.forward_layer(L, x, irritation_in=irr)
        irr = route.irritation.mean()
    loss = router.senate_loss()
    assert loss is not None and loss.requires_grad
    loss.backward()
    assert router.packs[0].a_pos.grad is not None
    assert router.senate.W_q.weight.grad is not None

def test_senate_none_at_eval_router(full_cfg):
    full_cfg.local_candidates = 8
    router = LuhmannRouter(full_cfg); router.eval()
    for L in range(full_cfg.num_hidden_layers):
        router.forward_layer(L, torch.randn(1, 2, full_cfg.hidden_size))
    assert router.senate_loss() is None
```

- [ ] **Step 2: Verify fail** — `CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_senate.py -q` → `CompetenceSenate` missing.
- [ ] **Step 3: Implement** per Interfaces. Keep `_last_rep` cleared (`None`) on every eval forward to forbid stale leakage.
- [ ] **Step 4: Green** → 4 passed.
- [ ] **Step 5: Commit** — `"feat: training-only cross-layer competence senate with band specialization loss"`

---

### Task 9: Three-tier memory hierarchy — int4 tier, VRAM LRU + anchors, auto budget

**Files:**
- Create: `src/ferd_35b_a3b/host_bank.py`, `tests/test_host_bank.py`

**Interfaces:**
- Consumes: `FerdConfig` (budget fields).
- Produces (`host_bank.py`):
  - `pack_int4(w: Tensor [R, D] f32) -> (packed uint8 [R, ceil(D/2)], scale f32 [R])` — per-row symmetric: `scale = w.abs().amax(-1)/7` (min 1e-12 clamp), `q = round(w / scale)` clipped `[-7, 7]`, pack signed nibbles low-then-high.
  - `unpack_int4(packed, scale, dtype=torch.float32) -> [R, D]` = `q.float() * scale.unsqueeze(-1)`.
  - `auto_vram_budget(reserve_mib: int, mem_info: Callable[[], tuple[int, int]]) -> int` bytes = `max(0, free_bytes − reserve_mib * 2**20)`; production default `mem_info=torch.cuda.mem_get_info`.
  - `class VramLruCache(capacity_bytes: int)`: `pin(key, tensor)` (anchor, never evicted, counts against capacity at init time only — over-capacity pin raises `ValueError("anchor exceeds VRAM budget")`), `put(key, tensor)` evicts oldest non-pinned until fits (raises `ValueError` if item alone > capacity), `get(key) -> Tensor|None` (LRU touch), `stats() -> dict(hits, misses, hit_rate, evictions, resident_bytes, pinned_bytes)`. Keys `(layer: int, expert: int)`.
  - `class PinnedExpertTier(cfg: FerdConfig, n_experts: int, dim: int)`: int4 store for one layer's cold experts; **budget guard at construction**: estimated `n_experts * dim // 2` bytes; raises `ValueError(f"host-pin budget exceeded: {est} > budget")` before any allocation; respects `cfg.host_pin_budget_gb` and hard cap `cfg.host_pin_hard_cap_gb` (effective budget = `min(budget, hard_cap)`). `store(expert, w)`, `load(expert) -> Tensor [·, D]` (dequantized bf16; unpinned slot returns zeros-filled? NO — raises `KeyError`), `nbytes` property.
  - `class ExpertBank(cfg, mem_info, device="cpu")`: composes per-layer `PinnedExpertTier`, one global `VramLruCache` (capacity from `auto_vram_budget(cfg.vram_reserve_mib, mem_info)` minus anchor bytes), `anchor(layer, expert, weight)` → pinned cache insert + records `layer._anchor_key`; `load(layer, expert, weight_fn: Callable[[], Tensor]) -> Tensor` returns bf16 tensor on `device`: anchors returned with **zero quantization error** (bf16 direct), cold experts via tier int4 dequant with `pack_int4` on store; prefetch: two-slot LIFO `prefetch(layer, expert, weight_fn)` executes eagerly on CPU (docstring notes CUDA stream + `non_blocking=True` path on GPU device). `stats() -> dict` incl. cache stats + tier bytes.
  - Anchor expert bf16 size math for docs: `3 * hidden_size * moe_intermediate_size * 2 bytes ≈ 6.0 MiB` per expert at stock dims; 40 anchors ≈ 240 MiB.

- [ ] **Step 1: Write failing `tests/test_host_bank.py`**

```python
import math, pytest, torch
from ferd_35b_a3b.config import FerdConfig
from ferd_35b_a3b.host_bank import (pack_int4, unpack_int4, auto_vram_budget,
                                    VramLruCache, PinnedExpertTier, ExpertBank)

def _slot(n=64): return torch.randn(2, n)

def test_int4_roundtrip_error_bound():
    w = torch.randn(5, 8)
    packed, scale = pack_int4(w)
    assert packed.dtype == torch.uint8 and packed.shape == (5, 4) and scale.shape == (5,)
    rec = unpack_int4(packed, scale)
    assert ((rec - w).abs().amax(dim=-1) <= scale * (1 / 7 + 1e-6)).all()

def test_auto_budget_subtracts_reserve():
    free, total = 24 * 2**30, 24 * 2**30
    assert auto_vram_budget(1536, lambda: (free, total)) == free - 1536 * 2**20
    assert auto_vram_budget(1536, lambda: (100, total)) == 0

def test_lru_evicts_oldest_pins_survive():
    cap = 3 * 64 * 4
    cache = VramLruCache(cap)
    cache.put((0, 0), _slot()); cache.put((0, 1), _slot()); cache.put((0, 2), _slot())
    assert cache.get((0, 0)) is not None          # touch -> now (0,1) oldest
    cache.put((0, 3), _slot())
    assert cache.get((0, 1)) is None and cache.get((0, 0)) is not None
    cache.pin((1, 9), _slot())
    for e in range(10, 16): cache.put((0, e), _slot())
    assert cache.get((1, 9)) is not None
    s = cache.stats(); assert s["evictions"] >= 6 and 0.0 < s["hit_rate"] < 1.0

def test_pinned_tier_budget_guard_before_alloc():
    cfg = FerdConfig(host_pin_budget_gb=0.0001)
    with pytest.raises(ValueError, match="host-pin budget exceeded"):
        PinnedExpertTier(cfg, n_experts=1_000_000, dim=8192)
    hard = FerdConfig(host_pin_budget_gb=100.0, host_pin_hard_cap_gb=0.0001)
    with pytest.raises(ValueError, match="host-pin budget exceeded"):
        PinnedExpertTier(hard, n_experts=1_000_000, dim=8192)

def test_pinned_tier_roundtrip():
    cfg = FerdConfig()
    tier = PinnedExpertTier(cfg, n_experts=4, dim=32)
    w = torch.randn(2, 32)
    tier.store(1, w)
    assert tier.load(1).dtype == torch.bfloat16
    assert torch.equal(tier.load(1), unpack_int4(*pack_int4(w)).to(torch.bfloat16))
    with pytest.raises(KeyError): tier.load(2)

def test_expert_bank_anchor_never_evicted_hot_cache_cold():
    cfg = FerdConfig()
    slot_bytes = 64 * 4
    bank = ExpertBank(cfg, mem_info=lambda: (10 * slot_bytes, 100 * slot_bytes), device="cpu")
    bank.anchor(0, 7, _slot())
    for L in range(1, 8):
        for e in range(6):
            bank.load((L), e, lambda: _slot())
    got = bank.load(0, 7, lambda: torch.zeros_like(_slot()))
    assert torch.equal(got, unpack_int4(*pack_int4(bank._anchors[(0, 7)])).to(torch.bfloat16) if False else bank._anchors[(0, 7)].to(torch.bfloat16))
    st = bank.stats(); assert st["cache"]["pinned_bytes"] >= slot_bytes
```

Reviewer gate: simplify the last assert to `torch.equal(got, bank._anchors[(0, 7)].to(torch.bfloat16))` — anchors are bf16-exact, no int4 path.

- [ ] **Step 2: Verify fail** — `CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_host_bank.py -q` → module missing.
- [ ] **Step 3: Implement** per Interfaces. No CUDA calls in module import path; `torch.cuda.*` only inside default-arg lambdas behind `device != "cpu"` guards.
- [ ] **Step 4: Green** → 6 passed.
- [ ] **Step 5: Commit** — `"feat: three-tier memory hierarchy: int4 host tier, VRAM LRU, pinned anchors"`

---

### Task 10: Host DDR5 PLE / n-gram embedding offload

**Files:**
- Create: `src/ferd_35b_a3b/ple_offload.py`, `tests/test_ple_offload.py`

**Interfaces:**
- Consumes: `FerdConfig` (`ple_embed_dim`, `ngram_vocab_size_base`, `ngram_size`, budget fields).
- Produces: `ngram_ids(token_ids: LongTensor [B,T], ngram_size: int = 3, vocab: int = 10_000_000) -> LongTensor [B,T]` — rolling polynomial hash of the trailing `ngram_size` window (left-padded at sequence start): `h_t = (h_{t-1} * P + id_t) % vocab` with `P = 1_000_003` after warmup position counting `t >= ngram_size - 1`; positions `t < ngram_size - 1` use the shorter window (still hashed the same way). Deterministic, `0 <= ids < vocab`.
  `class PleHostTable(rows: int, dim: int, dtype=torch.bfloat16, pin_memory: bool = True, budget_gb: float = 24.0)`: **budget guard before allocation** (`rows * dim * itemsize > budget_gb * 2**30` → `ValueError("host-pin budget exceeded: ...")`); `self.embeddings = torch.zeros(rows, dim, dtype=dtype, pin_memory=pin_memory or None)`; `gather(ids [B,T]) -> [B,T,dim]` on host via `self.embeddings[ids]` (O(1) row-index, docstring: PCIe moves only the `[B,T,dim]` activations); `gather_to(ids, device, non_blocking=True) -> device tensor`; `nbytes` property.

- [ ] **Step 1: Write failing `tests/test_ple_offload.py`**

```python
import pytest, torch
from ferd_35b_a3b.ple_offload import PleHostTable, ngram_ids

def test_gather_matches_direct_indexing():
    table = PleHostTable(rows=100, dim=8, pin_memory=False, budget_gb=1.0)
    src = torch.randn(100, 8).to(torch.bfloat16)
    table.embeddings.copy_(src)
    ids = torch.randint(0, 100, (2, 5))
    assert torch.equal(table.gather(ids), src[ids])
    assert table.gather_to(ids, "cpu").shape == (2, 5, 8)

def test_budget_guard_before_alloc():
    with pytest.raises(ValueError, match="host-pin budget exceeded"):
        PleHostTable(rows=10_000_000, dim=2048, dtype=torch.bfloat16, pin_memory=False, budget_gb=1.0)

def test_ngram_ids_range_determinism_shift():
    t = torch.randint(0, 1000, (2, 12), generator=torch.Generator().manual_seed(0))
    a = ngram_ids(t, ngram_size=3, vocab=997)
    b = ngram_ids(t, ngram_size=3, vocab=997)
    assert a.shape == (2, 12) and torch.equal(a, b)
    assert (a >= 0).all() and (a < 997).all()
    assert not torch.equal(a[:, 5:], ngram_ids(t[:, 5:], ngram_size=3, vocab=997)[:, :7])  # causal context matters
```

- [ ] **Step 2: Verify fail** — `CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_ple_offload.py -q` → module missing.
- [ ] **Step 3: Implement** per Interfaces (int64 accumulate, mod each step — never exceeds int64 with vocab ≤ 1e7 and P ≈ 1e6 if reduced every step).
- [ ] **Step 4: Green** → 3 passed.
- [ ] **Step 5: Commit** — `"feat: host-resident PLE n-gram table with O(1) gather and budget guard"`

---

### Task 11: Competence-grounded dual-pole ridge calibration

**Files:**
- Create: `src/ferd_35b_a3b/ridge.py`, `scripts/calibrate.py`, `tests/test_ridge.py`
- Modify: `tests/conftest.py` (append `sys.path.insert(0, str(root / "scripts"))` if not already)

**Interfaces:**
- Consumes: `LuhmannObserverPack`, `LuhmannRouter`, config.
- Produces (`ridge.py`):
  - `ridge_solve(X: [N,H], Y: [N,E], lam: float) -> [H,E]` float32: `G = X.T @ X`; `G += (lam * torch.diagonal(G).sum() / X.shape[1]) * torch.eye(H)`; `A = torch.linalg.solve(G, X.T @ Y)`.
  - `collect_pairs(router, x_batches: Iterable[Tensor [B,T,H]], out_dir: str, competence_alpha: float, calib_tokens: int) -> dict[int, tuple[Tensor, Tensor, Tensor]]` — forward `router.packs[L].clarity(x)` per batch; capture `x_flat [N,H]`, `Y_pos = alpha * softmax(clarity) + (1 - alpha) * onehot(top1(clarity))`? NO — spec blends stock router probs: signature `collect_pairs(router, batch_iter, out_dir, competence_alpha, stock_probs_iter=None)`; when stock probs absent, empirical competence = `softmax(d)`; with stock probs `Y = competence_alpha * stock_probs + (1 - competence_alpha) * softmax(d)`; `Y_pos = Y`, `Y_neg = 1 − Y` (unmarked complement); persist `(X, Y_pos, Y_neg)` per layer under `out_dir` (default `pairs_v2/`) as one `safetensors` file per layer (`layer_{L}.safetensors` keys `X`,`Y_pos`,`Y_neg`); stop after `calib_tokens` tokens.
  - `calibrate(router, pairs: dict[int, tuple], lam: float, out_dir: str, senate_refine_steps: int = 0) -> dict` — per layer `A_pos/A_neg = ridge_solve(...)`, then `pack.a_pos.data = A_pos.T`, `pack.a_neg.data = A_neg.T` (float32); optional `senate_refine_steps` (0..3) gradient steps on `router.senate_loss()` (router in `train()` for the refinement, then back to prior mode); returns report dict: `{"layers": {L: {"n_tokens": N, "lam": lam, "residual_pos": f, "residual_neg": f}}, "total_tokens": N, "wall_seconds": f, "competence_alpha": a}` with `residual = ||X A − Y|| / ||Y||`.
  - `save_observers(router, out_dir) -> None` — `observers.safetensors` (per layer prefix `L{layer}.`: `a_pos`, `a_neg`, `struct_e`, `W_q.weight`, `W_id.weight`, `m`, `rel_mem_base`), `struct_e.pt` (`torch.save` stacked `[40, 64]`), then writes report at `calibration_report.json`.
  - `scripts/calibrate.py` CLI: `--model` (default `Qwen/Qwen4-35B-A3B`), `--calib-tokens` (default 2048, assert range 2048..4096 warns otherwise), `--competence-alpha` (default 0.5), `--lam` (default 1.0), `--pairs-dir` (default `pairs_v2/`), `--out-dir` (default `.`), `--tiny-debug N` (builds `LuhmannRouter(FerdConfig(num_hidden_layers=N...))` from random hidden states — CPU smoke only). Model path: `transformers` AutoModel — GPU only, guarded by `torch.cuda.is_available()` and refuses with clear error under `CUDA_VISIBLE_DEVICES=""`.

- [ ] **Step 1: Write failing `tests/test_ridge.py`**

```python
import json, math, torch, pytest
from pathlib import Path
from ferd_35b_a3b.config import FerdConfig
from ferd_35b_a3b.luhmann import LuhmannRouter
from ferd_35b_a3b.ridge import ridge_solve, collect_pairs, calibrate, save_observers

def test_ridge_solve_recovers_linear_map():
    torch.manual_seed(0)
    H, E, N, lam = 12, 6, 600, 1e-3
    A0 = torch.randn(H, E)
    X = torch.randn(N, H)
    Y = X @ A0 + 0.01 * torch.randn(N, E)
    A = ridge_solve(X, Y, lam)
    assert torch.allclose(X @ A, Y, atol=0.2)
    assert float((A - A0).abs().mean()) < 0.1

def test_ridge_lambda_ridge_penalty_shrinks():
    X = torch.randn(20, 4); Y = torch.randn(20, 3)
    loose = ridge_solve(X, Y, 0.0); tight = ridge_solve(X, Y, 50.0)
    assert (tight.norm() < loose.norm()).item()

def test_collect_pairs_shapes_and_persistence(tiny_cfg, tmp_path):
    router = LuhmannRouter(tiny_cfg); router.eval()
    batches = [torch.randn(2, 4, tiny_cfg.hidden_size) for _ in range(3)]
    pairs = collect_pairs(router, batches, str(tmp_path), competence_alpha=0.5,
                          calib_tokens=8)                       # stops mid-stream at 8 tokens
    for L in range(tiny_cfg.num_hidden_layers):
        X, Yp, Yn = pairs[L]
        assert X.shape == (8, tiny_cfg.hidden_size) and Yp.shape == (8, tiny_cfg.num_experts)
        assert torch.allclose(X @ torch.zeros(1), torch.zeros(8, 1))  # dtype f32 sanity
        assert torch.allclose(Yp + Yn, torch.ones_like(Yp), atol=1e-6)
        assert (tmp_path / f"layer_{L}.safetensors").exists()

def test_calibrate_overwrites_poles_and_reports(tiny_cfg, tmp_path):
    router = LuhmannRouter(tiny_cfg); router.eval()
    torch.manual_seed(2)
    A_true = torch.randn(tiny_cfg.hidden_size, tiny_cfg.num_experts)
    pairs = {L: (X := torch.randn(64, tiny_cfg.hidden_size), X @ A_true, 1 - X @ A_true)
             for L in range(tiny_cfg.num_hidden_layers)}
    before = router.packs[0].a_pos.clone()
    report = calibrate(router, pairs, lam=1.0, out_dir=str(tmp_path))
    assert not torch.equal(router.packs[0].a_pos, before)
    X, Yp, _ = pairs[0]
    assert torch.allclose(X @ router.packs[0].a_pos.T, Yp, atol=0.2)
    assert report["total_tokens"] == 64 * tiny_cfg.num_hidden_layers
    save_observers(router, str(tmp_path))
    from safetensors.torch import load_file
    sd = load_file(tmp_path / "observers.safetensors")
    assert f"L0.a_pos" in sd and f"L0.rel_mem_base" in sd
    assert (tmp_path / "struct_e.pt").exists()
```

- [ ] **Step 2: Verify fail** — `CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_ridge.py -q` → module missing.
- [ ] **Step 3: Implement** `ridge.py` + `scripts/calibrate.py` per Interfaces.
- [ ] **Step 4: Green** → 4 passed.
- [ ] **Step 5: Commit** — `"feat: closed-form dual-pole ridge calibration with pairs cache and reports"`

---

### Task 12: Atomic per-arm eval ladder (`scripts/run_eval_arm.py`)

**Files:**
- Create: `scripts/run_eval_arm.py`, `tests/test_run_eval_arm.py`
- Modify: `tests/conftest.py` (append `sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))` — if added in Task 11, verify only)

**Interfaces:**
- Consumes: package modules; `subprocess` fan-out.
- Produces (`scripts/run_eval_arm.py`, importable: `import run_eval_arm`):
  - `ARMS: dict[str, dict]` exactly the five keys `stock_top8`, `luhmann_v4_committee40`, `luhmann_v4_silent_gate`, `luhmann_first_order`, `random8`, values = config-override dicts: `stock_top8` → `{"stock_router": True}`; `luhmann_v4_committee40` → `{}` (defaults, `local_candidates=40`); `luhmann_v4_silent_gate` → `{"resonance_threshold": 0.05}`; `luhmann_first_order` → `{"local_candidates": 8}` (committee collapses to first-order top-k); `random8` → `{"expert_selection": "random"}`.
  - `check_verdict(metrics: dict) -> list[str]` — thresholds `ppl <= 1.08 * stock_ppl`, `h_mean >= 0.85`, `stance_cos <= 0.30`, `peak_mib <= 20480`; **missing key → append `"<key> missing"`** (fails closed); empty list = pass.
  - `write_atomic(path: str, obj: dict) -> None` — `json.dump` to `path + ".tmp"`, `flush + os.fsync`, `os.replace(tmp, path)`.
  - `parse_nvidia_smi_used_mib(stdout: str) -> list[int]`; `main(argv=None) -> int`: args `--arm` (required, from `ARMS`; special `all` → spawn one subprocess per arm via `subprocess.run([sys.executable, __file__, "--arm", a, ...], env=os.environ)` and aggregate), `--model` (default `Qwen/Qwen4-35B-A3B`), `--out-dir` (default `results/`), `--calib-tokens`, `--gpu-max-used-mib` (default 3000), `--host-pin-budget-gb` (default 16), `--verdict`, `--dry-run-tiny N` (CPU arm smoke: random-state `LuhmannRouter`, `N` tokens, computes `ppl` from uniform-ish synthetic loss, writes `results/<arm>.json` atomically with metrics `{arm, ppl, stock_ppl, h_mean, stance_cos, peak_mib, tok_s}`). Real-GPU path guarded: refuses when `torch.cuda.is_available()` is False unless `--dry-run-tiny`, and enforces `--gpu-max-used-mib` via `nvidia-smi` parse **before** loading (abort with exit 2 + "GPU busy or absent").
- Tests import `run_eval_arm` via conftest scripts path.

- [ ] **Step 1: Write failing `tests/test_run_eval_arm.py`**

```python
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
```

- [ ] **Step 2: Verify fail** — `CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_run_eval_arm.py -q` → `ModuleNotFoundError: run_eval_arm`.
- [ ] **Step 3: Implement** per Interfaces. `--arm all` subprocess fan-out must pass the parent's `CUDA_VISIBLE_DEVICES` env through untouched.
- [ ] **Step 4: Green** → 5 passed.
- [ ] **Step 5: Commit** — `"feat: atomic per-arm eval ladder with verdict gate and GPU/host guards"`

---

### Task 13: Streaming interactive CLI (`scripts/chat.py`)

**Files:**
- Create: `scripts/chat.py`, `tests/test_chat.py`

**Interfaces:**
- Consumes: `FerdConfig`, `LuhmannRouter`, `ExpertBank`, `PleHostTable`.
- Produces (`scripts/chat.py`, importable): `class StreamingStats` — `start()`, `tick(n_tokens=1)` (monotonic clock), `tok_s() -> float` (tokens since start / elapsed; 0.0 before first tick), `n_tokens`; `build_argparser() -> argparse.ArgumentParser` (args: `--model` default `Qwen/Qwen4-35B-A3B`, `--stock` store_true, `--no-thinking` store_true, `--resonance-threshold` float default None → cfg, `--vram-budget` default `"auto"`, `--prompt` str, `--dry-run` store_true, `--max-new-tokens` int default 32); `format_status(stats, router_stats, cache_stats) -> str` — one line `tok/s=%.1f silence_skip_rate=%.2f vram_cache_hit_rate=%.2f`; `main(argv=None) -> int` — `--dry-run --prompt TEXT`: CPU deterministic stream (24 tokens derived from `hash(text)`, printed streaming via `StreamingStats`, then status line; exit 0); real path: `--stock` → `FerdConfig.set_stock_router(True)`, else full Luhmann with `ExpertBank` + `PleHostTable` wiring; requires CUDA + transformers, aborts with clear message otherwise.

- [ ] **Step 1: Write failing `tests/test_chat.py`**

```python
import subprocess, sys, pathlib
import chat

SCRIPT = str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "chat.py")

def test_argparser_flags():
    ap = chat.build_argparser()
    a = ap.parse_args(["--stock", "--no-thinking", "--resonance-threshold", "0.05",
                       "--vram-budget", "auto"])
    assert a.stock and not a.thinking if hasattr(a, "thinking") else a.no_thinking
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
```

- [ ] **Step 2: Verify fail** — `CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_chat.py -q` → `ModuleNotFoundError: chat`.
- [ ] **Step 3: Implement** per Interfaces (`--no-thinking` dest: `no_thinking`).
- [ ] **Step 4: Green** → 4 passed.
- [ ] **Step 5: Commit** — `"feat: streaming chat CLI with tok/s, silence and cache hit telemetry"`

---

### Task 14: End-to-end determinism, exports, README

**Files:**
- Create: `tests/test_e2e.py`, `README.md`
- Modify: `src/ferd_35b_a3b/__init__.py` (full exports: `FerdConfig`, `DEFAULT_MODEL_ID`, `LuhmannObserverPack`, `LuhmannRouter`, `CompetenceSenate`, `ExpertBank`, `PleHostTable`)

**Interfaces:**
- Consumes: everything.
- Produces: README (architecture summary, three-tier memory table with 240 MiB anchors / 15.3 GiB pinned / PLE host math, quickstart `make install / make test / calibrate / chat / run_eval_arm --arm all`, GPU-free testing note); e2e guarantees.

- [ ] **Step 1: Write failing `tests/test_e2e.py`**

```python
import torch
import ferd_35b_a3b as pkg
from ferd_35b_a3b import FerdConfig, LuhmannRouter

def full_chain(cfg, seed):
    torch.manual_seed(seed)
    router = LuhmannRouter(cfg); router.eval()
    x = torch.randn(1, 6, cfg.hidden_size)
    stock = torch.softmax(torch.randn(1, 6, cfg.num_experts), -1)
    hist = torch.zeros(1, 6, cfg.num_experts)
    irr = None; outs = []
    for L in range(cfg.num_hidden_layers):
        route = router.forward_layer(L, x, stock_probs=stock, irritation_in=irr,
                                     history_mask=hist)
        outs.append((route.weights, route.expert_idx)); irr = route.irritation.mean()
    return router, outs

def test_exports_complete():
    for name in ("FerdConfig", "DEFAULT_MODEL_ID", "LuhmannObserverPack", "LuhmannRouter",
                 "CompetenceSenate", "ExpertBank", "PleHostTable"):
        assert hasattr(pkg, name)

def test_reset_session_bitwise_replay():
    cfg = FerdConfig(num_hidden_layers=4, num_experts=16, hidden_size=32,
                     moe_intermediate_size=8, rank_identity=8, observer_dim=8,
                     local_candidates=8, top_k=4, resonance_threshold=0.02)
    r1, o1 = full_chain(cfg, 7)
    assert r1.stats()["silence_skips"] >= 0
    r1.reset_session()
    r2, o2 = full_chain(cfg, 7)          # fresh pack init, same seed
    assert torch.equal(o1[3][1], o2[3][1]) and torch.allclose(o1[3][0], o2[3][0], atol=0)

def test_inference_has_zero_senate_and_training_flag_only():
    cfg = FerdConfig(num_hidden_layers=4, num_experts=16, hidden_size=32,
                     moe_intermediate_size=8, rank_identity=8, observer_dim=8,
                     local_candidates=8, top_k=4)
    router = LuhmannRouter(cfg); router.eval()
    x = torch.randn(1, 3, cfg.hidden_size)
    for L in range(cfg.num_hidden_layers): router.forward_layer(L, x)
    assert router.senate_loss() is None
    router.train()
    for L in range(cfg.num_hidden_layers): router.forward_layer(L, x)
    assert router.senate_loss() is not None

def test_no_cuda_anywhere_in_test_process():
    assert not torch.cuda.is_available()
```

- [ ] **Step 2: Verify fail** — `CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_e2e.py -q` → export/name errors.
- [ ] **Step 3: Implement** exports + README. Fix any interface drift found by the e2e (fixes go to owning modules, not the test).
- [ ] **Step 4: Full suite green** — `CUDA_VISIBLE_DEVICES="" python -m pytest -q` → all tests pass; then `make smoke` exits 0 (prints dry-run stream + status line).
- [ ] **Step 5: Commit** — `"docs+test: end-to-end determinism replay, package exports, README"`

---

## Completion Gate (controller)

`CUDA_VISIBLE_DEVICES="" python -m pytest -q` → 100% pass; `make smoke` → exit 0; every task has an independent task review with spec ✅ and quality approved (or cap-parked rulings in the ledger); final whole-branch review clean.
