# FERD 35B-A3B — V4 Second-Order Committee Routing (`ferd-35b-a3b`) — Locked Spec

Target backbone: `Qwen/Qwen4-35B-A3B` (config.json verified 2026-12-04, transformers `qwen4_moe`).
Repository: `C:\Users\fredn\Documents\GitHub\ferd-35b-a3b` (clean, initial commit).
Naming ruling: project `ferd-35b-a3b`, Python package `src/ferd_35b_a3b/` (user directive 2026-12-04: "the name should be ferd 35b a3b").

## Hardware & Execution Constraints (binding)

- Do NOT touch or allocate the RTX 3090 GPU during scaffolding or testing. All `pytest` runs and CLI smoke checks use `CUDA_VISIBLE_DEVICES=""`.
- Every task follows strict TDD: failing CPU unit test → implement → verify green. Small atomic commits. Zero legacy shims.

## 1. Config-driven backbone (`src/ferd_35b_a3b/config.py`)

- Read architecture dimensions dynamically from `model.config` (default `Qwen/Qwen4-35B-A3B`). Verified constants (verbatim from HF config.json):
  `num_hidden_layers=40`, `num_experts=256`, `num_experts_per_tok=8`, `hidden_size=2048`,
  `moe_intermediate_size=512`, `shared_expert_intermediate_size=512`, `vocab_size=248320`,
  `max_position_embeddings=1048576`, `full_attention_interval=4` (3:1 Gated DeltaNet : Qwen Sparse Attention),
  `indexer_n_heads=4` (index heads), `indexer_compress_ratio=4`, `indexer_budget=2048` tokens = **512 compressed blocks**,
  `ple_embed_dim=2048`, `ngram_vocab_size_base=10_000_000`, `ngram_size=3`, `dtype=bfloat16`, hidden layout `10 × (3 × GDN→MoE → 1 × QSA→MoE)`.
- Keep `top_k = 8` natively; provide `set_stock_router(True)` for bit-exact stock baseline comparison.

## 2. V4 Complete Luhmannian Observation Core (`src/ferd_35b_a3b/luhmann.py`)

- **Two-sided form of distinction** (`a_pos` marked vs `a_neg` unmarked, ~182 MB total across 40 layers): per expert `a_pos [E,H]`, `a_neg [E,H]`, fixed L2-unit identity embedding `m [E,64]`, structural signature `struct_e [E,64]` (never materialize `[E,64,H]`). Distinction clarity: `d_e = ⟨s_pos W_q, u_e⟩ − β_neg · ⟨s_neg W_q, u_e⟩`.
- **Selective resonance / operational silence** (`--resonance-threshold τ_silence`, default `0.0` = lossless baseline, configurable >0): when a token's max distinction clarity across all 256 experts < τ_silence, skip routed expert dispatch for that layer (0 routed experts over PCIe; shared expert only).
- **Stage A (intra-layer competence screening):** subtract popularity prior (streaming `ema_win`), add active autopoietic alliance affinity, subtract causal token fatigue `F_t = alpha_f * decayed_cumsum(mask1, gamma_tok)` (chunk cap 1024); shortlist layer L's **Top-40 local candidates** (`--local-candidates`, default 40).
- **Stage B1 (intra-layer [40×40] peer election + top-8):** second-order mutual observation among the 40 local candidates, `L0_local = q_c · keys_cᵀ / √d_attn`. Elect layer L's **Competence Representative `s_rep(L)`** by highest peer-voted endorsement (`L0_local.mean(dim=-2)`); greedy stance-repulsion inside the 40-candidate committee selects layer L's **top-8** experts (weights renormalized to match stock top-8 active energy).
- **Stage B2 (training-only 40-member cross-layer Competence Senate):** active only when `self.training == True`; gathers the 40 peer-elected layer representatives (1 per layer) into a [40×40] senate (`Q = S_40 · W_q`, `K = [S_40 ‖ E_40] · W_k`); cross-layer specialization loss penalizes duplicate capability overlap `cos(s_rep(L), s_rep(L'))` across depth bands (0..9 syntactic/structural, 10..27 semantic/factual, 28..39 reasoning/synthesis); bakes cross-layer specialization into `a_pos/a_neg` with **zero cross-layer blocking at inference**.
- **Full two-timescale autopoietic closure** (`rel_mem_base` + `rel_mem_session`, ~10 MB across 40 layers): active co-observation relational memory `rel_mem [256,256]` (never left zeroed); `rel_mem ← γ · rel_mem + η · outer(votes_t, votes_t)` so past selections reshape future distinctions. `rel_mem_base` persisted in `observers.safetensors`; layer `rel_mem_session` on top during live chats/long contexts; `model.reset_session()` restores `rel_mem = rel_mem_base.clone()` for bitwise benchmark determinism.
- **Cross-layer irritation coupling** (`--irritation-coupling`, default True): layer L's scalar committee-entropy irritation `I_L` passes to L+1, scaling stance-repulsion `λ_r(L+1) = λ_r · (1 + β_irr · I_L)` (1 scalar, zero sync cost).

## 3. Hybrid-precision three-tier consumer memory hierarchy (`host_bank.py` + `ple_offload.py`)

- **Permanent bf16 layer competence anchors (~240 MiB VRAM):** 1 anchor expert per layer × 40 layers × ~6.0 MiB bf16; pinned in VRAM, never evicted by LRU, zero int4 quantization error, zero PCIe transfer.
- **VRAM LRU hot-expert cache (`--vram-budget auto`, 8 GB / 16 GB RX 9070 / 24 GB RTX 3090):** query `torch.cuda.mem_get_info()` reserving `--vram-reserve-mib 1536`; per-layer LRU bf16 cache + 2-slot async prefetch buffer (`non_blocking=True`, high-priority stream overlapped with GDN/QSA attention). `core_q8`, shared experts, and all 40×256 dual-pole observers stay resident.
- **Pinned DDR5 expert tier (~15.3 GiB cold int4 experts):** fits 100% inside the safe Windows host-pin budget (≤ 24 GiB hard cap), eliminating unpinned page-thrashing.
- **Host DDR5 PLE / n-gram offload (`ple_offload.py`):** Qwen 4's 20B n-gram/PLE lookup table lives in host DDR5 (O(1) token-ID gather on CPU; only `[B, T, 2048]` embeddings transferred per step — saves ~20+ GB VRAM).

## 4. < 30 s competence-grounded dual-pole ridge calibration (`src/ferd_35b_a3b/ridge.py`)

Single forward pass over `--calib-tokens` (2048..4096), caching `(X, Y_pos, Y_neg)` per layer under `pairs_v2/`, blending stock `router_probs` with empirical per-expert competence via `--competence-alpha`; closed-form float32 GPU ridge: `G = XᵀX + λ·tr(G)/d·I`, `A_pos = solve(G, XᵀY_pos)`, `A_neg = solve(G, XᵀY_neg)`; optional short Cross-Layer Senate refinement pass; saves `observers.safetensors`, `struct_e.pt`, `calibration_report.json`.

## 5. Atomic per-arm eval ladder & interactive CLI (`scripts/run_eval_arm.py` + `scripts/chat.py`)

- `run_eval_arm.py`: one ablation per subprocess — arms `stock_top8`, `luhmann_v4_committee40`, `luhmann_v4_silent_gate`, `luhmann_first_order`, `random8`; atomic `.tmp` + `os.replace` writes; `--gpu-max-used-mib 3000` free-card guard; `--host-pin-budget-gb 16` safe Windows cap; `--verdict` offline gate: `ppl <= 1.08 × stock`, `h_mean >= 0.85`, `stance_cos <= 0.30`, `peak_MiB <= 20480`.
- `chat.py`: streaming chat (`--stock`, `--no-thinking`, `--resonance-threshold`, `--vram-budget auto`) with live `tok/s`, `silence_skip_rate`, `vram_cache_hit_rate`.
- Full CPU test suite `pytest -q` passes 100% before reporting completion.
