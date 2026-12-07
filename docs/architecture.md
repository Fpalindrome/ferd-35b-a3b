# Architecture — ferd-35b-a3b

`ferd-35b-a3b` replaces the learned top-k gate of `Qwen/Qwen4-35b-A3B`
(40 MoE layers × 256 experts, top-8, hidden 2048, moe_intermediate 512)
with **Second-Order Committee Routing** — a V4 Luhmannian committee router:
frozen-trunk
observational observers per layer elect experts through a two-stage
attention/electorality pipeline, calibrated offline against stock routing,
optionally co-adapted to its own routing with rank-4 LoRA. Everything runs
on one 24 GiB RTX 3090 with 64 GiB RAM.

## Data flow

```mermaid
flowchart LR
  corpus[calib corpus text] -->|collect-v9| pairs[pairs_v4/: X, Y_neg, Y_pos per layer, 16384 tok/layer]
  pairs -->|closed-form ridge| obs[checkpoints/observers.safetensors poles + tunings]
  obs -->|CE refine, rotating windows| obs
  obs -->|load_observers| router[LuhmannRouter]
  router --> run_eval[scripts/run_eval_arm.py --bench ppl --verdict]
  router --> chat[scripts/chat.py REPL]
  corpus -->|train_coadapt, routing fixed| lora[results/coadapt_step50/100/150.safetensors]
  lora -->|bench_real --coadapt| run_eval
  ckpt[(HF snapshot: 128 ngram shards + 974 weight tensors)] -->|ple_stream gather| router
  ckpt -->|accelerate device_map: gpu/cpu/disk| run_eval
```

## Routing pipeline (per MoE layer, per token)

The arm hooks (`bench_real.install_*`) replace `mlp.gate`'s output with the
committee's `[B, T, k]` route; `mlp.experts` is patched by `lora.attach`
when co-adapted weights are present.

1. **clarity** — `LuhmannObserverPack.clarity(x)`: normalized attention of
   the layer input onto learned pole pairs (`a_pos`, `a_neg`, 256×2048
   fp32 per layer) → per-expert evidence logits `d`.
2. **stage A scores** — `stage_a_scores(d)`:
   `d` plus `eta_affinity · softmax(d) @ rel_mem` (alliance memory, `[E,E]`)
   plus `ema_win` occupancy prior; `tau_percentile` prunes candidacy.
   Buffers are updated **functionally** (never in-place — in-place writes
   broke the autograd version contract under co-adaptation, see
   `tests/test_rel_mem.py`).
3. **silence gate** — votes below `tau_silence` go silent (and zero-weight
   slots skip expert GEMM/LoRA in `lora.py`); `vote_temperature` sets
   final weight entropy, decoupled from `selection_temperature` in V5.
   `luhmann_v4_silent_gate` runs the full Stage A + B1 committee with
   `resonance_threshold = tau_silence`.
4. **stage B election** — V4 runs greedy `maxcos` repulsion over the
   precomputed `[E, E]` pole Gram (`G_c [B, T, C, C]`, eliminating the
   160 MiB/layer `[B, T, C, H]` copy). V5 (`autopoietic_mode=True`) adds
   compact `d_s = 64` token-conditioned double-contingency eigen-deliberation,
   Gram-Schmidt blind-spot residual OMP (with optional early halting),
   sequence-scoped causal `R_fast` covariance memory (bit-exact prefill ==
   decode and train == eval), and on-device `[B, T]` causal irritation
   coupling (`~185 MiB` total router footprint vs `~1,652 MiB` for V4).
5. **expert execution** — sparse loop over hit experts; with LoRA: per-expert
   `delta = scale · ((x @ Aᵀ) @ Bᵀ)` added to `F.linear` on the *elected*
   subset only (never a dense `[E, T, H]` materialization).

`reset_session()` restores `rel_mem` from `rel_mem_base` bitwise and zeroes
counters — every eval arm and every chat session starts deterministic.

## Modules

| Path | Responsibility |
| --- | --- |
| `src/.../config.py` | `FerdConfig`: locked model dims + V4/V5 router params (`resonance_threshold`, `vote_temperature`, `selection_temperature`, `eta_affinity`, `gamma_rel`, `eta_rel`, `ema_win_decay`, `autopoietic_mode`, `fast_memory_mode`, `blind_spot_omp`, `per_token_irritation`, `eigen_deliberation_steps`). |
| `src/.../luhmann.py` | `LuhmannObserverPack` (clarity, stage A, `rel_mem`/`ema_win` buffers, `observe_update`, `update_ema_win`, `reset_session`), `LuhmannRouter`, `ElectResult`, stage-B senate election. |
| `src/.../ridge.py` | Calibration: `collect_pairs` (X, Y_neg, Y_pos streams per layer), closed-form `ridge_solve` (centered-probability decision targets), decision-CE refine over **rotating windows**, `_topk_overlap` (the honest `decision_overlap` metric), `_calibrate_tunings`, `save_observers` / `load_observers(path, router)`. |
| `src/.../ple_stream.py` | `ShardedTable` + `StreamingNGramEmbedding`: serve the 160,003,584×128 bf16 n-gram table by row-gather across 128 safetensors shards (`bisect` bounds as plain Python lists, `ExitStack` open/close per call — Windows mmap would commit whole shards). Bypasses the `Concatenate` weight converter that otherwise fuses a 38.1 GiB table into the load. |
| `src/.../ple_offload.py` | Host-DRAM placement policy for the PLE table in eval/chat (`--ple-host-table`), guarded by the pin-budget cap. |
| `src/.../host_bank.py` | `ExpertBank` tiered expert residence: VRAM LRU hot tier, int4 pinned host cold tier, page-lock hard-cap enforcement (refuse-without-allocating). |
| `src/.../lora.py` | `ExpertLoRA` (rank-4/α-8 packed A/B over `gate_proj/up_proj/down_proj` of all 40 MoE layers, 230.7 M params), `attach` (patches `_old_forward` under accelerate hooks), `save_coadapt`/`load_coadapt`, `cosine_scale`, `chunked_ce` (chunked cross-entropy over 248,320-wide logits; `chunks=8` on 24 GiB). |
| `scripts/calibrate.py` | Two-stage GPU calibration (collect → solve → refine), `_stream_ngram_table` wiring, `_load_model` shared by all real scripts. |
| `scripts/bench_real.py` | Arm installation (hooks, tunings via `apply_tunings/load_tunings`), ppl/entropy/stance metrics, `--coadapt` load path. |
| `scripts/run_eval_arm.py` | Single-arm runner: `--bench ppl`, `--verdict` gate (ppl ≤ 1.08×stock, h_mean ≥ 0.85, stance_cos ≤ 0.30), refuses without a suitable GPU (`--gpu-max-used-mib`). |
| `scripts/train_coadapt.py` | D2 co-adaptation loop (see below). |
| `scripts/chat.py` | Chat REPL over the stock or routed model. |

## Calibration economics (why D2 exists)

Closed-form observers reach decision_overlap **0.809** vs stock at 16,384
collected tokens/layer (heldout 0.78–0.79; token count is the binding
resource: 99 % of X variance sits in ~849 of 2048 dims). Economics of that
gap: ~2.5 of 8 elected experts are wrong per token, mis-elect mass ≈ 0.0226
of ≈ 0.105 dispatch → ≈ 3.69 excess nats/token vs a ≈ 0.077 nats ppl budget;
a ppl gate needs ov ≳ 0.99, which is mutually exclusive with Luhmann
electorality. Option **D2** therefore keeps committee40 routing fixed and
co-adapts the *experts* to it instead of chasing the gate.

## Co-adaptation run (D2)

`scripts/train_coadapt.py` — arm `luhmann_v4_committee40`, trunk frozen,
LoRA + observer poles co-trained (`lr_lora 1e-4`, `lr_obs 5e-6`, cosine,
no aux loss, `seq_len 512`, `grad_accum 8`, checkpoints every 50 steps).
Measured memory path on the 3090:

- `USE_HUB_KERNELS=NO` (hub `fla` kernels JIT-fail on Windows).
- n-gram table streamed (`ple_stream`), never fused.
- `model.train()` + `activation_checkpointing_enable(use_reentrant=True)` +
  `enable_input_require_grads()` — non-reentrant checkpointing pins
  offloaded weights (~1.5 GiB/layer; forward died at 69 GiB).
- placement `--gpu-budget 6 --ram-budget 48` (rest to `offload/` disk),
  memory fraction 0.95, per-micro `empty_cache`,
  `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6`.
- steady state: peak 19,925 MiB, ~8.6–9.3 min/step, ~23 h for 150 steps.

### Evaluation protocol after co-adaptation

The calibration corpus (*The Time Machine*) is the LoRA training set, so
the original ladder window (its first 2044 tokens) is in-sample for any
adapted arm — the 8.35 it produces is memorization, not quality. Holdout
ladders therefore score the opening 2044 tokens of a second corpus
(*Frankenstein*, `data/holdout_corpus.txt`); results live in
`results/holdout/*.json`. Caveats recorded with the numbers:

- The holdout anchor is in the *base model's* pretraining (stock ppl
  1.478), making the 1.08× ratio gate strict; arm-vs-arm gaps on the
  same window are the interpretable signal.
- `stock_ppl` in a `--coadapt` run is now measured with `ExpertLoRA.detach()`
  active during the stock observe pass, so `stock_ppl` always reflects the
  untouched base trunk.
- Train/eval regime parity: `forward_layer` previously wrote `rel_mem`/
  `ema_win` in both train and eval modes (creating drift when `ema_win`
  accumulated across 1,200 training micro-batches vs 4 eval chunks). V4
  co-adaptation now pins `session_memory = False` in both `train_coadapt.py`
  and `bench_real.py --coadapt` (with `reset_session(reset_ema=True)`),
  while V5 (`autopoietic_mode=True`) uses functional sequence-scoped causal
  `FastMemoryState` that is bit-identical between train and eval and between
  parallel prefill and single-token decode.

Measured (holdout): committee40 85.54 → +LoRA step100 6.63 → step150
**5.01**; silent_gate + step150 5.59; stock 1.478. Routing gates hold
after adaptation (h_mean ≥ 0.92, stance_cos ≤ 0.018).

## Public API

```python
import ferd_35b_a3b as ferd

ferd.DEFAULT_MODEL_ID            # "Qwen/Qwen4-35B-A3B"
cfg = ferd.FerdConfig.from_pretrained()
router = ferd.LuhmannRouter(cfg)          # + LuhmannObserverPack, CompetenceSenate
bank = ferd.ExpertBank(cfg, device="cuda")
ple = ferd.PleHostTable(cfg.ngram_vocab_size_base, cfg.ple_embed_dim, ...)

route = router.forward_layer(L, x, stock_probs=probs, irritation_in=prev,
                             history_mask=won)
router.senate_loss()     # training mode only; None at inference
router.reset_session()   # rel_mem -> rel_mem_base bitwise, counters zeroed
```

Expert bank tiers (binary units): one routed expert is 3 × 2048 × 512 =
3.15 M elements (6.0 MiB bf16, 1.5 MiB int4); layer competence anchors are
LRU-pinned bf16 (40 × 6.0 MiB), hot experts bf16 LRU in VRAM, cold experts
int4 + per-row scales in page-locked DDR5 (0.375 GiB/layer → 15.0 GiB for
all 40). Page-lock budgets are enforced, not advisory: the bank sizes the
sum of host tiers against `min(host_pin_budget_gb, host_pin_hard_cap_gb)`
(24 GiB Windows cap) and refuses a tier that would breach it — at stock
shape the 38.1 GiB n-gram PLE table therefore exits 2 rather than pinning.
The real memory path on this box supersedes pinning for eval and training:
ngram shards are streamed (`ple_stream.py`) and the trunk tiered by
accelerate — see the D2 section above.

## Determinism

`reset_session()` restores the alliance memory bitwise: every pack's
`rel_mem` returns byte-for-byte to its base prior `rel_mem_base` (set at
construction, persisted by `save_observers`, never written by calibration)
and the silence counters restart. It is **not** a replay switch — the
`ema_win` win-rate prior and the fitted poles survive the boundary on
purpose, so the pass after a reset routes differently.

Replay determinism is fresh construction at the same seed: a router built
after `torch.manual_seed(s)` over identical inputs reproduces expert ids
and mixing weights exactly, layer for layer — what a benchmark arm gets
from a re-run. The dry-run chat stream is seeded from `sha256(prompt)`,
so `make smoke` is stable across processes.

## Conventions

- Tests: CPU-only (`conftest.py` pins `CUDA_VISIBLE_DEVICES=-1` and
  `HF_HUB_OFFLINE=1`), tiny dims, no network; 194 tests.
- Real scripts exit 2 rather than degrade silently (no CUDA, oversize
  pins, missing metrics — verdicts fail closed).
- Eval arms report ppl, `h_mean`, `stance_cos`, tok/s and a verdict table;
  `reset_session()` between arms keeps comparisons paired.
