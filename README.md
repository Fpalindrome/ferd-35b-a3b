# ferd-35b-a3b

V4 Luhmannian MoE router (HGL-PPV) for **`Qwen/Qwen4-35B-A3B`**. Every MoE
layer carries an *observer* that marks and unmarks its 256 experts, screens a
Top-40 committee, and elects the top-8 it dispatches — while the model weights
themselves live on host DDR5 in a hybrid-precision hierarchy that fits a 24 GB
consumer card. A bit-exact switch back to the native top-8 router keeps the
ablation ladder honest.

Backbone constants are read from the HF config (`FerdConfig.from_pretrained`,
falling back to the locked 40-layer / 256-expert / 2048-hidden defaults):
`top_k = 8`, `moe_intermediate_size = 512`, 3:1 Gated DeltaNet : Qwen Sparse
Attention, `ngram_vocab_size_base = 10_000_000`, `ple_embed_dim = 2048`,
dtype `bfloat16`.

## Docs

- [docs/architecture.md](docs/architecture.md) — routing pipeline, module
  map, calibration economics, D2 co-adaptation memory path, conventions.
- [spec](docs/superpowers/specs/2026-12-04-ferd-35b-a3b-v4-luhmann-moe-spec.md)
  and [plan](docs/superpowers/plans/2026-12-04-ferd-35b-a3b-v4-luhmann-moe.md)
  — the V4 design as specified and executed (14 tasks).

## What is in the box

| Module | Role |
| --- | --- |
| `config.py` | Single source of truth for dims, router hyperparameters and memory budgets (stdlib only, so CLIs build a config without torch). |
| `luhmann.py` | `LuhmannObserverPack` (dual poles `a_pos`/`a_neg`, clarity `d_e = ⟨s_pos W_q, u_e⟩ − β_neg·⟨s_neg W_q, u_e⟩`, resonance gate / operational silence, Stage A competence screen, Stage B1 peer election with stance repulsion, two-timescale `rel_mem`), `LuhmannRouter` (per-layer routing, irritation coupling, `reset_session`, stock-router parity), `CompetenceSenate` (training-only cross-band specialization loss). |
| `host_bank.py` | `ExpertBank`: bf16 layer anchors → VRAM LRU hot tier → pinned int4 host tier, all budget-guarded before allocation. |
| `ple_offload.py` | `PleHostTable` + `ngram_ids`: the n-gram/PLE embedding table in host DRAM, opt-in through `chat.py --ple-host-table`; only gathered `[B, T, 2048]` blocks cross PCIe. |
| `ridge.py` | Closed-form dual-pole ridge calibration (`collect_pairs` → `calibrate` → `save_observers` / `load_observers`), float32 throughout. |
| `scripts/calibrate.py` | Calibration CLI: one corpus pass caches `(X, Y_pos, Y_neg)` per layer, then one `[H, H]` solve per pole. |
| `scripts/run_eval_arm.py` | Atomic per-arm eval ladder with the offline verdict gate and GPU/host guards. |
| `scripts/chat.py` | Streaming chat REPL with live `tok/s`, silence and cache telemetry. |

## Install

```bash
make install            # python -m pip install -e ".[hf]"
```

Python ≥ 3.11. `torch` + `safetensors` are required; `transformers` (the
`[hf]` extra) is only needed on the real model paths — the CPU smokes and the
whole test suite run without ever loading a checkpoint.

## Test (no GPU, no network)

```bash
make test               # CUDA_VISIBLE_DEVICES="" python -m pytest -q
```

The suite is GPU-free by construction: `tests/conftest.py` pins
`CUDA_VISIBLE_DEVICES=-1` before torch is imported (an *empty* value is ignored
by the CUDA runtime on Windows, so it is not enough on its own), and
`tests/test_e2e.py` asserts `not torch.cuda.is_available()` in the test
process. VRAM probes are injected lambdas; `ExpertBank` refuses to call
`torch.cuda.mem_get_info` on the CPU path.

## Quickstart

```bash
# 1. Calibrate the dual poles: one corpus pass caching (X, stock probs) per
#    layer, then a closed-form solve per pole. On the real checkpoint the
#    corpus pass is tens of minutes; the solve is seconds.
python scripts/calibrate.py --corpus-file corpus.txt --calib-tokens 16384 \
    --competence-alpha 1.0 --lam 1.0 --pairs-dir pairs_v4/ --out-dir checkpoints/ \
    --trust-remote-code

# 2. Evaluate the arms and apply the verdict gate.
python scripts/run_eval_arm.py --arm stock_top8 --out-dir results/ \
    --bench-runner "python bench.py --arm {arm}" --ctx-len 32768 --verdict
python scripts/run_eval_arm.py --arm all --out-dir results/ \
    --bench-runner "python bench.py --arm {arm}" --ctx-len 32768 --verdict

# 3. Chat. checkpoints/observers.safetensors is picked up automatically.
python scripts/chat.py --vram-budget auto --trust-remote-code
```

`--trust-remote-code` (calibrate + chat) loads the checkpoint's own tokenizer
implementation; Qwen4-35B-A3B ships its tokenizer as remote code (`tiktoken`
must be installed), so the flag is required for it.

`calibrate.py` writes `checkpoints/observers.safetensors` (every layer's
poles, signatures, `W_q`/`W_id`, margin `m` and `rel_mem_base`),
`struct_e.pt`, `calibration_tunings.json` (silence threshold and vote
temperature for the gate) and `calibration_report.json`. The report's
honest number is `decision_overlap`: mean top-k set overlap between the
clarity ranking and the stock router's actual choices. Residuals alone lie
— a 0.15 residual once hid a ranking that agreed on only 2 of 8 experts.
Expect `decision_overlap` >= 0.9 before an arm can pass the verdict gate,
and raise `--calib-tokens` first if it does not: at N = hidden_size the
ridge is underdetermined (measured held-out overlap ~0.7 at N = 2048 for
H = 2048, improving ~+0.02 per doubling of N). The stock gate is exactly
linear in the captured hidden state, so this is an estimation limit, not a
modeling one. `--senate-refine-steps 200 --solve-only` re-runs decision
cross-entropy refinement over cached pairs without re-walking the corpus.
`chat.py` loads that file when the
`checkpoints/` directory exists (override with `--observers PATH`); without it
the router runs uncalibrated and `/status` says so.

Checkpoints bigger than VRAM + host RAM still calibrate: `--load auto`
(the default) spreads them over GPU, RAM and a disk offload folder
(`--offload-dir`, ceilings `--gpu-budget` / `--ram-budget` GiB); `--load bf16`
keeps the old full-GPU-resident load for boxes with a card that fits it.

CPU-only smokes, in case you have no GPU or no download:

```bash
python scripts/calibrate.py   --tiny-debug 4  --out-dir tmp/          # calibration plumbing
python scripts/run_eval_arm.py --arm all --dry-run-tiny 64 --verdict  # all five arms, route→metrics→gate
python scripts/chat.py        --dry-run --prompt hello               # make smoke
```

## Ablation arms

`--arm` takes one of these, or `all` (one subprocess per arm, parent
environment untouched):

| Arm | Override | Isolates |
| --- | --- | --- |
| `stock_top8` | `stock_router = True` | Bit-exact native top-8 routing; no gate, screen, election or memory writes. |
| `luhmann_v4_committee40` | defaults | The full V4 stack: Top-40 committee, peer election, repulsion, alliance memory. |
| `luhmann_v4_silent_gate` | `resonance_threshold = 0.05` | Selective resonance: tokens under the clarity threshold dispatch no routed experts. |
| `luhmann_first_order` | `local_candidates = 8` | Second-order peer election vs. a first-order screen. |
| `random8` | `expert_selection = "random"` | Random 8-of-256 dispatch with the observers still scoring — separates routing quality from observer activity. |

`expert_selection` is not a `FerdConfig` field: `_apply_overrides` returns keys
that are not config fields, and the bench runner / chat harness uses it to pick
the dispatch backend.

Metrics land in `results/<arm>.json`, written temp-file + `os.replace`, so a
crashed arm never leaves a half-written file. `--verdict` then applies the
offline gate: `ppl ≤ 1.08 × stock_ppl`, `h_mean ≥ 0.85`, `stance_cos ≤ 0.30`,
`peak_mib ≤ 20480`; a failing gate exits 1, and every bench is gated against
its own `stock_ppl` baseline.

## Memory tiers (binary units: GiB = 2³⁰, MiB = 2²⁰)

At stock dims one routed expert is `3 × 2048 × 512` = 3.15 M elements —
6.0 MiB in bf16, 1.5 MiB in int4.

| Tier | Residence | Stock size | Budget knob |
| --- | --- | --- | --- |
| Layer competence anchors (bf16, 1 expert/layer) | VRAM, LRU-pinned, never evicted, zero quantization error | 40 × 6.0 MiB = **240 MiB** | charged to the hot tier |
| Hot experts (bf16 LRU + 2-slot prefetch) | VRAM | `free VRAM − vram_reserve_mib` | `--vram-budget auto` / `cfg.vram_reserve_mib = 1536` |
| Cold experts (int4 + per-row scale) | page-locked host DDR5 | 256 × 1.5 MiB = 0.375 GiB/layer → **15.0 GiB** for all 40 layers (≈ +120 MiB of float32 row scales) | `cfg.host_pin_budget_gb = 16.0`, hard-capped by `host_pin_hard_cap_gb = 24.0` |
| PLE / n-gram embedding table | device-resident by default; host DDR5 only when `--ple-host-table` opts in | 10,000,000 × 2048 bf16 = 40.96 GB (38.1 GiB) → over the pin cap, so a stock-shape opt-in exits 2 instead of reserving it | `cfg.host_pin_budget_gb` via the bank's effective budget |
| Observers + memories | VRAM-resident | 2 × 256 × 2048 poles × 40 layers = 160 MiB fp32; `rel_mem` + `rel_mem_base` = 10 MiB each | always resident |

Safety caps, enforced rather than advisory:

- **24 GiB page-lock hard cap.** `ExpertBank` budgets the *sum* of its host
  tiers against `min(host_pin_budget_gb, host_pin_hard_cap_gb)` and refuses a
  tier that would breach it; a single tier over budget raises before anything is
  allocated. `run_eval_arm.py --host-pin-budget-gb` above the cap exits 2.
  Chat leaves the PLE table where the checkpoint put it unless
  `--ple-host-table auto|PATH` opts in, and then sizes the allocation guard with
  that same effective budget: at stock shape the offload is refused with exit 2
  rather than reserving 41 GB of host RAM per process.
- **Refuse-without-CUDA.** The real paths never degrade silently:
  `chat.py` and `calibrate.py` exit 2 when no CUDA device is visible, and
  `run_eval_arm.py` exits 2 unless `nvidia-smi` reports a card with at most
  `--gpu-max-used-mib` (default 3000) MiB in use.
- **Verdict gate** fails closed: missing metrics count as failures.

## `make` targets

| Target | Command |
| --- | --- |
| `make install` | `python -m pip install -e ".[hf]"` |
| `make test` | `CUDA_VISIBLE_DEVICES="" python -m pytest -q` |
| `make smoke` | `CUDA_VISIBLE_DEVICES="" python scripts/chat.py --dry-run --no-thinking --prompt "hello"` — deterministic 24-token stream plus the status line, no CUDA, no transformers. |

Exit codes are the same contract in all three CLIs: `0` success, `1` verdict
FAIL (eval ladder), `2` configuration error or refused precondition (missing
CUDA, over-cap pin budget, busy GPU, bad flag, unreadable checkpoint shape,
incomplete observer file) — always with a one-line message on stderr.

## Chat REPL

```
you> <prompt>            streamed answer, then tok/s / silence / cache line
/status                  JSON: tok/s, silence_skip_rate, vram_cache_hit_rate,
                         ple_mode, calibration, router + bank stats
/new                     LuhmannRouter.reset_session() + fresh conversation
/save <path>             conversation + status, written atomically
/quit
```

Useful flags: `--stock` (bit-exact native routing, observers off),
`--resonance-threshold τ`, `--vram-budget auto|GiB`,
`--anchor-layer L` (promote layer `L`'s first streamed top-1 expert to a
permanent bf16 anchor), `--observers PATH`,
`--ple-host-table auto|PATH` (opt in to host-resident n-gram/PLE offload: `auto`
copies the checkpoint's own rows into host DRAM — the device copy stays resident,
the tier adds host memory; a `PATH` safetensors table overrides them; default
`ple_mode: "off"`, i.e. the table stays on the device),
`--no-thinking`, `--max-new-tokens`.

## Expert co-adaptation (D2)

The V4 committee routes at ov ≈ 0.81 vs stock — too far for a ppl gate to pass
without changing the experts it elects. D2 keeps the routing fixed and co-adapts
the routed experts to it: rank-4/α-8 LoRA on `gate_proj`/`up_proj`/`down_proj`
across all 40 MoE layers (230.7 M params), trunk frozen, observers fine-tuned
poles-only at 5e-6 (LoRA lr 1e-4, cosine, no aux loss).

```
python scripts/train_coadapt.py --corpus-file data/calib_corpus.txt --trust-remote-code
# --smoke = 3 steps; checkpoints -> results/coadapt_step{50,100,150}.safetensors
python scripts/run_eval_arm.py --arm luhmann_v4_committee40 --bench ppl --verdict \
    --coadapt results/coadapt_step150.safetensors
```

Memory path on a 24 GiB card (all measured): the checkpoint's n-gram PLE table
(128 shards, 160,003,584 × 128 bf16 = 38.1 GiB) is **streamed** from the shards
per forward (`src/ferd_35b_a3b/ple_stream.py`) instead of fused into one table;
`USE_HUB_KERNELS=NO` (the hub fla kernels JIT-fail on Windows); activation
checkpointing is reentrant (`use_reentrant=True` — non-reentrant pins offloaded
weights and died at 69 GiB); `--gpu-budget 6` placement plus per-micro-batch
`empty_cache` (768 MiB onloads fragment the pool). Smoke status: 3/3 steps,
exit 0, loss 5.79 → 5.53 nats, peak 19,925 MiB at `--gpu-budget 6` +
`chunked_ce(chunks=8)` (21,500 gate passes with 1.5 GiB headroom; ~9.3
min/step ⇒ ~23 h for 150 steps).

## API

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

## Determinism

`reset_session()` restores the alliance memory bitwise: every pack's `rel_mem`
returns byte-for-byte to its base alliance prior `rel_mem_base` (set at pack
construction and persisted by `save_observers`; calibration fits the poles and
never writes it) and the silence counters
restart (`tests/test_rel_mem.py::test_reset_session_bitwise`,
`test_router_reset_zeroes_counters`, and across the whole router in
`tests/test_e2e.py::test_reset_session_restores_rel_mem_bitwise`). It is **not**
a replay switch — the `ema_win` win-rate prior and the fitted poles survive the
boundary on purpose, so the pass after a reset routes differently.

Replay determinism is fresh construction at the same seed: a router built after
`torch.manual_seed(s)` and routed over identical inputs reproduces expert ids
and mixing weights exactly, layer for layer
(`tests/test_e2e.py::test_fresh_construction_at_same_seed_replays_bitwise`).
That is what a benchmark arm gets from a re-run. The dry-run chat stream is
seeded from `sha256(prompt)`, so `make smoke` is stable across processes.
