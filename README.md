# The Router That Votes, Not Judges: Luhmannian Committee MoE on Qwen4-35B-A3B

This repository replaces the learned top-8 gate of every MoE layer in
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (40 layers ×
256 experts, 3 B active of 35 B, bf16, ≈106 GB of weights) with **Second-Order
Committee Routing** — a V4 Luhmannian committee router: per-layer
observational observers —
160 MiB of learned poles plus alliance memory, trunk frozen — that elect the
experts a token should see through two-stage attention between observations.
It fits one RTX 3090 (24 GB) with 64 GB DDR5 by streaming the checkpoint's
38.1 GiB n-gram PLE table from its safetensors shards per forward instead of
materializing it. The committee routes with excellent diversity and stance
separation; its perplexity gate **fails**, and this README reports exactly
why — plus the co-adaptation experiment (D2) now testing whether experts
can learn to serve the committee's votes.

## The puzzle

A sparse MoE dispatches tokens through a learned router paid for with
auxiliary losses and balancing machinery. Variant after variant turns knobs
on that recipe. This repo tries the Luhmannian alternative: second-order
observation. Each expert owns learned modes of distinguishing; selection is
not a judge reading the token but each expert's perceiving becoming visible
to every other — clarity, alliance memory, occupancy priors, then a senate
of representatives distributing dispatch mass. No dispatcher weights the
experts against their own gradients. The open question: does elective
routing hold up numerically in a production-scale MoE?

Answer so far, measured honestly: **diversity yes, perplexity no** — at
decision-overlap 0.81 against stock routing the committee is electorally
alive but pays ≈ 3.7 excess nats/token against a 0.077-nat perplexity
budget. Fixing the routing to look like stock (gate arm: overlap 0.97)
destroys the electorality that makes it a Luhmann system. The two are
mutually exclusive at 248k vocab — so instead of chasing the gate, D2 keeps
the committee's votes fixed and co-adapts the *experts* to them with
rank-4 LoRA.

## The mechanics

At each of the 40 MoE layers the arm hooks replace `mlp.gate`'s output with
the committee's `[B, T, 8]` route (architecture doc has the tensor-by-tensor
story):

1. **Clarity.** Each expert has a learned pole pair (`a_pos`, `a_neg`,
   256×2048 fp32 per layer); the layer input's normalized attention onto
   both poles yields per-expert evidence logits `d`.
2. **Stage A scoring.** `d + η_aff · softmax(d) @ rel_mem + occupancy
   prior (ema_win)` — alliance memory between experts, decayed win-shares;
   a percentile threshold prunes candidacy.
3. **Silence gate.** Votes below `tau_silence` abstain; vote temperature
   and a stock-top-k entropy bound decide committee weight sharpness.
   `luhmann_v4_silent_gate` runs the full Stage A + Stage B1 committee
   with `resonance_threshold = tau_silence`.
4. **Stage B election.** A senate of representatives (`rep_idx`,
   `rep_state`) distributes dispatch mass; renormalized weights come out as
   `ElectResult(expert_idx, weights, skipped)` — electorality, not argmax.
5. **Calibration.** Offline: collect `(X, Y_neg, Y_pos)` per layer against
   the stock gate (16,384 tokens/layer), closed-form ridge on centered
   probability targets, decision-CE refinement over rotating windows;
   `decision_overlap` (top-8 set overlap) is the honest metric.
6. **Memory engineering.** 106 GB through a 24 GB card: accelerate tiers
   GPU 6 GiB / DDR5 48 GiB / NVMe, the 128-shard 160,003,584×128 n-gram
   table served by row-gather (`ple_stream.py`), reentrant activation
   checkpointing for training, per-micro-batch allocator resets.

Observers: the dual poles alone (`2 × 256 × 2048 × 40` fp32) are 160 MiB;
the full V4 router with `2048×2048` `W_q`/`W_id` projections is ~1,652 MiB
(1,610 MiB on disk). The **V5 autopoietic** preset (`autopoietic_mode=True`,
arm `luhmann_v5_autopoietic`) drops the identity projections and uses compact
`d_s = 64` double-contingency deliberation + Gram-Schmidt blind-spot OMP +
sequence-scoped causal covariance memory (`R_fast`) + per-token causal
irritation, bringing total router memory down to **~185 MiB** (saving >1.4 GiB
VRAM) with bit-exact train/eval and prefill/decode parity. The stock trunk is
never modified — `--arm stock_top8` is bit-exact native routing.

## The proof

Real-GPU ladder (`run_eval_arm.py --bench ppl --verdict`, paired windows,
seeded; gates: ppl ≤ 1.08×stock, h_mean ≥ 0.85, stance_cos ≤ 0.30):

| Arm | ppl | h_mean | stance_cos | verdict |
|---|---:|---:|---:|---|
| `stock_top8` | **8.415** | — | — | PASS (reference) |
| `luhmann_v4_committee40` | 337.49 | 0.9737 ✓ | 0.0160 ✓ | **FAIL** (ppl) |
| `luhmann_v4_silent_gate` | 416.33 | 0.9675 ✓ | 0.0181 ✓ | **FAIL** (ppl) |

Read it honestly: the committee's routing is diverse (h_mean 0.97 of max
entropy) and its stances are near-orthogonal (cos 0.016) — the *qualitative*
claims of the design hold — but ~2.5 of 8 elected experts are wrong per
token versus stock, and perplexity is unforgiving.

**D2 co-adaptation** (complete): committee40 routing frozen, rank-4/α-8
LoRA on `gate/up/down_proj` of all 40 layers (230.7 M params) plus
poles-only observer tuning, 150 steps × 8 × 512 tokens of *The Time
Machine* (~2.7 epochs); in-sample stream loss 5.79 → ~2.9 nats mean
(min 2.62). The original gate window — the first 2044 tokens of that
same corpus — is *inside* the LoRA's training set, so scoring there is
meaningless for the adapted arms (it reads 8.35 vs stock's 8.415; a
memorization artifact). The ladder was therefore re-anchored to unseen
text: the opening 2044 tokens of Frankenstein. Caveat, stated up front:
a public-domain classic is in the base model's pretraining (stock scores
1.478 there), so the 1.08× ratio gate is strict; the honest signal is
the gap between arms on identical text.

| Held-out arm (same window, seeded) | ppl | h_mean | stance_cos | ppl gate (≤ 1.08×stock = 1.60) |
|---|---:|---:|---:|---|
| `stock_top8` | **1.478** | — | — | reference |
| `committee40` | 85.54 | 0.966 ✓ | 0.0177 ✓ | **FAIL** |
| `committee40 + coadapt` (step100) | 6.63 | 0.923 ✓ | 0.0118 ✓ | **FAIL** |
| `committee40 + coadapt` (step150) | **5.01** | 0.926 ✓ | 0.0118 ✓ | **FAIL** |
| `silent_gate + coadapt` (step150) | 5.59 | 0.919 ✓ | 0.0101 ✓ | **FAIL** |

Read it honestly, both ways. What D2 *did* show: rank-4 LoRA recovers
~2.9 of the ~4.1 excess nats on text it never saw (85.5 → 5.01),
step150 beats step100 (no overfitting at this budget), and the routing
gates survive adaptation (h_mean ≥ 0.92, stance cos ≤ 0.018). What it
did not do: pass the quality gate — the adapted committee still trails
stock by ~3.5 nats/token on this anchor. Known confound, to fix before
any further claim: training ran the router in **train** mode, where
`observe_update`/`update_ema_win` fire mid-forward, while the ladder
scores `router.eval()` with those updates off — LoRA co-adapted to a
different routing-state regime than it is deployed in (in-sample train
loss 2.96 vs in-sample ladder 8.35 is that mismatch). Also: in
co-adapted runs the JSON's `stock_ppl` is stock *routing* with the LoRA
attached, not the gate reference.

<!-- V5_FINAL_LADDER_START -->
### V5 Autopoietic Co-Adaptation Final Ladder (150 steps, leakage-free multi-domain corpus)

| Corpus | Arm | Checkpoint | PPL | Stock PPL | Ratio | `h_mean` | `stance_cos` | `peak_mib` | `tok/s` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `holdout_frankenstein` | `stock_top8` | `base` | **1.478** | 1.478 | 1.00× | 0.9591 | 0.0792 | 17486 | 39.04 |
| `holdout_frankenstein` | `luhmann_v5_first_order` | `step150` | **9.011** | 1.478 | 6.09× | 0.9315 | 0.0386 | 18370 | 18.83 |
| `holdout_frankenstein` | `luhmann_v5_blindspot` | `step150` | **9.670** | 1.478 | 6.54× | 0.9187 | 0.0654 | 18370 | 16.86 |
| `holdout_frankenstein` | `luhmann_v5_autopoietic` | `step100` | **14.094** | 1.478 | 9.53× | 0.9736 | 0.0490 | 18373 | 17.05 |
| `holdout_frankenstein` | `luhmann_v5_autopoietic` | `step150` | **12.254** | 1.478 | 8.29× | 0.9724 | 0.0513 | 18373 | 16.86 |
| `wikitext2_test` | `stock_top8` | `base` | **7.237** | 7.237 | 1.00× | 0.9589 | 0.0972 | 17486 | 40.07 |
| `wikitext2_test` | `luhmann_v5_first_order` | `step150` | **19.222** | 7.237 | 2.66× | 0.9166 | 0.0399 | 18370 | 19.04 |
| `wikitext2_test` | `luhmann_v5_blindspot` | `step150` | **19.637** | 7.237 | 2.71× | 0.9045 | 0.0741 | 18370 | 16.94 |
| `wikitext2_test` | `luhmann_v5_autopoietic` | `step100` | **25.560** | 7.237 | 3.53× | 0.9668 | 0.0610 | 18373 | 17.04 |
| `wikitext2_test` | `luhmann_v5_autopoietic` | `step150` | **22.250** | 7.237 | 3.07× | 0.9662 | 0.0610 | 18373 | 16.84 |

Read it honestly: on 100% leakage-free multi-domain training (`0.36` epochs of
WikiText-2 train + prose + Python stdlib code, exact train/eval regime parity,
uncontaminated `stock_ppl`), V5 cuts peak training VRAM to `17,114 MiB` and
inference VRAM to `18,373 MiB` (**PASS `<= 20,480 MiB`**, saving `4.6 GiB` vs.
V4), runs **2.2× faster** (`16.8–19.0 tok/s`), keeps all diversity/orthogonality
gates green (`h_mean >= 0.90`, `stance_cos <= 0.074`), and drops steeply from
`step100 → step150` on both held-out corpora with zero overfitting (`25.56 →
22.25` on WikiText-2 test, `14.09 → 12.25` on Frankenstein). Two clear open
gaps remain: (1) `step150` still trails `stock_top8` by `~0.98–1.12` excess
nats/token on WikiText-2 (`2.66×–3.07×` vs. the `1.08×` gate), and (2)
`luhmann_v5_first_order` (`19.22`) and `luhmann_v5_blindspot` (`19.64`) still
edge out `luhmann_v5_autopoietic` (`22.25`) because `eigen_weight_dispatch`
with under-trained `delib_W_*` (`lr_obs = 5e-6`) over-flattens weights
(`h_mean = 0.966` vs. `0.905`).

<!-- V5_FINAL_LADDER_END -->

<!-- V6_FINAL_LADDER_START -->
### V6 Autopoietic Co-Adaptation Final Ladder (150 steps, Top-32 KL + rank-8 + SharedExpertLoRA + `lr_delib=5e-5`)

| Corpus | Arm | Checkpoint | PPL | Stock PPL | Ratio | `h_mean` | `stance_cos` | `peak_mib` | `tok/s` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `holdout_frankenstein` | `stock_top8` | `base` | **1.478** | 1.478 | 1.00× | 0.9591 | 0.0792 | 17486 | 39.15 |
| `holdout_frankenstein` | `luhmann_v5_first_order` | `step150` | **14.180** | 1.478 | 9.59× | 0.9959 | 0.4314 | 19255 | 19.07 |
| `holdout_frankenstein` | `luhmann_v5_blindspot` | `step150` | **13.485** | 1.478 | 9.12× | 0.9957 | 0.3874 | 19255 | 18.98 |
| `holdout_frankenstein` | `luhmann_v5_autopoietic` | `step100` | **14.739** | 1.478 | 9.97× | 0.9958 | 0.3205 | 19257 | 18.86 |
| `holdout_frankenstein` | `luhmann_v5_autopoietic` | `step150` | **12.724** | 1.478 | 8.61× | 0.9957 | 0.3316 | 19257 | 18.81 |
| `wikitext2_test` | `stock_top8` | `base` | **7.237** | 7.237 | 1.00× | 0.9589 | 0.0972 | 17486 | 41.85 |
| `wikitext2_test` | `luhmann_v5_first_order` | `step150` | **22.688** | 7.237 | 3.13× | 0.9965 | 0.4353 | 19255 | 19.96 |
| `wikitext2_test` | `luhmann_v5_blindspot` | `step150` | **21.989** | 7.237 | 3.04× | 0.9964 | 0.3960 | 19255 | 19.01 |
| `wikitext2_test` | `luhmann_v5_autopoietic` | `step100` | **24.144** | 7.237 | 3.34× | 0.9962 | 0.3309 | 19257 | 17.84 |
| `wikitext2_test` | `luhmann_v5_autopoietic` | `step150` | **21.476** | 7.237 | 2.97× | 0.9964 | 0.3470 | 19257 | 18.12 |

<!-- V6_FINAL_LADDER_END -->

<!-- V7_FINAL_LADDER_START -->
### V7 Autopoietic Co-Adaptation Final Ladder (150 steps, Chat+Prose+Code Top-32 KL + `vote_T=2.5` + `pole_ortho=0.05` + rank-8 + SharedExpertLoRA)

| Corpus | Arm | Checkpoint | PPL | Stock PPL | Ratio | `h_mean` | `stance_cos` | `peak_mib` | `tok/s` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `holdout_frankenstein` | `stock_top8` | `base` | **1.478** | 1.478 | 1.00× | 0.9591 | 0.0792 | 17486 | 37.00 |
| `holdout_frankenstein` | `luhmann_v5_first_order` | `step150` | **10.377** | 1.478 | 7.02× | 0.9567 | 0.3364 | 19255 | 18.00 |
| `holdout_frankenstein` | `luhmann_v5_blindspot` | `step150` | **10.064** | 1.478 | 6.81× | 0.9556 | 0.3086 | 19255 | 17.55 |
| `holdout_frankenstein` | `luhmann_v5_autopoietic` | `step100` | **10.855** | 1.478 | 7.34× | 0.9549 | 0.2667 | 19257 | 17.36 |
| `holdout_frankenstein` | `luhmann_v5_autopoietic` | `step150` | **9.651** | 1.478 | 6.53× | 0.9556 | 0.2712 | 19257 | 17.32 |
| `wikitext2_test` | `stock_top8` | `base` | **7.237** | 7.237 | 1.00× | 0.9589 | 0.0972 | 17486 | 39.91 |
| `wikitext2_test` | `luhmann_v5_first_order` | `step150` | **19.958** | 7.237 | 2.76× | 0.9595 | 0.3345 | 19255 | 18.89 |
| `wikitext2_test` | `luhmann_v5_blindspot` | `step150` | **19.853** | 7.237 | 2.74× | 0.9588 | 0.3079 | 19255 | 18.13 |
| `wikitext2_test` | `luhmann_v5_autopoietic` | `step100` | **21.579** | 7.237 | 2.98× | 0.9583 | 0.2742 | 19257 | 18.06 |
| `wikitext2_test` | `luhmann_v5_autopoietic` | `step150` | **19.702** | 7.237 | 2.72× | 0.9591 | 0.2748 | 19257 | 18.04 |

<!-- V7_FINAL_LADDER_END -->

> **V7 Zero-Training Diagnostics & Side-by-Side Chat (`wikitext2_test`, `stock = 7.237`):**
> `luhmann_v5_autopoietic` passes **every strict routing & VRAM gate** on both held-out corpora (`h_mean = 0.9591` matching stock `0.9589`, `stance_cos = 0.271–0.275 <= 0.30`, `peak_mib = 18.1 GiB` train / `19.3 GiB` eval) and beats `first_order` and `blindspot` monotonically. Adding zero-training blind-spot early halting (`tol = 0.90`, **`4.16` active experts = 48% less MoE compute**) drops WikiText-2 PPL further to **`17.258`** (`42.4 tok/s`, `stance_cos = 0.2554`), and 6-prompt side-by-side chat generation shows **zero repetition loops** with exact JSON extraction, `ZeroDivisionError` diagnosis/fix, `O(n log n)` `merge_intervals` setup, and exact bat-and-ball algebra (`(x + 1.00) + x = 1.10`).

> **V6 Zero-Training Diagnostics (`wikitext2_test`, `stock = 7.237`):**
> `luhmann_v5_autopoietic` beats `first_order` (`-1.21` PPL) and `blindspot` (`-0.51` PPL) monotonically on both held-out corpora, and std-rescaled `eigen_weight_dispatch` eliminated V5's `+3.0` PPL penalty (`21.476` vs. `21.464` off). However, `calibration_tunings.json`'s `vote_temperature = 6.94` (fit for V4 linear clarity) is ~3.5× too hot for V5's Z-scored `nonlinear_distinction` (`h_mean = 0.996`): lowering `vote_temperature` to `2.0` drops PPL `21.476 → 19.145` (`h_mean = 0.932`) for free, and blind-spot early halting (`tol = 0.94`, `4.00` active experts = **50% less MoE compute**) drops PPL further to **`18.179`** (`43.5 tok/s`) while eliminating repetition loops in side-by-side generation.

206 CPU tests pass (`make test`), no network, no CUDA.

### Colab A100 / H100 (80 GB) V7 Scale-Up
Open [notebooks/colab_v7_train.ipynb](notebooks/colab_v7_train.ipynb) (or run `python scripts/run_v7_colab.py --steps 1000 --work-dir /content/drive/MyDrive/ferd_v7`) to build a leakage-free **50% Chat + 30% Prose + 20% Code** corpus (`scripts/build_v7_corpus.py`), calibrate held-out tunings, and train `rank=16` `ExpertLoRA` + `rank=8` `SharedExpertLoRA` at sharp `--vote-temperature 2.0` + `--pole-ortho-beta 0.05` with zero PCIe offloading (~2–3 h for 1,000 steps / 4.1M tokens).

## Run it yourself

Prerequisites: one RTX 3090 (24 GB), 64 GB DDR5, Windows or Linux, Python
3.11. `pip install -e ".[hf]"` downloads nothing you already have cached.

```
make install   # pip install -e ".[hf]"
make test      # 206 CPU tests, no GPU, no network
make smoke     # chat dry-run, no weights needed
```

The real pipeline (never two GPU jobs at once; expect ~12 min model paging
the first time):

```
python scripts/calibrate.py --corpus-file data/calib_corpus.txt --out-dir checkpoints/
python scripts/calibrate.py --solve-only --pairs-dir pairs_v4/ --out-dir checkpoints/ --autopoietic --val-fraction 0.1
python scripts/run_eval_arm.py --arm luhmann_v5_autopoietic --bench ppl --verdict
python scripts/chat.py --prompt "explain second-order observation"
python scripts/train_coadapt.py --corpus-file data/calib_corpus.txt --smoke   # 3-step memory gate
python scripts/train_coadapt.py --corpus-file data/calib_corpus.txt --arm luhmann_v5_autopoietic
```

Everything measured about the 24 GB memory path — what fails, what fits,
with allocator numbers — is in the architecture doc; the same box runs all
of the above.

## Docs map

- [Architecture](docs/architecture.md) — routing pipeline, module map,
  calibration economics, D2 memory path, conventions
- [Design spec](docs/superpowers/specs/2026-12-04-ferd-35b-a3b-v4-luhmann-moe-spec.md) — V4 Second-Order Committee Routing (`ferd-35b-a3b`) as specified
- [Implementation plan](docs/superpowers/plans/2026-12-04-ferd-35b-a3b-v4-luhmann-moe.md) — the 14 tasks that built it
- [Base checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B) — used as-is (bf16)

## License

Apache-2.0, see [LICENSE](LICENSE) — the same license as the base model.
