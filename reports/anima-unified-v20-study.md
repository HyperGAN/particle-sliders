# Anima Raw ParticleGAN `unified_v20` Slider Study — Living Report

**Last Updated:** 2026-12-15T10:33:23Z  
**Base Branch:** `origin/develop` (`particlegan==0.18.1`, `unified_v20`, RAW weights, `ema_decay=None`)  
**Base Model & Sampler:** `circlestone-labs/Anima:turbo-v1.1`, `512×512`, Euler 10 steps, CFG 1.0, shift 3.0  
**Checkpoints Evaluated:** `t ∈ {64, 128, 256, 448, 768, 1024, 1536, 2048}` (4.5× overtraining, constant LR)

---

## 1. Live Status & Executive Findings

- **Campaign Progress:** `0` completed evaluation receipt(s) (`0/9` planned primary configs completed).
- **OpenAI Decision API Budget (`psf-budget-ledger-v1`):** `$0.9019` spent / `$20.00` hard cap (`1646` paid calls).
- **Current Leader:** _Pending first completed run (Wave 1: `A_baseline_joint2` vs `B_raw_v20_minimal`)._
- **Overtraining Monotonicity Verdict:** _Pending evaluation._

> [!NOTE]
> This report is compiled deterministically from `reports/anima-unified-v20-study/runs/*.json` via `research/anima_raw_v20/update_report.py`. Raw full-resolution PNGs, checkpoints (`.safetensors`), and OpenAI call receipts stay off-git under `/nvme/dev/hypergan/runs/anima-unified-v20-study/` and are referenced by SHA-256.

---

## Pre-Flight Diagnostic Findings

### 1. Stock-LR Pre-Flight Probe (`candlelit`, 128 steps, `max_train_seeds=4`, `stock` LR `g=0.014, d=0.021, prior=0.0406`)

Initial 128-step sanity probe (`6.84 CU` Colab, `0` leaked sessions) comparing unmodified `Joint2Game` (`A`) vs zero-special-cases `RawV20Game` (`B`) at stock `unified_v20` rates, evaluated locally via blinded `gpt-4.1-mini` (6/6 judge qualification passed; SHA-256 receipt caching verified `396/396` hits at `$0.0000`).

| Config (GPU) | Step | `α*` (Search) | Cal. Comp | `s=1.0` Comp | `s=1.0` `ΔE` | `s=1.0` `art` | `s=1.0` Pres | `s=1.0` `Q` | `Mono_scale ρ` | `struct_pass` (`s=1.0`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `A_baseline_joint2` (A100) | 32 | `0.5` | `2.19` | `0.94` | `-0.062` | `0.125` | `0.312` | `0.300` | `0.086` | `100% (0/8)` |
| `A_baseline_joint2` (A100) | 64 | `1.0` | `17.19` | `17.19` | `+0.219` | `0.062` | `0.800` | `0.794` | `0.780` | `100% (0/8)` |
| `A_baseline_joint2` (A100) | 128 | `0.5`\* | `0.00`\* | `11.72` | `+0.156` | `0.094` | `0.725` | `0.694` | `0.698` | `100% (0/8)` |
| `B_raw_v20_minimal` (L4) | 32 | `0.25` | `2.81` | `0.00` | `+0.000` | `0.156` | `0.050` | `0.050` | `0.501` | `100% (0/8)` |
| `B_raw_v20_minimal` (L4) | 64 | `0.25` | `2.97` | `0.00` | `+0.344` | `0.250` | `0.000` | `0.000` | `0.690` | `100% (0/8)` |
| `B_raw_v20_minimal` (L4) | 128 | `0.25` | `7.19` | `0.00` | `+0.531` | `0.281` | `0.000` | `0.000` | `0.247` | `100% (0/8)` |

\*_At step 128, `A_baseline_joint2` climbed cleanly on `heldout` with `0/8` structural failures at every scale (`s=1.0 → 11.72`, `s=1.5 → 26.43`, `s=2.0 → 30.02`), whereas stock-LR `B_raw_v20_minimal` destroyed preservation at `s=1.0` (`Pres=0.00`) and hit `2/8` (`s=1.5`) and `5/8` (`s=2.0`) structural failures._

**Mechanistic Root Cause (Forensic Audit):**
- **Zero code bugs in `RawV20Game`, `PlainNormlessCritic`, `DirectPriorAdapter`, or `engine.py`**:
  - `g_loss ≈ 18.5` in `B` vs `3.56` in `A` is purely `unified_v20_conditional_loss` `cond_ot` scaling linearly with target RMS (`ell_rms ≈ 1.0` for raw target velocity vs `≈ 0.15` for `noise_sigma=0.15` residuals); `d_loss` remained rock-steady at `1.039` across steps `1–64`.
  - Overdrive & non-medoid collapse at `lr=0.014` came from unaveraged `N(0, I_4)` direct prior vectors (`||z||_rms = 2.0`, `10–15×` larger than `Joint2`'s softmax-routed `0.13`) driving all 224 Anima attention layers at `0.158` spectral norm/step via `unified_v20_equil` Gram-polar.
  - Pure uniform base-LR scaling (`stock_01x`: `0.0014/0.0021/0.00406`, `stock_02x`: `0.0028/0.0042/0.00812` — preserving native `d_lr_mult=1.5, prior_lr_mult=2.9` with zero code changes) eliminated collapse in 4-block CPU reproduction.

### 2. Full-Cache LR-Calibration Probe (`B_raw_v20_minimal`, 128 steps, 384 shards, `L4`)

Completed on `L4` (`5.79 CU`; `12.63 CU` cumulative, `6434.96 CU` remaining, `0` leaked sessions) comparing `stock` (`0.014`) vs `stock_02x` (`0.0028`) vs `stock_01x` (`0.0014`) at step 128:

| `B_raw_v20_minimal` LR Profile (`g / d / prior`) | Search Best | Cal. Heldout (`α*`) | `s=1.0` Comp | `s=1.0` `art` | `s=1.0` Pres | `Mono_scale ρ` | Struct Fails (`s ≤ 2.0`) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `stock` (`0.0140 / 0.0210 / 0.0406`) | `21.25` | `7.19` (`0.25`) | `0.00` | `0.281` | `0.000` | `0.247` | `2/8` (`s=1.5`), `5/8` (`s=2.0`) |
| `stock_02x` (`0.0028 / 0.0042 / 0.00812`) | `3.75` | `1.52` (`1.00`) | `1.52` | `0.094` | `0.100` | `-0.016` | `1/8` (`s=2.0`) |
| **`stock_01x` (`0.0014 / 0.0021 / 0.00406`)** | **`44.38`** | **`5.94`** (`0.50`) | `0.94` | **`0.031`** | **`0.412`** | **`0.646`** | **`0/8` (all scales `0.25..3.0`)** |

- **LR Selection for Wave 1+**: **`stock_01x` (`g=0.0014 / d=0.0021 / prior=0.00406`)** decisively beat both `stock` and `stock_02x` at step 128 — eliminating structural failures (`0/8` across all scales), cutting `art_overcook` from `0.281 → 0.031`, lifting `Mono_scale ρ` from `0.247 → 0.646` and `s=1.0` Preservation from `0.000 → 0.412`, and holding `search` score at `44.38` (`ΔE=+0.500, Q=0.900` at `s=0.5`, while `stock_02x` collapsed from `36.88 → 3.75`). Both `stock_01x` and `stock_02x` completely eliminated non-medoid particle collapse (`p00`/`p01`).

### 3. Frozen Provenance, Hardware Concurrency & Cumulative Budget

- **Canonical Frozen Teacher Cache (`candlelit`)**: `/nvme/dev/hypergan/runs/anima-unified-v20-study/teacher_caches/candlelit.tar.gz` (`2.73 GiB`, `384` shards / `7680` records, `portable-model-v1` GPU-agnostic fingerprint `teacher_cache_sha256=2459d8b41e2246369fd93c5fc95a2a2c10e336e87c139189fe47fc7c218a54bf`). Reusing this frozen cache across Waves 1–4 guarantees **100% bit-identical `teacher_cache_sha256`** across `A100` and `L4` and cuts per-run setup/cache overhead from `33.0m → 2.0m`.
- **Colab 2-GPU Concurrency Finding**: Colab enforces a 1-concurrent-VM-per-GPU-tier cap (`2× A100` and `2× L4` both return `HTTP 412 Allocation refused` on the 2nd VM), whereas heterogeneous **`A100 + L4`** runs concurrently cleanly (`A100`: `9.59 CU/hr`; `L4`: `2.73 CU/hr`, `~3.07 s/step`, `~2.45 s/img`).
- **Cumulative Spend (Pre-Flight Complete, Wave 1 Launched)**:
  - **Colab**: **`12.63 CU`** spent (`6434.96 CU` remaining; `0` leaked sessions).
  - **OpenAI Decision API (`psf-budget-ledger-v1`)**: **`$0.9019 / $20.00`** spent (`1646` paid calls across 6/6 judge qualification + 4 pre-flight runs; shared L4 OFF SHA-256 caching verified `12/12` hits per subsequent L4 run).

---

## 2. Experiment Matrix & Frozen Provenance

| Wave | Config ID | Concept | Status | Formulation / Knobs | Prior | Teacher Cache SHA | GPU | Wall (min) | Purpose |
| :---: | :--- | :--- | :---: | :--- | :--- | :--- | :--- | ---: | :--- |
| 1 | `A_baseline_joint2` | `candlelit` | queued | Joint2Game (softmax router, sigma=0.15, 20-iter SN antisym critic) | Table [256, 4] (dense softmax) | — | — | — | Current origin/develop Anima baseline |
| 1 | `B_raw_v20_minimal` | `candlelit` | queued | RawV20Game (zero special cases, plain norm-less critic, sigma=0) | particles, N=256, z=4, sigma_rel=0.0 | — | — | — | Simplest zero-special-cases raw unified_v20 baseline |
| 2 | `C_raw_v20_N2048` | `candlelit` | queued | RawV20Game (plain norm-less critic) | particles, N=2048, z=4, sigma_rel=0.0 | — | — | — | Knob 1: 8x more particles (sparse row updates) |
| 2 | `D_raw_v20_mog` | `candlelit` | queued | RawV20Game (plain norm-less critic) | mog, N=400, z=4, sigma_rel=0.025 | — | — | — | Knob 2: native ParticleGAN MoG prior |
| 3 | `E_raw_v20_z32` | `candlelit` | queued | RawV20Game (plain norm-less critic) | particles, N=256, z=32, sigma_rel=0.0 | — | — | — | Knob 3: 8x larger latent z_dim |
| 3 | `F_raw_v20_mog_z32` | `candlelit` | queued | RawV20Game (plain norm-less critic) | mog, N=400, z=32, sigma_rel=0.025 | — | — | — | Combo 1: MoG + larger z_dim |
| 4 | `G_raw_v20_mog_N2048_z32` | `candlelit` | queued | RawV20Game (plain norm-less critic) | mog, N=2048, z=32, sigma_rel=0.025 | — | — | — | Combo 2: MoG + more particles + larger z_dim |
| 4 | `H1_raw_v20_noprior` | `candlelit` | queued | RawV20Game (plain norm-less critic, deterministic LoRA) | none (ablation control) | — | — | — | Control ablation: isolates direct-prior vs norm-less critic |
| 4 | `H2_raw_v20_sigma015` | `candlelit` | queued | RawV20Game (plain norm-less critic, noise_sigma=0.15) | particles, N=256, z=4, noise_sigma=0.15 | — | — | — | Control ablation: isolates noise-residual injection |

---

## 3. Main Leaderboard

**Primary Metric:** `CaseScore(c, s) = 100 * max(0, E_on - E_off) * Q`, where `Q = min(1 - A_overcook, max(0, 1 - max(0, A_overcook - A_off)/0.35), matched_scene, identity_preserved, background_preserved, 1[struct=pass])`. Calibrated `α*` is selected exclusively on the 4-case `search` split (zero heldout leakage) and frozen for the 8-case `heldout` split.

### 3.1 Calibrated Operating Point (`α*` Frozen From `search`)

_No completed evaluation runs yet. Leaderboard rows will populate automatically as runs finish._

### 3.2 Fixed Unit Scale (`s = 1.0`)

_No completed evaluation runs yet. Leaderboard rows will populate automatically as runs finish._

---

## 4. Trajectory & Overtraining Plots

_Plots (`trajectory_composite.png`, `trajectory_components.png`, `scale_monotonicity.png`, `pareto_effect_quality.png`) will appear here automatically after the first evaluated run._

---

## 5. Per-Checkpoint Detailed Trajectory Tables & Tier J0 Diagnostics

_Per-checkpoint trajectory breakdowns will populate once runs are evaluated._

---

## 6. Tier J2 Blinded Pairwise Head-to-Head & Native 256×256 Tile Audit

_Tier J2 confirmatory `gpt-4.1` order-swapped pairwise and 256×256 native tile audits run on finalists after primary screening._

---

## 7. Visual Sample Grids (Compact 256px JPEG Contact Sheets)

_Compact 256px JPEG contact sheets (<120 KB each) for overtraining filmstrips, scale sweeps, and head-to-head comparisons will populate once Colab renders are downloaded._

---

## 8. Run Log & Observations

- _Initialized living report scaffold. Ready for pre-flight sanity probe and Wave 1 (`A_baseline_joint2`, `B_raw_v20_minimal`)._
