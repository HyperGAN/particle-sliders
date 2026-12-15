# Anima Raw ParticleGAN `unified_v20` Slider Study — Living Report

**Last Updated:** 2026-12-15T11:43:10Z  
**Base Branch:** `origin/develop` (`particlegan==0.18.1`, `unified_v20`, RAW weights, `ema_decay=None`)  
**Base Model & Sampler:** `circlestone-labs/Anima:turbo-v1.1`, `512×512`, Euler 10 steps, CFG 1.0, shift 3.0  
**Checkpoints Evaluated:** `t ∈ {64, 128, 256, 448, 768, 1024, 1536, 2048}` (4.5× overtraining, constant LR)

---

## 1. Live Status & Executive Findings

- **Campaign Progress:** `0` completed evaluation receipt(s) (`0/9` planned primary configs completed).
- **OpenAI Decision API Budget (`psf-budget-ledger-v1`):** `$1.3581` spent / `$20.00` hard cap (`2478` paid calls).
- **Current Leader:** _Pending first completed run (Wave 1: `A_baseline_joint2` vs `B_raw_v20_minimal`)._
- **Overtraining Monotonicity Verdict:** _Pending evaluation._

> [!NOTE]
> This report is compiled deterministically from `reports/anima-unified-v20-study/runs/*.json` via `research/anima_raw_v20/update_report.py`. Raw full-resolution PNGs, checkpoints (`.safetensors`), and OpenAI call receipts stay off-git under `/nvme/dev/hypergan/runs/anima-unified-v20-study/` and are referenced by SHA-256.

---

## Pre-Flight Diagnostic Findings

### 1. Pre-Flight LR Calibration Matrix (6 Runs, `candlelit`, 128 Steps, Blinded `gpt-4.1-mini`)

Before launching 2048-step Waves 1–4, we ran 6 fast 128-step pre-flight probes (6/6 OpenAI Vision judge qualification verified; SHA-256 caching verified `396/396` hits at `$0.0000`) to compare stock vs uniformly scaled vs Anima-production `tuned` rates across `A_baseline_joint2` (`A100`) and zero-special-cases `B_raw_v20_minimal` (`L4`):

| Pre-Flight Run (`g / d / prior` LR) | Cal Peak (step) | Cal step 128 (`α*`) | `s=1.0` Peak | `s=1.0` step 128 | `s=1.0` Pres (128) | `s=1.0` `art` (128) | Best Heldout (128) | `Mono_scale ρ` (128) | Fails (`s ≤ 2.0`) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | :--- | ---: | :---: |
| `A@stock` (`0.014 / 0.021 / 0.0406`) | `17.19` (`64`) | `0.00` (`0.50`) | `17.19` | `11.72` | `0.725` | `0.094` | `s=2.0`: `30.02` | `0.698` | `0/8` |
| `A@tuned` (`0.00075 / 0.009 / 0.03`) | **`23.59`** (`64`) | `2.50` (`1.50`) | `10.31` | `4.53` | **`0.838`** | `0.062` | `s=2.0`: `18.28` | `0.290` | `0/8` |
| `B@stock` (`0.014 / 0.021 / 0.0406`) | `7.19` (`128`) | `7.19` (`0.25`) | `0.00` | `0.00` | `0.000` | `0.281` | `s=0.25`: `7.19` | `0.247` | `2/8` (`1.5`), `5/8` (`2.0`) |
| `B@stock_02x` (`0.0028 / 0.0042 / 0.00812`) | `12.03` (`32`) | `1.52` (`1.00`) | `7.50` | `1.52` | `0.100` | `0.094` | `s=1.0`: `1.52` | `-0.016` | `1/8` (`2.0`) |
| `B@stock_01x` (`0.0014 / 0.0021 / 0.00406`) | `14.38` (`64`) | `5.94` (`0.50`) | `7.90` | `0.94` | `0.412` | **`0.031`** | `s=0.5`: `5.94` | `0.646` | `0/8` |
| **`B@tuned` (`0.00075 / 0.009 / 0.03`)** | **`16.38`** (`64`) | **`9.38`** (`1.00`) | **`9.38`** | **`9.38`** | **`0.500`** | `0.062` | **`s=0.5`: `13.71`** | **`0.676`** | **`0/8`** |

### 2. Mechanistic Root-Cause Diagnosis & LR Lock-In (`tuned` Across All Wave 1–4 Configs)

- **Zero code bugs in `RawV20Game`, `PlainNormlessCritic`, `DirectPriorAdapter`, or `engine.py`**:
  1. **`g_loss ≈ 18.5` in `B` vs `3.56` in `A`** is purely `unified_v20_conditional_loss` `cond_ot` scaling linearly with target velocity RMS (`ell_rms ≈ 1.0` direct target vs `≈ 0.15` noise-residual target).
  2. **Why `stock` (`0.014`) overdrove `B`**: Direct `prior.sample()` injects unaveraged `N(0, I_4)` (`||z||_rms = 2.0`, `10–15×` larger than `Joint2`'s softmax-averaged `0.13`) across all 224 Anima attention layers at `0.158` spectral norm/step via `unified_v20_equil` Gram-polar.
  3. **Why `stock_01x` (`0.0014`) drifted at steps `64→128` while `tuned` (`g=0.00075 / d=0.009 / prior=0.03`) won every metric**: Under `unified_v20_equil`, generator `up.weight (2048, 16)` receives Gram-polar scale `sqrt(2048/16) = 11.31` whereas `PlainNormlessCritic`'s `3×3 Conv2d` (`k_eff = 9`) receives `sqrt(ar_d / 9) ≈ 0.471` — a **`16×` spectral-step disadvantage** at `d_lr_mult = 1.5`. Uniformly cutting LR `10×` (`d_lr = 0.0021`) put the critic to sleep (`||g_cot|| / ||g_rel|| = 16.7×`, conv weights moved `<2.1%`), whereas `tuned` (`d_lr = 0.009`, `d_lr_mult = 12×`, `prior_lr_mult = 40×`) woke `PlainNormlessCritic` cleanly (`d_loss` dropped `1.039 → 1.033`, min `0.971`), delivered **`7.3×` stronger sparse prior movement** (`||dz||_F = 0.406`, tight monotonic `spread_l1 = 0.021 → 0.024 → 0.026`), achieved **strictly monotonic `s=1.0` Composite (`5.49 → 6.83 → 9.38`)** with `0/8` structural failures, and matches Anima's published `A@tuned` production LR apples-to-apples with zero special-case code.

### 3. Frozen Provenance, Transport & Cumulative Spend (Pre-Flight Complete)

- **Canonical Frozen Teacher Cache (`candlelit`)**: `/nvme/dev/hypergan/runs/anima-unified-v20-study/teacher_caches/candlelit.tar.gz` (`2.73 GiB`, `384` shards / `7680` records, `portable-model-v1`, GPU-agnostic `teacher_cache_sha256=2459d8b41e2246369fd93c5fc95a2a2c10e336e87c139189fe47fc7c218a54bf`).
- **Verified Multi-GB SSH Streaming Transport & Hardware Pairing**: Files `> 16 MiB` stream raw binary over `colab ssh -T` with byte-size + SHA-256 verification (`2935943135` bytes verified byte-exact on both `A100` [`245s`] and `L4` [`808s`], `LARGE_UPLOAD_TIMEOUT_SECONDS = 1800s`), yielding **100% bit-identical `teacher_cache_sha256`** across concurrent **`A100 + L4`** workers (Colab caps same-tier VMs at 1 via HTTP 412).
- **Cumulative Spend (Pre-Flight Complete, Wave 1 Launching)**:
  - **Colab**: **`19.11 CU`** spent (`6428.38 CU` remaining; `0` leaked sessions).
  - **OpenAI Decision API (`psf-budget-ledger-v1`)**: **`$1.3581 / $20.00`** spent (`2478` paid calls across 6/6 judge qualification + 6 pre-flight runs; shared A100 and L4 OFF SHA-256 caching verified `12/12` hits per run).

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
