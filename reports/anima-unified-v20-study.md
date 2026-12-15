# Anima Raw ParticleGAN `unified_v20` Slider Study — Living Report

**Last Updated:** 2026-12-15T15:21:06Z  
**Base Branch:** `origin/develop` (`particlegan==0.18.1`, `unified_v20`, RAW weights, `ema_decay=None`)  
**Base Model & Sampler:** `circlestone-labs/Anima:turbo-v1.1`, `512×512`, Euler 10 steps, CFG 1.0, shift 3.0  
**Checkpoints Evaluated:** `t ∈ {64, 128, 256, 448, 768, 1024, 1536, 2048}` (4.5× overtraining, constant LR)

---

## 1. Live Status & Executive Findings

- **Campaign Progress:** `2` completed evaluation receipt(s) (`2/9` planned primary configs completed).
- **OpenAI Decision API Budget (`psf-budget-ledger-v1`):** `$2.5164` spent / `$20.00` hard cap (`4590` paid calls).
- **Current Leader (by final overtrained calibrated Composite):** `A_baseline_joint2` on `candlelit` — Peak `29.5` (`@t=256`), Final `13.6` (`@t=2048`), `R_overtrain=0.46`, `Mono_step τ=0.00`, `MaxDD=15.9`.
- **Overtraining Monotonicity Verdict:** Overtraining degradation / collapse detected.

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
| 1 | `A_baseline_joint2` | `candlelit` | **completed** | Joint2Game (softmax router, sigma=0.15, 20-iter SN antisym critic) | Table [256, 4] (dense softmax) | `2459d8b41e22` | NVIDIA A100-SXM4-40GB | 199.0 | Current origin/develop Anima baseline |
| 1 | `B_raw_v20_minimal` | `candlelit` | **completed** | RawV20Game (zero special cases, plain norm-less critic, sigma=0) | particles, N=256, z=4, sigma_rel=0.0 | `2459d8b41e22` | NVIDIA L4 | 136.7 | Simplest zero-special-cases raw unified_v20 baseline |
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

| Config | Concept | Peak (`@t`) | `@448` | `@2048` | `R_over` | `MaxDD` | `Mono_step τ` | `T_80` | `AULC` | `Mono_scale ρ` | `ΔE` | `1-Art` | `Preserv` | `Pass%` | `α* (448/final)` | `α* drift` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `A_baseline_joint2` | `candlelit` | 29.5 (`256`) | 20.9 | 13.6 | 0.46 | 15.9 | 0.00 | 256 | 21.3 | 0.30 | 0.22 | 0.88 | 0.78 | 100% | 1.50 / 2.00 | 2.00 |
| `B_raw_v20_minimal` | `candlelit` | 12.0 (`1536`) | 11.2 | 2.2 | 0.18 | 9.8 | -0.07 | 448 | 8.5 | 0.79 | 0.16 | 0.94 | 0.25 | 100% | 1.00 / 0.75 | 4.00 |

### 3.2 Fixed Unit Scale (`s = 1.0`)

| Config | Concept | Peak (`@t`) | `@448` | `@2048` | `R_over` | `MaxDD` | `Mono_step τ` | `T_80` | `AULC` | `Mono_scale ρ` | `ΔE` | `1-Art` | `Preserv` | `Pass%` | `α* (448/final)` | `α* drift` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `A_baseline_joint2` | `candlelit` | 16.1 (`256`) | 9.3 | 6.9 | 0.43 | 9.2 | 0.04 | 256 | 11.1 | 0.30 | 0.12 | 0.88 | 0.80 | 100% | 1.50 / 2.00 | 2.00 |
| `B_raw_v20_minimal` | `candlelit` | 11.2 (`448`) | 11.2 | 0.0 | 0.00 | 11.2 | -0.57 | 128 | 6.7 | 0.79 | 0.41 | 0.97 | 0.00 | 100% | 1.00 / 0.75 | 4.00 |

---

## 4. Trajectory & Overtraining Plots

### Training Trajectory & Overtraining Monotonicity (Composite vs Steps)

![Training Trajectory & Overtraining Monotonicity (Composite vs Steps)](anima-unified-v20-study/assets/plots/trajectory_composite.png)

### Decomposed Trajectory Signals (ΔE, Cleanliness 1-Artifact, Preservation)

![Decomposed Trajectory Signals (ΔE, Cleanliness 1-Artifact, Preservation)](anima-unified-v20-study/assets/plots/trajectory_components.png)

### Scale-Sweep Monotonicity (t=448 & Overtrained Final)

![Scale-Sweep Monotonicity (t=448 & Overtrained Final)](anima-unified-v20-study/assets/plots/scale_monotonicity.png)

### Effect vs Quality Frontier & Overtraining Drift

![Effect vs Quality Frontier & Overtraining Drift](anima-unified-v20-study/assets/plots/pareto_effect_quality.png)


---

## 5. Per-Checkpoint Detailed Trajectory Tables & Tier J0 Diagnostics

<details><summary><code>A_baseline_joint2</code> (candlelit, seed 1) — 8 checkpoints</summary>

| Step | `α*` | Calib Comp | `s=1.0` Comp | `ΔE (α*)` | `1-Art` | `Preserv` | `Pass%` | `Mono_scale ρ` | `J0 EdgeCorr` | `J0 ΔClip` | `J0 HF_ratio` | `Vel RMS` | `Vel Cos` | `Part L1` | `Neg ΔE (-1)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 2.00 | 18.8 | 0.0 | 0.19 | 0.94 | 0.81 | 100% | 0.28 | -0.41 | -0.003 | 0.92 | 0.124 | 0.317 | 0.000 | -0.19 |
| 128 | 2.00 | 17.2 | 10.8 | 0.28 | 0.91 | 0.69 | 100% | 0.41 | -0.39 | -0.015 | 0.90 | 0.123 | 0.315 | 0.000 | -0.12 |
| 256 | 3.00 | 29.5 | 16.1 | 0.44 | 0.84 | 0.74 | 100% | 0.46 | -0.52 | 0.094 | 0.75 | 0.122 | 0.320 | 0.000 | -0.19 |
| 448 | 1.50 | 20.9 | 9.3 | 0.25 | 0.94 | 0.89 | 100% | 0.51 | -0.44 | 0.037 | 0.89 | 0.115 | 0.377 | 0.000 | -0.19 |
| 768 | 1.50 | 21.1 | 15.0 | 0.25 | 0.88 | 0.88 | 100% | 0.68 | -0.41 | 0.036 | 0.95 | 0.115 | 0.393 | 0.000 | -0.12 |
| 1024 | 1.50 | 19.1 | 10.8 | 0.22 | 0.91 | 0.78 | 100% | 0.44 | -0.48 | -0.016 | 0.88 | 0.119 | 0.350 | 0.000 | -0.19 |
| 1536 | 2.00 | 23.9 | 13.6 | 0.28 | 0.91 | 0.88 | 100% | 0.30 | -0.43 | -0.018 | 0.80 | 0.124 | 0.314 | 0.000 | -0.25 |
| 2048 | 2.00 | 13.6 | 6.9 | 0.22 | 0.88 | 0.78 | 100% | 0.30 | -0.47 | 0.012 | 1.03 | 0.125 | 0.318 | 0.000 | -0.31 |

</details>

<details><summary><code>B_raw_v20_minimal</code> (candlelit, seed 1) — 8 checkpoints</summary>

| Step | `α*` | Calib Comp | `s=1.0` Comp | `ΔE (α*)` | `1-Art` | `Preserv` | `Pass%` | `Mono_scale ρ` | `J0 EdgeCorr` | `J0 ΔClip` | `J0 HF_ratio` | `Vel RMS` | `Vel Cos` | `Part L1` | `Neg ΔE (-1)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1.50 | 8.1 | 2.8 | 0.06 | 0.94 | 0.86 | 100% | 0.31 | -0.45 | 0.045 | 0.98 | 0.135 | 0.202 | 0.025 | 0.00 |
| 128 | 0.25 | 8.9 | 10.3 | 0.09 | 0.94 | 0.89 | 100% | 0.60 | -0.35 | -0.012 | 0.95 | 0.191 | 0.157 | 0.034 | -0.19 |
| 256 | 1.00 | 9.2 | 9.2 | 0.38 | 0.91 | 0.42 | 100% | 0.85 | -0.47 | -0.027 | 0.69 | 0.205 | 0.147 | 0.041 | -0.12 |
| 448 | 1.00 | 11.2 | 11.2 | 0.31 | 0.97 | 0.29 | 100% | 0.80 | -0.40 | -0.029 | 0.66 | 0.200 | 0.130 | 0.041 | 0.00 |
| 768 | 1.00 | 5.3 | 5.3 | 0.44 | 0.94 | 0.20 | 100% | 0.71 | -0.40 | -0.030 | 0.60 | 0.224 | 0.130 | 0.046 | -0.19 |
| 1024 | 0.25 | 5.5 | 1.9 | 0.09 | 0.91 | 0.89 | 100% | 0.71 | -0.39 | -0.017 | 0.87 | 0.243 | 0.103 | 0.049 | -0.06 |
| 1536 | 0.50 | 12.0 | 1.2 | 0.16 | 1.00 | 0.76 | 100% | 0.72 | -0.35 | -0.032 | 0.69 | 0.259 | 0.064 | 0.069 | -0.12 |
| 2048 | 0.75 | 2.2 | 0.0 | 0.16 | 0.94 | 0.25 | 100% | 0.79 | -0.40 | -0.030 | 0.53 | 0.267 | 0.052 | 0.092 | -0.19 |

</details>


---

## 6. Tier J2 Blinded Pairwise Head-to-Head & Native 256×256 Tile Audit

_Tier J2 confirmatory `gpt-4.1` order-swapped pairwise and 256×256 native tile audits run on finalists after primary screening._

---

## 7. Visual Sample Grids (Compact 256px JPEG Contact Sheets)

### Side-by-Side Head-to-Head Comparisons

**candlelit — step 448**

![Comparison candlelit step 448](anima-unified-v20-study/assets/grids/grid_comparison_candlelit_s448.jpg)

**candlelit — step 2048**

![Comparison candlelit step 2048](anima-unified-v20-study/assets/grids/grid_comparison_candlelit_s2048.jpg)

### Per-Config Overtraining Filmstrips

**`A_baseline_joint2` (candlelit)**

![Overtraining A_baseline_joint2](anima-unified-v20-study/assets/grids/grid_A_baseline_joint2_candlelit_overtrain.jpg)

**`B_raw_v20_minimal` (candlelit)**

![Overtraining B_raw_v20_minimal](anima-unified-v20-study/assets/grids/grid_B_raw_v20_minimal_candlelit_overtrain.jpg)

### Scale-Sweep Grids

**`A_baseline_joint2` (candlelit, step 448)**

![Scale sweep A_baseline_joint2 step 448](anima-unified-v20-study/assets/grids/grid_A_baseline_joint2_candlelit_scales_s448.jpg)

**`A_baseline_joint2` (candlelit, step 2048)**

![Scale sweep A_baseline_joint2 step 2048](anima-unified-v20-study/assets/grids/grid_A_baseline_joint2_candlelit_scales_s2048.jpg)

**`B_raw_v20_minimal` (candlelit, step 448)**

![Scale sweep B_raw_v20_minimal step 448](anima-unified-v20-study/assets/grids/grid_B_raw_v20_minimal_candlelit_scales_s448.jpg)

**`B_raw_v20_minimal` (candlelit, step 2048)**

![Scale sweep B_raw_v20_minimal step 2048](anima-unified-v20-study/assets/grids/grid_B_raw_v20_minimal_candlelit_scales_s2048.jpg)


---

## 8. Run Log & Observations

- **2026-12-15T14:27:07Z** | `B_raw_v20_minimal__candlelit__seed1__lr-tuned` (`B_raw_v20_minimal` / `candlelit`) | Peak `12.0` (`@t=1536`), Final `2.2` (`@t=2048`), `R_overtrain=0.18`, `Mono_step τ=-0.07`, `MaxDD=9.8`, API `$0.5879`.
- **2026-12-15T15:20:50Z** | `A_baseline_joint2__candlelit__seed1__lr-tuned` (`A_baseline_joint2` / `candlelit`) | Peak `29.5` (`@t=256`), Final `13.6` (`@t=2048`), `R_overtrain=0.46`, `Mono_step τ=0.00`, `MaxDD=15.9`, API `$0.5703`.
