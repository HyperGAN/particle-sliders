# Anima Raw ParticleGAN `unified_v20` Slider Study — Living Report

**Last Updated:** 2026-12-16T10:09:54Z  
**Base Branch:** `origin/develop` (`particlegan==0.18.1`, `unified_v20`, RAW weights, `ema_decay=None`)  
**Base Model & Sampler:** `circlestone-labs/Anima:turbo-v1.1`, `512×512`, Euler 10 steps, CFG 1.0, shift 3.0  
**Checkpoints Evaluated:** `t ∈ {64, 128, 256, 448, 768, 1024, 1536, 2048}` (4.5× overtraining, constant LR)

---

## 1. Live Status & Executive Findings

- **Campaign Progress:** `10` completed evaluation receipt(s) (`9/11` planned primary configs completed).
- **Primary Evaluation Cohort:** `openai-decisions:gpt-6-luna (/v1/decisions, continuous probabilities)` (`9` preserved legacy `/v1/chat/completions` receipts in Section 3.3).
- **OpenAI Decision API Budget (`psf-budget-ledger-v1`):** `$8.6804` spent / `$60.00` hard cap (`25102` paid calls).
- **Current Leader (by final overtrained calibrated Composite):** `E_raw_v20_z32` on `candlelit` — Peak `9.1` (`@t=768`), Final `8.7` (`@t=2048`), `R_overtrain=0.96`, `Mono_step τ=0.50`, `MaxDD=3.3`.
- **Overtraining Monotonicity Verdict:** Monotonic / stable under overtraining.

### Executive Study Summary (10 Completed 2048-Step Runs + 6 Pre-Flight Probes)

- **Completed Runs (`10` full 2048-step runs + `6` 128-step preflight LR probes):**
  - **`candlelit` (`9` full 2048-step runs, bit-identical `teacher_cache_sha256 = 2459d8b4...`):** `A_baseline_joint2`, `B_raw_v20_minimal` (`z=4`), `C_raw_v20_N2048` (`z=4`), `D_raw_v20_mog` (`z=4`), **`E_raw_v20_z32` (`z=32`, #1 overall)**, `F_raw_v20_mog_z32` (`z=32`), **`G_raw_v20_mog_N2048_z32` (`z=32`, #2 overall)**, `H1_raw_v20_noprior` (`z=0`), and Wave 6A `E2_raw_v20_z64` (`z=64`).
  - **`bad_intent` (`1` cross-concept generalization run):** `E_raw_v20_z32` (`teacher_cache_sha256 = 8f3b3d65...`).
- **Dual Blinded Judge Cohorts & Tier J2 Confirmatory Audit:**
  - **Primary Cohort (`openai-decisions:gpt-6-luna`, `POST /v1/decisions`):** Exact continuous probability-weighted scores (`$0.10/M` input, `$0` output, 6/6 live qualification on both `candlelit` and `bad_intent`, zero integer quantization). All **10** runs scored in `reports/anima-unified-v20-study/runs_decisions/`.
  - **Preserved Cross-Judge Cohort (`openai:gpt-4.1-mini`, `POST /v1/chat/completions`):** Original 9 runs untouched in `reports/anima-unified-v20-study/runs/` and rendered separately in Section 3.3 (Spearman rank correlation on 8-config `candlelit` calibrated `Y_2048`: **`ρ = +0.690`**).
  - **Tier J2 Confirmatory Pairwise & 256×256 Native Tiles:** 27 order-swapped native 3-way `choice` pairwise matchups (`gpt-6-luna`, calibrated `α*` & fixed `s=1.0`, steps 448 & 2048) + 17 native 256×256 4-tile audits (`tier_j2_decisions/`), alongside preserved legacy `gpt-4.1` Tier J2 (`tier_j2/`).
- **Headline Scientific Conclusions:**
  1. **Zero-special-cases raw `unified_v20` beats `A_baseline_joint2` under 4.5× overtraining once 1D bipolar collapse is broken:** On `candlelit` step 2048 (`gpt-6-luna`), both **`E_raw_v20_z32` (`8.75`, `R_over = 0.96`, `τ = +0.50`, `ρ = 0.95`)** and **`G_raw_v20_mog_N2048_z32` (`8.47`, `R_over = 1.00`, `τ = +0.43`, `MaxDD = 1.17`)** outperform `A_baseline_joint2` (`7.60`, `R_over = 0.75`, `τ = -0.07`). All **five** non-`z=4` raw configs (`E, G, F, H1, E2`) remain overtraining-stable (`R_over = 0.86–1.00`, `s=1.0` `E2`: `R_over = 1.00`, `τ = +0.71` #1, `MaxDD = 0.61` #1), whereas **every `z=4` prior config (`B, C, D`) decays (`R_over = 0.43–0.68`)**.
  2. **Complete two-axis mechanistic law + `z = 4 → 32 → 64` optimum (`z = 32`):** All 8 raw `unified_v20` runs hit upstream `ParticleGAN`'s false-convergence `step_scale = 0.15` lock (`90.4–90.6%` of steps; standalone upstream coverage probes opened in [`HyperGAN/ParticleGAN#748`](https://github.com/HyperGAN/ParticleGAN/pull/748)). At `z = 4`, fake–fake repulsion collapses all particles onto a 1D bipolar `SHARP ↔ DRYWALL` axis (`PC1 = 70–86%`). Raising `z = 32` shatters bipolar collapse (`eff_rank 2.66 → 10.01`, `std(proj_sharp) -3.3×`) while keeping the critic awake with anti-blur separation (`D(T) - D(S_blur) = +0.0352`). Scaling further to `z = 64` (`E2`) drives `std(proj_sharp)` to `-6.0×` (`0.022`) and anti-blur separation to `#1` (`+0.0389`), but doubles unnormalized `[h, z]` energy swamping (`7.20× → 14.87×`), confirming **`z = 32`** as the unnormalized optimum (`E` edges `E2` `4–3` in Tier J2 pairwise).
  3. **On-shell serving beats off-shell Euclidean medoid by `+39%` on `#1` `E_raw_v20_z32`:** Direct `gpt-6-luna` evaluation of sampled on-shell particles (`p00..p02`, `s=1.0`, step 2048) vs Euclidean medoid (`||z_med|| / shell = 0.69×`) raises `E_raw_v20_z32` Composite from **`9.14 → 12.72` (`+39%`, `ΔE +36%`) with zero preservation loss (`0.570 → 0.570`)** and tight `HF = [0.57, 0.70]`.
  4. **Preservation (not overcooking) is the final gap vs `A_baseline_joint2`:** All finalists achieve spotless native 256×256 4-tile quality (`0.987–0.998`), while `A` holds higher continuous preservation (`Pres = 0.86` vs `0.62` for `E` at `α*=0.50`, narrowing calibrated step-2048 pairwise `A vs E` to `2–1` with 5 order flips = near parity, and `6–0` at `s=1.0`).
- **Cumulative Compute & API Spend:**
  - **Colab Compute:** **`187.39 CU`** spent / `6,447.59 CU` starting balance (`6,260.20 CU` remaining, `0` active sessions, local RTX A6000 GPUs untouched).
  - **OpenAI Decision API (`psf-budget-ledger-v1`):** **`$8.6804 / $60.00`** (`25,102 / 60,000` calls across legacy `gpt-4.1-mini`/`gpt-4.1` + full `gpt-6-luna` `/v1/decisions` sweep + Tier J2 + on-shell probe; `$51.32` remaining).
- **Status of Optional Follow-Up Runs (Paused on External Colab Outage):**
  - Optional Wave 6B (`E3_raw_v20_z32_B4_d36`, `B=4, d_lr_mult=36`) and Wave 5A/5B `bad_intent` comparisons (`G`, `A`, `B`) are cleanly paused after a persistent 2.5h Google Colab `HTTP 503` capacity outage across all 4 GPU tiers (`H100`, `A100`, `L4`, `G4`). When Colab capacity recovers, resume in one command each:
  ```bash
  # Optional Wave 6B: E3 (B=4, d_lr_mult=36 on candlelit, H100/A100)
  CUDA_VISIBLE_DEVICES="" /usr/bin/python3 research/anima_raw_v20/colab_launch.py \
    --study-root /nvme/dev/hypergan/runs/anima-unified-v20-study run \
    --configs E3_raw_v20_z32_B4_d36 --concept candlelit \
    --teacher-cache-tar /nvme/dev/hypergan/runs/anima-unified-v20-study/teacher_caches/candlelit.tar.gz \
    --gpu H100 --fallback-gpu A100 --workers 1 --max-minutes 220

  # Optional Wave 5A-G: G on bad_intent (L4, exports canonical bad_intent.tar.gz for Wave 5B A/B)
  CUDA_VISIBLE_DEVICES="" /usr/bin/python3 research/anima_raw_v20/colab_launch.py \
    --study-root /nvme/dev/hypergan/runs/anima-unified-v20-study run \
    --configs G_raw_v20_mog_N2048_z32@tuned --concept bad_intent --save-teacher-cache-tar \
    --gpu L4 --workers 1 --max-minutes 220
  ```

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

## Pure `unified_v20` Fidelity Audit

Line-by-line audit of upstream `ParticleGAN 0.18.1` (`e66de964`) against `packages/particle-sliders-core/src/particle_sliders/{engine.py,raw_v20_game.py}` + `HyperGAN/src/hypergan/backend.py`, verified directly against Wave 1 `B_raw_v20_minimal@tuned` (`FULL002048.pt`, `train_log.jsonl`, `RAW000064..RAW002048`):

**Verdict: Zero missing-hook bugs in our slider host (`engine.py` / `raw_v20_game.py` / `backend.py`).** Every active `unified_v20` Law 2/4/5 mechanism fired faithfully across all 2048 steps. The `B@tuned` `448 → 2048` low-frequency drywall washout (`vel_cos 0.202 → 0.052`, `orth_rms 0.068 → 0.232`, `hf_ratio 0.97 → 0.22`) is driven by an **intrinsic upstream `unified_v20` interaction with high-D `B=2` direct velocity matching (`||N_0 - N_1|| = 13.7× ||T - N||`)**, compounded by a **false-convergence `step_scale = 0.15` lockdown at step 194 (`90.6%` of training)**.

### Upstream `unified_v20` Fidelity Scorecard (`B_raw_v20_minimal@tuned`, 2048 Steps)

| Mechanism | Status | Exact Verification (`FULL002048.pt` & Upstream Source) |
| :--- | :---: | :--- |
| **Law 4 Polar Express / Schatten-6 (`UnifiedV20Optimizer`)** | **EXACT MATCH (Active)** | Both `opt_g` and `opt_d` are `UnifiedV20Optimizer` (`unified_v20_equil` + `unified_prior`); `opt_d._conv_layouts` covers all 3 `Conv2d` layers; `backward_with_protected(g_adv, prior_loss)` (`direction_blend=True`) and sparse `set_sampled_rows(prior.z, idx)` active (`256/256` rows updated). |
| **Law 2.1/2.2 Born-Infeld R1/R2 + Gauge + Amortized D-Action** | **EXACT MATCH (Active)** | `UnifiedV20CriticPenalty` (`reg_every=1`, `ebi_beta=12.0`, `input_domain="auto"`) fired on `2048/2048` steps (`d_pen` mean `5.25e-5`, max `9.46e-4`; `ema_grad_sq` `8e-6 → 1.08e-3 → 4.08e-4`; `d_amort_count` active `1523/2048` steps; `chord_phase` active). |
| **Law 5 `_FP32ReadoutForward` + Critic Capture Hooks** | **EXACT MATCH (Active)** | `critic.head.forward` is `_FP32ReadoutForward` (`critic.py:1967`); pre/post hooks bound; `critic._unified_v20_record is loss.record is opt_d.record`; critic/adapter leaves run in pure FP32. |
| **Prior Policy (`apply_prior_policy` + `UnifiedV20PriorRegularizer`)** | **EXACT MATCH (Active)** | `make_optimizers` registers `moment_tether_{mean,covariance,count}` (`recipes.py:2959`); `make_prior_regularizer(prior=prior)` runs `weight=0.02` against full `prior.z` (avoiding `N=2048, B=2 <= min_dof(4)` zeroing). |
| **`UpdatePolicy` / Pullback / Simplicial Manifold** | **EXACT MATCH (Upstream No-Op)** | Disabled by upstream `unified_v20` defaults (`input/output_noise=0`, `serve_average=0`, `lr_floor=1.0`); pullback (`dim <= 64`) and simplicial (`conditioned=True` / `dim > 1024`) are gated off upstream. |
| **Law 2.3 ADA Anti-Memorization (`p_mem`, `ema_rt`, Stage-2 R1)** | **UPSTREAM BYPASS** | `loss.py:4123` (`if ... and not eff_cont_cond`) explicitly skips margin/memorization tracking on all continuous-conditioned fibers (`p_mem=0`, `ema_rt=0`, `margin_initialized=False` on `2048/2048` steps in both `A` and `B`). |
| **Law 2.4 ETC Tangent Convolution (`prepare_step_etc`)** | **UPSTREAM BYPASS** | `engine.py:724` calls `prepare_step_etc(d_real)`, but `critic.py:1202` hard-gates ETC on `batch_size >= 6` (`half >= 3`) AND `p_mem > 0` → 100% no-op at `B=2`. |
| **Law 3 CondFiber Bank + EB Drift Deconfliction** | **UPSTREAM BYPASS** | `bank.py:21-22` caps the fiber bank at `d_c <= 32, dim <= 256` (`dim = 65536` → `unified_v20_cond_strata = 0` all 2048 steps), falling back to bare hollow-diagonal IMQ CMMD (`loss_imq`). |
| **Law 4 Generator Secant Trust Band & Thermal Cooling** | **UPSTREAM BYPASS** | `optimizer.py:3795` disables `gen_probe_active` whenever `is_cond_fiber=True` (`thermal_scale = 1.0` all 2048 steps). |

### Smoking Gun (`FULL002048.pt`): False-Convergence `step_scale = 0.15` Lockdown

1. **Why `B@tuned` locked into `step_scale = 0.15` at step 194**: Upstream `unified_v20` throttles LR via `r_imq = (2·psi_xy - psi_xx - psi_yy) / psi_yy` (`s_hi = 0.050`, `s_lo = 0.026 → step_scale = 0.15`; `loss.py:3889-3908`, `optimizer.py:3994-4002`). In `direct` velocity mode (`x_real = T`), cross-prompt neutral spread `||N_0 - N_1|| = 1.265` is **`13.7×` larger than the edit `||T - N|| = 0.0926`** (`186×` in squared norm), so `r_imq ≈ 0.003 << 0.026` **even at initialization**!
   - In **`B_raw_v20_minimal@tuned`**: `cond_ema = 0.00324`, locking `step_scale = 0.15` at **step 194** for **`90.6%` of training (`1855/2048` steps)** — throttling `d_lr` from `0.009 → 0.00135` right as `PlainNormlessCritic` began waking up.
   - In **`A_baseline_joint2@tuned`** (noise-residual target `sigma = 0.15`): `psi_yy` stays noise-scale (`cond_ema = 0.0408`), spending only `28.2%` at `0.15` and finishing awake at `step_scale = 0.719`.
2. **Coherent low-frequency drywall smoothing (`448 → 2048`)**: Probed directly on `B@tuned`'s step-2048 critic (`FULL002048.pt`), `||g_cot|| / ||g_rel|| = 3.44×` with near-zero critic orthogonal suppression (`cos(-g_rel, orth) = -0.0068`). Dominated by `B=2` `direct` `cond_ot` pairing `S(prompt_0)` against `T(prompt_1)` (`cos(d, orth_indep) = -0.012`), `G` coherently amplified a single warm-average direction across `448 → 2048` (`cos(du_{448→1024}, du_{1024→2048}) = +0.558`, `up_s1 +62%`), smoothly washing out stone/arch detail (`hf_ratio 0.97 → 0.22`) while staying completely free of HF frying (`art <= 0.094`, `0/8` structural fails).
3. **Implications for Upstream `ParticleGAN` & Wave 4 Slot `H`**:
   - *Upstream `ParticleGAN` opportunities* (standalone CPU coverage probes opened in [`HyperGAN/ParticleGAN#748`](https://github.com/HyperGAN/ParticleGAN/pull/748)): (i) scale `r_imq` relative to conditional edit variance rather than raw `||c_0 - c_1||` so continuous high-D conditioning does not falsely trip `step_scale = 0.15`, and (ii) extend `observe_margin_and_scale` / `p_mem` to continuous-conditioned fibers.
   - *Zero-code Wave 4 Slot `H` causal ablations*: Primary test **`H1_raw_v20_noprior@tuned`** (`prior_kind="none"`, deterministic LoRA under 100% raw `unified_v20` + `PlainNormlessCritic` + `SharedDirectMLP(h)`) to directly isolate whether removing unconditioned random-`z` bipolar splitting stops drywall washout cleanly; secondary critic-throttle probe with `--batch-size 4 --d-lr-mult 36` to test breaking the `step_scale = 0.15` lockdown separately.

### Wave 2 Forensic Caveat: Universal Bipolar `U1` Mode & Medoid Sign-Flip

**Critical scientific caveat for Wave 2 (`B_N256` vs `C_N2048` vs `D_mog`):** Although `D_raw_v20_mog@tuned` leads all raw `unified_v20` runs on medoid metrics (`Cal Peak 16.72`, `Y_2048 = 9.29`, `Pres = 0.66`, `vel_cos = 0.185`, `hf_ratio = 1.12`), a read-only SVD + particle-cloud audit (`FULL002048.pt`, `RAW000064..RAW002048`, and `p00..p02` PNGs) proves **`MoG` did NOT cure drywall washout across the particle cloud — all three direct-prior runs developed the exact same 1D bipolar `SHARP/OVERCOOKED ↔ DRYWALL` mode in `z`-space, and `D_mog`'s apparent medoid win is a symmetry-breaking sign flip:**

- **Same `step_scale = 0.15` regime & same 2 orthogonal weight modes (`U1`, `U2`) across `B`, `C`, `D`**: All three locked into `step_scale = 0.15` at step `193–196` (`90.5–90.6%` of training). SVD of the stacked 224-layer `UP.weight` at step 2048 recovers the identical common lighting mode `U2` (`σ2 = 2.42–2.78`, `|cos(U2_C, U2_D)| = 0.712`) and the identical 1D bipolar texture-gain axis `U1` (`σ1 = 3.44 [B] / 3.74 [C] / 4.21 [D]`, `|cos(U1_C, U1_D)| = 0.726`, `79–81%` late-half DiT / `73%` `to_v + to_out.0`), capturing **`69.8%` (`B`), `78.7%` (`C`), and `85.7%` (`D`)** of all latent variance across the `N` particles. Under `step_scale = 0.15` critic throttling (`||g_cot|| / ||g_rel|| = 2.4–3.4×`), `unified_v20_conditional_loss`'s off-diagonal fake–fake repulsion (`-0.5·w_imq[0,1]·psi_xx`) pushes unconditioned random `z ~ prior` draws apart along Anima's highest-leverage texture-gain axis.
- **Nearly identical sharp-side cloud fraction, flipped medoid sign (`t = 2048`, `candlelit-test-00`)**:

| Config (`lr-tuned`) | Sharp Cloud Frac | Full-Cloud `RMS\|\|v(z)-v_mean\|\|` | Medoid `U1` Proj & Pixel `hf_lap` | `p00..p02` Particle Proof (`s = 1.0`) |
| :--- | ---: | ---: | :--- | :--- |
| **`B_raw_v20_minimal`** (`N=256`) | `62.9%` | `0.205` | `p081` at `-0.44σ` — **drywall** (`hf_lap = 0.46`) | `p00` at `+0.78σ` (**crisp dark bricks**, `hf_lap = 1.77`) |
| **`C_raw_v20_N2048`** (`N=2048`) | `70.5%` | `0.250` | `p461` at `-0.31σ` — **drywall** (`hf_lap = 0.48`) | `p01` sharp golden bricks (`2.07`); `p00` at `+0.93σ` (**deep-fried gold**, `3.07`) |
| **`D_raw_v20_mog`** (`N=400`, MoG) | `61.3%` | **`0.272`** *(highest!)* | `p081` at **`+0.26σ`** — **razor-sharp bricks** (`hf_lap = 1.19`) | **`p00` (`-0.38σ`, `0.49`) & `p02` (`-0.51σ`, `0.36`) are COMPLETE DRYWALL WASHOUT** |

- **Why `p081` flipped sign & why `C`'s `d_adv` dropped (`0.418`)**: `D_mog`'s extra `sigma * eps` RNG draws shifted the early `z` stream so `+U1_sharp` broke symmetry to `-Vt0[0]` (`cos = -0.894`) instead of `+Vt0[0]` (`+0.794 [B] / +0.626 [C]`), placing `p081` on the sharp pole and `p00`/`p02` on the drywall pole (which also made `D`'s 3-particle `[p00, p01, p02]` `spread_l1 = 0.058` look artificially tight even though full-cloud spread `0.272` is largest in `D`). In `C_N2048`, the heavy 2048-draw Gaussian tail (`max||z|| = 5.49`, `max||v(z)|| = 1.073`, `fast_rms = 1.885` = `5.5× B`) threw tail particles like `p00` (`hf_lap = 3.07`) off-manifold where even the throttled critic could separate fakes (`d_adv min = 0.418`, `d_pen_max = 0.0091`), while hurting early `SharedDirectMLP` alignment (`vel_cos = 0.110` by step 128).
- **Evaluation lesson**: Medoid-only scoring can mask bipolar particle-cloud collapse whenever the medoid happens to sit on the sharp side of `U1`; all direct-prior configs must be checked alongside individual particle renders (`p00..p02`) and full-cloud spread.

![Forensic Proof: Universal Bipolar U1 Mode and Medoid Sign-Flip at Step 2048](anima-unified-v20-study/assets/grids/grid_forensic_u1_bipolar_s2048.jpg)

### Wave 3 Forensic Finding: `z = 32` Breaks 1D Bipolar Collapse (and Reveals 32-D Shell / `[h, z]` Scaling)

Read-only SVD + particle-cloud audit of Wave 3 `E_raw_v20_z32` (`particles, N=256, z=32`) and `F_raw_v20_mog_z32` (`mog, N=400, z=32`) vs Wave 1–2 `z = 4` runs (`B`, `C`, `D`) at step 2048:

- **`z = 32` decisively shattered the 1D bipolar `SHARP ↔ DRYWALL` collapse** — even though both `E` and `F` still hit the identical `step_scale = 0.15` lock (`step 195–196`, `90.5%` of steps, `cond_ema = 0.00259 / 0.00333`):
  - **Latent-cloud `v(z)` effective rank jumped `4–5.5×`**: `eff_rank(v(z))` rose from `2.66 (B) / 2.20 (C) / 1.85 (D)` → **`10.01 (E) / 10.21 (F)`** (out of 16 bottleneck dims), while `PC1` variance dropped from **`69.8% / 78.7% / 85.7%` → `24.4% (E) / 26.4% (F)`**.
  - **`UP.weight` `U1` inverted from bipolar texture-gain to common lighting mode**: `s1/s2` flattened to `1.18 (E) / 1.23 (F)` (vs `1.24–1.75` in `z=4`), `U1` became orthogonal to `B/C/D`'s `SHARP ↔ DRYWALL` axis (`|cos(U1, ax_sharp)| = 0.008 [E] / 0.051 [F]` vs `0.754–0.876` in `z=4`), and full-cloud `SHARP ↔ DRYWALL` spread `std(proj_sharp)` collapsed **`3.3–5.5×`** (`0.133–0.220` → **`0.040`** in both `E` and `F`).
  - **Zero drywall washout and zero deep-fry across all sampled particles (`medoid`, `p00`, `p01`, `p02`)**: With 32 isotropic `z` inputs, `cond_ot`'s off-diagonal `-0.5·w_imq·psi_xx` repulsion distributes across `~10` orthogonal bottleneck directions instead of funneling into Anima's 1D texture-gain mode (`F` heldout `hf_lap`: `med=0.79, p00=0.96, p01=1.10, p02=0.68`; `E`: `0.58, 0.57, 0.58, 0.70` with intact illuminated bricks and dark chiaroscuro corridor; `F` `p01` produces clean golden candlelit diversity at `hf_lap = 1.10`).
- **Why `z = 32` medoid diluted `ΔE` (`vel_gain = 0.288` in `F` vs `0.377` in `D_mog4`) — three compounding 32-D geometry effects**:
  1. **`7.3×` `z`-over-`h` input-energy swamp in `SharedDirectMLP([h, z])`**: Widening `net.0` (`in_dim = 20 → 48`) shrank Kaiming `||w0h||` (`10.3 → 6.62`) while 32 unit-std `z` dims raised `E[||W0z·z||^2]` `3.3×`, pushing `z/h` pre-activation energy from **`0.79–0.92×` (`z = 4`) → `7.20× (E) / 7.32× (F)`** and nearly halving content-conditioned variation `h_var@med` (`h/const = 0.39–0.45 → 0.26–0.27`).
  2. **32-D Gaussian shell concentration & off-shell Euclidean medoid shrinkage**: Training particles concentrate on the thin shell `||z|| ≈ 5.60`, whereas nearest-to-origin Euclidean `medoid` (`||z_med|| = 3.85–3.92`) sits **`30%` inside the shell**, shrinking radial-homogeneous LeakyReLU output norm to **`0.75×`** of typical on-shell cloud particles (`||v_med|| = 0.439` vs cloud median `0.588` in `F`, halving `proj_common` to `0.190` vs `0.442` in `D`; on-shell `F` `p01` at `||z|| = 6.24` has full lighting strength at `s = 1.0`, matching why `F`'s calibrated peak selected `α* = 1.50`).
  3. **Quietest critic in `F_mog32` (explaining `E_z32 = 20.8` vs `F_mog32 = 2.8` at step 2048)**: Multi-rank `z = 32` + `10.6×` larger MoG `sigma` (`0.1366` vs `0.0129`) eliminated tail outliers (`max||v|| = 0.851`, `fast_rms = 0.181`), leaving `F`'s critic quietest (`d_adv = 1.003`, `4` steps `< 0.80` vs `30 [E] / 100 [D] / 113 [C]`, `||g_rel|| = 0.56× D`) and keeping `F`'s medoid `ΔE` weak (`+0.03` at `α* = 0.50`, `+0.09` at `s = 1.0`). By contrast, **`E_raw_v20_z32` (`particles`, `sigma = 0`)** kept `7.5×` more critic-awake steps (`30` steps `< 0.80`), steadily built dramatic chiaroscuro candlelight (`ΔE = +0.28`, `Pres = 0.73` at `α* = 1.00`), and **overtook `A_baseline_joint2` (`13.6`) at step 2048 with `Y_2048 = 20.8` (`+52.9%`), `R_overtrain = 1.00`, and `Mono_step τ = +0.47` (`+0.57` at `s = 1.0`)**.
- **Design takeaway**: `z = 32` solves 1D bipolar collapse cleanly and achieves the first raw `unified_v20` win over `A_baseline_joint2` at step 2048 (`E_raw_v20_z32`), while pointing to two concrete future `DirectPriorAdapter` improvements for `z = 32`: (a) normalize `[h, z]` energy before concatenation so `z` does not swamp `h` by `7.3×`, and (b) evaluate on-shell representative particles (`||z|| ≈ sqrt(z_dim)`) rather than the off-shell Euclidean medoid in high `z_dim`.

![Wave 3-4 Proof: All z=32 Runs Break 1D Bipolar Collapse Across Particles at Step 2048](anima-unified-v20-study/assets/grids/grid_forensic_z32_particles_s2048.jpg)

### Wave 4 Forensic Synthesis (`G_raw_v20_mog_N2048_z32` & `H1_raw_v20_noprior`): Complete 2-Axis Causal Law

Auditing Wave 4 (`G` and `H1`) completes the 7-config raw `unified_v20` mechanistic picture (all 7 raw runs hit the identical `step_scale = 0.15` lock at step `193–196` for `90.4–90.6%` of training):

1. **`G_raw_v20_mog_N2048_z32` (`mog, N=2048, z=32`) — High-rank `z = 32` stability PLUS an awake anti-blur critic**:
   - **Lowest `SHARP ↔ DRYWALL` spread of all 6 particle runs**: `eff_rank(v(z)) = 9.11` (`PC1 = 32.9%`, `|cos(U1_G, ax_sharp)| = 0.047`), `std(proj_sharp) = 0.034` (vs `0.040` in `E`/`F` and `0.133–0.220` in `B`/`C`/`D`).
   - **Why `G` surged (`Y_2048 = 14.4`, `R_over = 1.00`, `Pres = 0.84`, `Mono_scale ρ = 0.80` #1 overall, `MaxDD = 6.6` #1 lowest, `s=1.0` Peak `17.8` at step 1024) while `F` (`mog, N=400, z=32`) slept (`Y_2048 = 2.8`)**: `N = 2048` (`5.1×` sparser row visits, heavier tail `max||z|| = 8.19`, smaller calibrated `sigma = 0.1269`) raised extreme-tail norm `max||v(z)|| = 0.968` (`+14%` vs `F` `0.851`) *without* triggering `C`'s 1D deep-fry (`z = 32` keeps `std(proj_sharp) = 0.034`), waking `G`'s critic to **`1.80×` `F`'s gradient strength** (`d_tail = 0.950`, `41` steps `< 0.80` vs `4` in `F`, `ema_grad_sq = 3.5× F`, `||g_rel|| = 0.00998` — highest of all `z = 32` runs).
   - **Standout anti-blur critic finding across all 7 runs**: **`E_raw_v20_z32` and `G_raw_v20_mog_N2048_z32` are the ONLY two runs whose critics learned strong real-vs-blur separation** (`D(T) - D(S_blur) = +0.0352 [E] / +0.0272 [G]`, `cos(-g_rel, blur) = -0.0167 [E] / -0.0119 [G]`, vs `+0.0002 [H1]`, `+0.0110 [D]`, `+0.0132 [F]`).
2. **`H1_raw_v20_noprior` (`prior_kind = "none"`, `z = 0`) — Completes the causal triangle**:
   - **Why `H1` eliminated drywall washout and beat `A_baseline_joint2` at step 2048 (`Y_2048 = 14.5` #2 overall, `R_over = 1.00`, `Mono_step τ = +0.55`, `HF = 0.86`, `Mono_scale ρ = 0.78`)**: Zero random `z` eliminates `-0.5·w_imq·psi_xx` bipolar splitting, yielding the flattest, highest-rank `UP.weight` (`s1/s2 = 1.06`, `eff_rank(UP) = 14.73/16`, `|cos(U1, ax_sharp)| = 0.049`) and `3.5×` stronger content-conditioned `h`-pathway (`z/h_E = 0.00×`, `h/c = 0.93`).
   - **Why `H1` (`14.5`, `s=1.0: 8.9`, `vel_cos = 0.056`) still trailed `E_z32` (`20.8`, `s=1.0: 20.8`)**: Without stochastic particle exploration around `G(x)`, `H1` had the quietest critic of all 7 runs (`d_tail = 1.017`, `0` steps `< 0.80`, `||g_rel|| = 0.00544`, `D(T) - D(S_blur) = +0.0002`), letting `cond_ot` dominate (`cot/rel = 43.1×`, `||UP||_F = 10.24`).
3. **Complete Two-Axis Design Law (All 8 `candlelit` Runs)**:
   - Winning raw `unified_v20` sliders under 4.5× overtraining require **both** (a) breaking 1D bipolar `U1` collapse (`z = 32` high-rank dispersion or `z = 0`) **and** (b) keeping the `step_scale = 0.15`-throttled critic awake with anti-blur signal via high-rank stochastic exploration. All three configs satisfying (a) beat `A_baseline_joint2` (`13.6`, `R_over = 0.46`) at step 2048 with **`R_overtrain = 1.00`** (`E_raw_v20_z32 = 20.8`, `H1_raw_v20_noprior = 14.5`, `G_raw_v20_mog_N2048_z32 = 14.4`), and the two configs satisfying **both (a) and (b)** (`E_z32` and `G_mog_N2048_z32`) combine anti-blur critic learning, zero bipolar collapse, and high-rank multimodal particle diversity.

### Wave 6A Forensic Completion (`E2_raw_v20_z64`): Complete `z = 4 → 32 → 64` Scaling Law

Read-only SVD + critic probe on `E2_raw_v20_z64` (`z=64`, `particles, N=256, lr-tuned, t=2048`) completes the controlled `z_dim` sweep (`B_z4` vs `E_z32` vs `E2_z64`):

| Metric (`t = 2048`, `N = 256`, `particles`) | `B_z4` (`z = 4`) | `E_z32` (`z = 32`) | `E2_z64` (`z = 64`) |
| :--- | ---: | ---: | ---: |
| `step_scale = 0.15` lock (`%@0.15`) | `196 (90.5%)` | `196 (90.5%)` | `194 (90.6%)` |
| `eff_rank(v(z))` (of 16) / `PC1, PC2` | `2.66` (`69.8%, 17.8%`) | `10.01` (`24.4%, 20.0%`) | **`10.35`** (`30.4%, 14.2%`) |
| `\|cos(U1, ax_sharp)\|` / `\|cos(PC1, ax_sharp)\|` | `0.754 / 0.763` | `0.008 / 0.385` | **`0.001 / 0.066`** |
| `std(proj_sharp)` (`SHARP ↔ DRYWALL`) | `0.133` | `0.040` (`-3.3×`) | **`0.022`** (`-6.0×`, #1 lowest) |
| `UP` `s1/s2` / `eff_rank(UP)` / `\|\|UP\|\|_F` | `1.24` / `13.68` / `7.87` | `1.18` / `14.15` / `6.63` | `1.42` *(common `U1`)* / `13.92` / `6.53` |
| `MLP` `z/h` energy (`E_z / E_h`) | `0.79×` (`E_h = 28.55`) | `7.20×` (`E_h = 11.59`) | **`14.87×`** (`E_h = 6.85`, `-4.2×` vs `z=4`) |
| `h_amb@med` (`h/const`) / `d64(\|\|w0h\|\|)` | `0.211 (0.44)` / `0.544` | `0.118 (0.26)` / `0.269` | **`0.072 (0.16)`** / `0.187` |
| `\|\|z_med\|\| / shell` (`\|\|v_med\|\| / cloud`) | `0.38/1.68 = 0.23× (0.90×)` | `3.85/5.56 = 0.69× (0.76×)` | `6.41/7.94 = 0.81× (0.81×)` |
| `d_tail` (`<0.80` steps, `d_pen_max`) | `1.001` (`0`, `0.00095`) | `0.958` (`30`, `0.00314`) | `0.963` (`27`, `0.00240`) |
| `\|\|g_rel\|\|` / **`D(T) - D(S_blur)`** (`cos_b`) | `0.00792` / `-0.0151` | `0.00893` / **`+0.0352`** (`-0.0167`) | `0.00836` / **`+0.0389`** (`-0.0165`, **#1**) |
| `\|\|v_mean\|\|` / `proj_E(med)` | `0.502` / `0.089` | **`0.580` / `0.443`** | `0.527` / `0.306` (`-31%` vs `E`) |

- **Why `E2_z64` hit `#1` fixed-scale monotonicity (`s=1.0 τ = +0.71, R_over = 1.00, MaxDD = 0.61`, `tile_quality = 0.990`)**: `z = 64` achieved the highest latent dispersion (`eff_rank = 10.35`), reduced bipolar `SHARP ↔ DRYWALL` spread by `6.0×` (`0.022`), aligned `UP` `U1` cleanly with `E_z32`'s common mode (`cos = +0.726`), and kept the critic awake (`27` steps `<0.80`) with the **strongest anti-blur separation of all 8 raw configs (`D(T) - D(S_blur) = +0.0389`)**.
- **Why `z = 32` (`E`) remains the unnormalized optimum (`E` vs `E2` pairwise `4–3`, `proj_E(med) = 0.443` vs `0.306`)**: Tighter `chi_64` shell concentration actually *improved* the medoid shell ratio (`0.81×` vs `0.76×` at `z=32`), isolating **unnormalized `[h, z]` energy swamping (`7.20× → 14.87×`, cutting `h/const` from `0.26 → 0.16`)** as the exact mechanism behind `z = 64`'s diminishing returns!

### Direct `gpt-6-luna` Verification: On-Shell Particles (`p00..p02`) vs Off-Shell Euclidean Medoid (`t = 2048, s = 1.0`)

Blinded `openai-decisions:gpt-6-luna` evaluation (`reports/anima-unified-v20-study/onshell_vs_medoid_s2048.json`, `$0.0105` incremental cost, 2 heldout particle cases × 3 sampled particles `p00..p02` vs Euclidean medoid at `s = 1.0`) directly validates both the bipolar `z = 4` sign-flip and the high-D off-shell medoid dilution prediction:

| Config (`lr-tuned`, `candlelit`, `t=2048, s=1.0`) | Medoid Comp | Medoid `ΔE` | Medoid `Pres` | Medoid `HF` | On-Shell Mean Comp | On-Shell `ΔE` | On-Shell `Pres` | On-Shell `HF` (`[min, max]`) | `ΔComp` (On-Shell − Med) | `Δ(ΔE)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `B_raw_v20_minimal` (`z=4`) | `0.00` | `-0.059` | `0.095` | `0.42` | `2.17` | `+0.058` | `0.348` | `1.08` (`[0.56, 1.86]`) | `+2.17` | `+0.116` |
| `C_raw_v20_N2048` (`z=4`) | `0.69` | `+0.009` | `0.180` | `0.43` | `2.64` | `+0.184` | `0.237` | `2.19` (`[1.56, 3.34]`) | `+1.95` | `+0.175` |
| `D_raw_v20_mog` (`z=4`, sign-flipped) | `3.83` | `+0.085` | `0.490` | `1.09` | `3.86` | `+0.058` | `0.370` | `0.58` (`[0.34, 0.92]`) | `+0.03` | `-0.028` |
| **`E_raw_v20_z32`** (`z=32`, #1) | `9.14` | `+0.161` | `0.570` | `0.53` | **`12.72`** | **`+0.219`** | **`0.570`** | **`0.62` (`[0.57, 0.70]`)** | **`+3.59` (`+39%`)** | **`+0.058`** |
| `F_raw_v20_mog_z32` (`z=32`) | `7.58` | `+0.193` | `0.330` | `0.88` | `4.37` | `+0.213` | `0.242` | `0.90` (`[0.65, 1.15]`) | `-3.20` | `+0.021` |
| `G_raw_v20_mog_N2048_z32` (`z=32`, #2) | `8.24` | `+0.151` | `0.525` | `0.81` | `8.08` | `+0.166` | `0.450` | `0.60` (`[0.36, 0.84]`) | `-0.16` | `+0.015` |
| `E2_raw_v20_z64` (`z=64`) | `2.59` | `+0.070` | `0.325` | `0.84` | `3.40` | `+0.128` | `0.282` | `0.52` (`[0.44, 0.67]`) | **`+0.81` (`+31%`)** | **`+0.058`** |

- **All four high-D (`z >= 32`) runs gain `ΔE` on-shell (`+0.015` to `+0.058`)** while holding tight, collapse-free `HF` bands; on `#1` **`E_raw_v20_z32`**, on-shell particle serving lifts Composite by **`+39%` (`9.14 → 12.72`) with identical preservation (`0.570`)** and rock-tight `HF ∈ [0.57, 0.70]`.
- **All three `z = 4` runs confirm bipolar collapse quantitatively:** `B`/`C` medoids sit on the drywall pole (`HF = 0.42–0.43`) while random particles swing wildly (`[0.56, 1.86]` and deep-fried `[1.56, 3.34]`), whereas `D`'s sign-flipped medoid sits on the sharp pole (`HF = 1.09`) while its random particles collapse back to drywall (`mean HF = 0.58`, `ΔE -0.028`, `Pres -0.120`).

---

## 2. Experiment Matrix & Frozen Provenance

| Wave | Config ID | Concept | Status | Formulation / Knobs | Prior | Teacher Cache SHA | GPU | Wall (min) | Purpose |
| :---: | :--- | :--- | :---: | :--- | :--- | :--- | :--- | ---: | :--- |
| 1 | `A_baseline_joint2` | `candlelit` | **completed** | Joint2Game (softmax router, sigma=0.15, 20-iter SN antisym critic) | Table [256, 4] (dense softmax) | `2459d8b41e22` | NVIDIA A100-SXM4-40GB | 199.0 | Current origin/develop Anima baseline |
| 1 | `B_raw_v20_minimal` | `candlelit` | **completed** | RawV20Game (zero special cases, plain norm-less critic, sigma=0) | particles, N=256, z=4, sigma_rel=0.0 | `2459d8b41e22` | NVIDIA L4 | 136.7 | Simplest zero-special-cases raw unified_v20 baseline |
| 2 | `C_raw_v20_N2048` | `candlelit` | **completed** | RawV20Game (plain norm-less critic) | particles, N=2048, z=4, sigma_rel=0.0 | `2459d8b41e22` | NVIDIA A100-SXM4-40GB | 133.8 | Knob 1: 8x more particles (sparse row updates) |
| 2 | `D_raw_v20_mog` | `candlelit` | **completed** | RawV20Game (plain norm-less critic) | mog, N=400, z=4, sigma_rel=0.025 | `2459d8b41e22` | NVIDIA L4 | 138.1 | Knob 2: native ParticleGAN MoG prior |
| 3 | `E_raw_v20_z32` | `bad_intent` | **completed** | RawV20Game (plain norm-less critic) | particles, N=256, z=32, sigma_rel=0.0 | `8f3b3d65228c` | NVIDIA L4 | 166.6 | Knob 3: 8x larger latent z_dim |
| 3 | `E_raw_v20_z32` | `candlelit` | **completed** | RawV20Game (plain norm-less critic) | particles, N=256, z=32, sigma_rel=0.0 | `2459d8b41e22` | NVIDIA H100 80GB HBM3 | 68.8 | Knob 3: 8x larger latent z_dim |
| 3 | `F_raw_v20_mog_z32` | `candlelit` | **completed** | RawV20Game (plain norm-less critic) | mog, N=400, z=32, sigma_rel=0.025 | `2459d8b41e22` | NVIDIA H100 80GB HBM3 | 71.4 | Combo 1: MoG + larger z_dim |
| 4 | `G_raw_v20_mog_N2048_z32` | `candlelit` | **completed** | RawV20Game (plain norm-less critic) | mog, N=2048, z=32, sigma_rel=0.025 | `2459d8b41e22` | NVIDIA L4 | 133.0 | Combo 2: MoG + more particles + larger z_dim |
| 4 | `H1_raw_v20_noprior` | `candlelit` | **completed** | RawV20Game (plain norm-less critic, deterministic LoRA) | none (ablation control) | `2459d8b41e22` | NVIDIA L4 | 124.9 | Control ablation: isolates direct-prior vs norm-less critic |
| 4 | `H2_raw_v20_sigma015` | `candlelit` | queued | RawV20Game (plain norm-less critic, noise_sigma=0.15) | particles, N=256, z=4, noise_sigma=0.15 | — | — | — | Control ablation: isolates noise-residual injection |
| 6 | `E2_raw_v20_z64` | `candlelit` | **completed** | RawV20Game (plain norm-less critic) | particles, N=256, z=64, sigma_rel=0.0 | `2459d8b41e22` | NVIDIA L4 | 133.0 | Wave 6 follow-up: scale z_dim 4 -> 32 -> 64 (upper <=64 edge) |
| 6 | `E3_raw_v20_z32_B4_d36` | `candlelit` | queued | RawV20Game (plain norm-less critic, B=4, d_lr_mult=36) | particles, N=256, z=32, sigma_rel=0.0 | — | — | — | Wave 6 follow-up: 3.1x cond_ot pull + awake D past step_scale=0.15 |

---

## 3. Main Leaderboard

**Primary Metric:** `CaseScore(c, s) = 100 * max(0, E_on - E_off) * Q`, where `Q = min(1 - A_overcook, max(0, 1 - max(0, A_overcook - A_off)/0.35), matched_scene, identity_preserved, background_preserved, 1[struct=pass])`. Calibrated `α*` is selected exclusively on the 4-case `search` split (zero heldout leakage) and frozen for the 8-case `heldout` split.

### 3.1 Calibrated Operating Point (`α*` Frozen From `search`)

| Config | Concept | Peak (`@t`) | `@448` | `@2048` | `R_over` | `MaxDD` | `Mono_step τ` | `T_80` | `AULC` | `Mono_scale ρ` | `ΔE` | `1-Art` | `Preserv` | `Pass%` | `α* (448/final)` | `α* drift` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `E_raw_v20_z32` | `bad_intent` | 3.3 (`448`) | 3.3 | 2.4 | 0.73 | 2.5 | 0.43 | 448 | 1.3 | 0.43 | 0.03 | 0.95 | 0.63 | 100% | 1.00 / 0.25 | 4.00 |
| `E_raw_v20_z32` | `candlelit` | 9.1 (`768`) | 6.6 | 8.7 | 0.96 | 3.3 | 0.50 | 768 | 6.7 | 0.95 | 0.14 | 0.96 | 0.62 | 100% | 0.50 / 0.50 | 3.00 |
| `G_raw_v20_mog_N2048_z32` | `candlelit` | 8.5 (`2048`) | 3.9 | 8.5 | 1.00 | 1.2 | 0.43 | 2048 | 3.5 | 0.91 | 0.30 | 0.90 | 0.31 | 100% | 0.25 / 1.00 | 4.00 |
| `A_baseline_joint2` | `candlelit` | 10.1 (`448`) | 10.1 | 7.6 | 0.75 | 2.8 | -0.07 | 64 | 7.6 | 0.90 | 0.08 | 0.96 | 0.86 | 100% | 1.00 / 0.50 | 2.00 |
| `F_raw_v20_mog_z32` | `candlelit` | 5.4 (`2048`) | 3.7 | 5.4 | 1.00 | 0.8 | 0.43 | — | 3.0 | 0.78 | 0.06 | 0.96 | 0.83 | 100% | 0.25 / 0.25 | 2.00 |
| `H1_raw_v20_noprior` | `candlelit` | 5.4 (`2048`) | 4.3 | 5.4 | 1.00 | 2.8 | 0.64 | — | 2.3 | 0.75 | 0.13 | 0.95 | 0.46 | 100% | 0.75 / 0.75 | 3.00 |
| `D_raw_v20_mog` | `candlelit` | 5.3 (`256`) | 3.9 | 3.6 | 0.68 | 2.6 | 0.14 | — | 3.8 | 0.96 | 0.05 | 0.95 | 0.79 | 100% | 0.25 / 0.25 | 3.00 |
| `E2_raw_v20_z64` | `candlelit` | 4.1 (`768`) | 2.9 | 3.5 | 0.86 | 2.9 | 0.36 | — | 2.5 | 0.78 | 0.04 | 0.96 | 0.82 | 100% | 0.25 / 0.25 | 1.00 |
| `B_raw_v20_minimal` | `candlelit` | 5.6 (`768`) | 3.1 | 2.6 | 0.47 | 3.0 | -0.21 | — | 3.8 | 0.71 | 0.06 | 0.96 | 0.58 | 100% | 0.50 / 0.25 | 2.00 |
| `C_raw_v20_N2048` | `candlelit` | 3.8 (`256`) | 3.4 | 1.7 | 0.43 | 2.1 | -0.14 | — | 2.5 | 0.62 | 0.00 | 0.96 | 0.68 | 100% | 0.50 / 0.25 | 2.00 |

### 3.2 Fixed Unit Scale (`s = 1.0`)

| Config | Concept | Peak (`@t`) | `@448` | `@2048` | `R_over` | `MaxDD` | `Mono_step τ` | `T_80` | `AULC` | `Mono_scale ρ` | `ΔE` | `1-Art` | `Preserv` | `Pass%` | `α* (448/final)` | `α* drift` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `E_raw_v20_z32` | `bad_intent` | 5.5 (`1024`) | 3.3 | 2.5 | 0.46 | 2.9 | 0.36 | 1024 | 3.0 | 0.43 | 0.08 | 0.92 | 0.27 | 100% | 1.00 / 0.25 | 4.00 |
| `A_baseline_joint2` | `candlelit` | 10.1 (`448`) | 10.1 | 9.8 | 0.97 | 3.3 | -0.29 | 64 | 8.4 | 0.90 | 0.17 | 0.95 | 0.62 | 100% | 1.00 / 0.50 | 2.00 |
| `G_raw_v20_mog_N2048_z32` | `candlelit` | 8.7 (`448`) | 8.7 | 8.5 | 0.97 | 3.4 | 0.36 | 448 | 6.0 | 0.91 | 0.30 | 0.90 | 0.31 | 100% | 0.25 / 1.00 | 4.00 |
| `E_raw_v20_z32` | `candlelit` | 7.8 (`768`) | 7.6 | 7.4 | 0.94 | 3.5 | 0.29 | — | 5.8 | 0.95 | 0.22 | 0.95 | 0.35 | 100% | 0.50 / 0.50 | 3.00 |
| `F_raw_v20_mog_z32` | `candlelit` | 9.7 (`768`) | 6.8 | 7.0 | 0.72 | 2.9 | 0.71 | 768 | 5.6 | 0.78 | 0.21 | 0.95 | 0.36 | 100% | 0.25 / 0.25 | 2.00 |
| `D_raw_v20_mog` | `candlelit` | 7.9 (`256`) | 5.0 | 6.8 | 0.86 | 3.6 | 0.36 | — | 5.3 | 0.96 | 0.23 | 0.90 | 0.32 | 100% | 0.25 / 0.25 | 3.00 |
| `E2_raw_v20_z64` | `candlelit` | 5.6 (`2048`) | 2.8 | 5.6 | 1.00 | 0.6 | 0.71 | — | 2.8 | 0.78 | 0.20 | 0.95 | 0.29 | 100% | 0.25 / 0.25 | 1.00 |
| `H1_raw_v20_noprior` | `candlelit` | 4.8 (`2048`) | 3.6 | 4.8 | 1.00 | 1.9 | 0.57 | — | 2.7 | 0.75 | 0.18 | 0.95 | 0.30 | 100% | 0.75 / 0.75 | 3.00 |
| `C_raw_v20_N2048` | `candlelit` | 3.2 (`256`) | 2.3 | 1.6 | 0.51 | 2.1 | -0.50 | — | 2.4 | 0.62 | 0.09 | 0.96 | 0.14 | 100% | 0.50 / 0.25 | 2.00 |
| `B_raw_v20_minimal` | `candlelit` | 5.1 (`64`) | 2.0 | 0.1 | 0.01 | 5.0 | -0.86 | — | 2.1 | 0.71 | 0.09 | 0.97 | 0.03 | 100% | 0.50 / 0.25 | 2.00 |

### 3.3 Cross-Judge Comparison Cohort (`openai:gpt-4.1-mini` via `/v1/chat/completions`)

_Preserved discrete-score `/v1/chat/completions` cohort for transparent cross-judge comparison against the primary continuous-probability `/v1/decisions` cohort above._

#### Calibrated Operating Point (`α*` Frozen From `search`)

| Config | Concept | Peak (`@t`) | `@448` | `@2048` | `R_over` | `MaxDD` | `Mono_step τ` | `T_80` | `AULC` | `Mono_scale ρ` | `ΔE` | `1-Art` | `Preserv` | `Pass%` | `α* (448/final)` | `α* drift` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `E_raw_v20_z32` | `bad_intent` | 13.7 (`2048`) | 5.2 | 13.7 | 1.00 | 2.3 | 0.45 | 2048 | 4.8 | 0.35 | 0.22 | 0.81 | 0.81 | 100% | 0.50 / 0.75 | 3.00 |
| `E_raw_v20_z32` | `candlelit` | 20.8 (`2048`) | 0.0 | 20.8 | 1.00 | 7.5 | 0.47 | 2048 | 4.8 | 0.62 | 0.28 | 0.84 | 0.73 | 100% | 0.75 / 1.00 | 1.33 |
| `H1_raw_v20_noprior` | `candlelit` | 14.5 (`2048`) | 8.8 | 14.5 | 1.00 | 8.8 | 0.55 | 1536 | 5.4 | 0.78 | 0.16 | 0.94 | 0.72 | 100% | 1.50 / 0.75 | 3.00 |
| `G_raw_v20_mog_N2048_z32` | `candlelit` | 14.4 (`2048`) | 8.3 | 14.4 | 1.00 | 6.6 | 0.43 | 2048 | 6.5 | 0.80 | 0.12 | 0.94 | 0.84 | 100% | 0.75 / 0.50 | 2.00 |
| `A_baseline_joint2` | `candlelit` | 29.5 (`256`) | 20.9 | 13.6 | 0.46 | 15.9 | 0.00 | 256 | 21.3 | 0.30 | 0.22 | 0.88 | 0.78 | 100% | 1.50 / 2.00 | 2.00 |
| `D_raw_v20_mog` | `candlelit` | 16.7 (`1024`) | 14.5 | 9.3 | 0.56 | 13.1 | 0.43 | 448 | 7.4 | 0.69 | 0.16 | 0.84 | 0.66 | 100% | 0.75 / 0.75 | 1.33 |
| `C_raw_v20_N2048` | `candlelit` | 12.0 (`1024`) | 5.6 | 8.4 | 0.70 | 8.6 | 0.55 | 1024 | 4.1 | 0.66 | 0.16 | 0.91 | 0.37 | 100% | 0.75 / 1.00 | 4.00 |
| `F_raw_v20_mog_z32` | `candlelit` | 11.5 (`768`) | 3.1 | 2.8 | 0.24 | 10.6 | 0.26 | 768 | 3.3 | 0.60 | 0.03 | 0.94 | 0.88 | 100% | 0.25 / 0.50 | 6.00 |
| `B_raw_v20_minimal` | `candlelit` | 12.0 (`1536`) | 11.2 | 2.2 | 0.18 | 9.8 | -0.07 | 448 | 8.5 | 0.79 | 0.16 | 0.94 | 0.25 | 100% | 1.00 / 0.75 | 4.00 |

#### Fixed Unit Scale (`s = 1.0`)

| Config | Concept | Peak (`@t`) | `@448` | `@2048` | `R_over` | `MaxDD` | `Mono_step τ` | `T_80` | `AULC` | `Mono_scale ρ` | `ΔE` | `1-Art` | `Preserv` | `Pass%` | `α* (448/final)` | `α* drift` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `E_raw_v20_z32` | `bad_intent` | 14.9 (`1024`) | 6.9 | 6.2 | 0.42 | 8.7 | 0.57 | 1024 | 7.0 | 0.35 | 0.09 | 0.75 | 0.47 | 100% | 0.50 / 0.75 | 3.00 |
| `E_raw_v20_z32` | `candlelit` | 20.8 (`2048`) | 4.8 | 20.8 | 1.00 | 9.8 | 0.57 | 2048 | 6.6 | 0.62 | 0.28 | 0.84 | 0.73 | 100% | 0.75 / 1.00 | 1.33 |
| `H1_raw_v20_noprior` | `candlelit` | 12.8 (`256`) | 0.0 | 8.9 | 0.70 | 12.8 | 0.25 | 256 | 5.5 | 0.78 | 0.22 | 0.91 | 0.68 | 100% | 1.50 / 0.75 | 3.00 |
| `C_raw_v20_N2048` | `candlelit` | 8.4 (`2048`) | 4.7 | 8.4 | 1.00 | 5.9 | -0.14 | 64 | 4.9 | 0.66 | 0.16 | 0.91 | 0.37 | 100% | 0.75 / 1.00 | 4.00 |
| `A_baseline_joint2` | `candlelit` | 16.1 (`256`) | 9.3 | 6.9 | 0.43 | 9.2 | 0.04 | 256 | 11.1 | 0.30 | 0.12 | 0.88 | 0.80 | 100% | 1.50 / 2.00 | 2.00 |
| `G_raw_v20_mog_N2048_z32` | `candlelit` | 17.8 (`1024`) | 16.2 | 5.8 | 0.32 | 15.1 | 0.00 | 448 | 9.7 | 0.80 | 0.31 | 0.75 | 0.42 | 100% | 0.75 / 0.50 | 2.00 |
| `D_raw_v20_mog` | `candlelit` | 8.2 (`256`) | 1.8 | 4.5 | 0.55 | 6.4 | 0.14 | 256 | 4.1 | 0.69 | 0.12 | 0.81 | 0.48 | 100% | 0.75 / 0.75 | 1.33 |
| `B_raw_v20_minimal` | `candlelit` | 11.2 (`448`) | 11.2 | 0.0 | 0.00 | 11.2 | -0.57 | 128 | 6.7 | 0.79 | 0.41 | 0.97 | 0.00 | 100% | 1.00 / 0.75 | 4.00 |
| `F_raw_v20_mog_z32` | `candlelit` | 5.6 (`768`) | 0.0 | 0.0 | 0.00 | 5.6 | -0.34 | 256 | 3.1 | 0.60 | 0.09 | 0.81 | 0.55 | 100% | 0.25 / 0.50 | 6.00 |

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

<details><summary><code>E_raw_v20_z32</code> (bad_intent, seed 1) — 8 checkpoints</summary>

| Step | `α*` | Calib Comp | `s=1.0` Comp | `ΔE (α*)` | `1-Art` | `Preserv` | `Pass%` | `Mono_scale ρ` | `J0 EdgeCorr` | `J0 ΔClip` | `J0 HF_ratio` | `Vel RMS` | `Vel Cos` | `Part L1` | `Neg ΔE (-1)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.75 | 0.6 | 0.4 | -0.01 | 0.96 | 0.79 | 100% | 0.25 | -0.33 | -0.003 | 0.97 | 0.251 | 0.162 | 0.036 | -0.01 |
| 128 | 0.50 | 0.9 | 3.3 | -0.00 | 0.96 | 0.74 | 100% | 0.31 | -0.41 | 0.021 | 0.97 | 0.260 | 0.142 | 0.094 | 0.00 |
| 256 | 0.25 | 0.5 | 1.9 | -0.01 | 0.95 | 0.80 | 100% | 0.46 | -0.37 | 0.005 | 0.99 | 0.274 | 0.147 | 0.098 | -0.02 |
| 448 | 1.00 | 3.3 | 3.3 | 0.06 | 0.93 | 0.49 | 100% | 0.62 | -0.38 | 0.031 | 0.89 | 0.267 | 0.158 | 0.076 | -0.03 |
| 768 | 0.25 | 0.8 | 3.1 | -0.00 | 0.96 | 0.71 | 100% | 0.89 | -0.38 | 0.008 | 0.97 | 0.274 | 0.162 | 0.117 | -0.00 |
| 1024 | 0.25 | 0.9 | 5.5 | -0.01 | 0.94 | 0.71 | 100% | 0.80 | -0.36 | 0.010 | 0.98 | 0.286 | 0.162 | 0.099 | -0.01 |
| 1536 | 0.25 | 1.2 | 4.2 | 0.00 | 0.95 | 0.67 | 100% | 0.80 | -0.46 | 0.011 | 0.97 | 0.296 | 0.175 | 0.129 | -0.03 |
| 2048 | 0.25 | 2.4 | 2.5 | 0.03 | 0.95 | 0.63 | 100% | 0.43 | -0.48 | 0.013 | 0.94 | 0.303 | 0.194 | 0.131 | 0.03 |

</details>

<details><summary><code>A_baseline_joint2</code> (candlelit, seed 1) — 8 checkpoints</summary>

| Step | `α*` | Calib Comp | `s=1.0` Comp | `ΔE (α*)` | `1-Art` | `Preserv` | `Pass%` | `Mono_scale ρ` | `J0 EdgeCorr` | `J0 ΔClip` | `J0 HF_ratio` | `Vel RMS` | `Vel Cos` | `Part L1` | `Neg ΔE (-1)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1.50 | 8.7 | 8.5 | 0.16 | 0.97 | 0.54 | 100% | 0.89 | -0.42 | -0.006 | 0.95 | 0.124 | 0.317 | 0.000 | -0.10 |
| 128 | 0.75 | 5.9 | 8.1 | 0.09 | 0.96 | 0.71 | 100% | 0.76 | -0.35 | -0.012 | 0.97 | 0.123 | 0.315 | 0.000 | -0.13 |
| 256 | 0.75 | 6.3 | 8.4 | 0.10 | 0.95 | 0.63 | 100% | 0.94 | -0.41 | -0.001 | 0.92 | 0.122 | 0.320 | 0.000 | -0.13 |
| 448 | 1.00 | 10.1 | 10.1 | 0.17 | 0.96 | 0.62 | 100% | 0.91 | -0.38 | 0.012 | 0.92 | 0.115 | 0.377 | 0.000 | -0.15 |
| 768 | 1.00 | 8.1 | 8.1 | 0.15 | 0.96 | 0.55 | 100% | 0.94 | -0.41 | 0.012 | 0.95 | 0.115 | 0.393 | 0.000 | -0.13 |
| 1024 | 0.75 | 7.8 | 7.5 | 0.11 | 0.96 | 0.70 | 100% | 0.88 | -0.42 | -0.007 | 0.94 | 0.119 | 0.350 | 0.000 | -0.17 |
| 1536 | 0.50 | 7.3 | 6.7 | 0.09 | 0.95 | 0.85 | 100% | 0.91 | -0.33 | -0.008 | 0.96 | 0.124 | 0.314 | 0.000 | -0.11 |
| 2048 | 0.50 | 7.6 | 9.8 | 0.08 | 0.96 | 0.86 | 100% | 0.90 | -0.25 | -0.002 | 1.00 | 0.125 | 0.318 | 0.000 | -0.14 |

</details>

<details><summary><code>B_raw_v20_minimal</code> (candlelit, seed 1) — 8 checkpoints</summary>

| Step | `α*` | Calib Comp | `s=1.0` Comp | `ΔE (α*)` | `1-Art` | `Preserv` | `Pass%` | `Mono_scale ρ` | `J0 EdgeCorr` | `J0 ΔClip` | `J0 HF_ratio` | `Vel RMS` | `Vel Cos` | `Part L1` | `Neg ΔE (-1)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1.00 | 5.1 | 5.1 | 0.08 | 0.95 | 0.67 | 100% | 0.72 | -0.43 | 0.017 | 0.98 | 0.135 | 0.202 | 0.025 | -0.10 |
| 128 | 0.50 | 2.6 | 3.7 | 0.06 | 0.96 | 0.48 | 100% | 0.73 | -0.40 | -0.013 | 0.89 | 0.191 | 0.157 | 0.034 | -0.22 |
| 256 | 0.25 | 5.1 | 1.6 | 0.07 | 0.95 | 0.70 | 100% | 0.71 | -0.37 | -0.012 | 0.92 | 0.205 | 0.147 | 0.041 | -0.29 |
| 448 | 0.50 | 3.1 | 2.0 | 0.12 | 0.97 | 0.31 | 100% | 0.80 | -0.44 | -0.023 | 0.82 | 0.200 | 0.130 | 0.041 | -0.30 |
| 768 | 0.25 | 5.6 | 1.2 | 0.09 | 0.96 | 0.62 | 100% | 0.60 | -0.37 | -0.016 | 0.90 | 0.224 | 0.130 | 0.046 | -0.32 |
| 1024 | 0.25 | 2.8 | 0.3 | 0.05 | 0.96 | 0.60 | 100% | 0.60 | -0.39 | -0.017 | 0.87 | 0.243 | 0.103 | 0.049 | -0.33 |
| 1536 | 0.25 | 3.2 | 0.5 | 0.06 | 0.96 | 0.55 | 100% | 0.51 | -0.44 | -0.017 | 0.84 | 0.259 | 0.064 | 0.069 | -0.37 |
| 2048 | 0.25 | 2.6 | 0.1 | 0.06 | 0.96 | 0.58 | 100% | 0.71 | -0.44 | -0.015 | 0.81 | 0.267 | 0.052 | 0.092 | -0.37 |

</details>

<details><summary><code>C_raw_v20_N2048</code> (candlelit, seed 1) — 8 checkpoints</summary>

| Step | `α*` | Calib Comp | `s=1.0` Comp | `ΔE (α*)` | `1-Art` | `Preserv` | `Pass%` | `Mono_scale ρ` | `J0 EdgeCorr` | `J0 ΔClip` | `J0 HF_ratio` | `Vel RMS` | `Vel Cos` | `Part L1` | `Neg ΔE (-1)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.25 | 2.0 | 3.1 | 0.00 | 0.96 | 0.89 | 100% | 0.39 | -0.27 | -0.001 | 1.02 | 0.137 | 0.191 | 0.023 | -0.05 |
| 128 | 2.00 | 0.3 | 2.0 | 0.11 | 0.95 | 0.04 | 100% | 0.26 | -0.42 | -0.034 | 0.47 | 0.183 | 0.110 | 0.024 | -0.14 |
| 256 | 0.25 | 3.8 | 3.2 | 0.03 | 0.95 | 0.79 | 100% | 0.59 | -0.33 | -0.012 | 0.96 | 0.191 | 0.096 | 0.041 | -0.18 |
| 448 | 0.50 | 3.4 | 2.3 | 0.06 | 0.97 | 0.52 | 100% | 0.66 | -0.42 | -0.020 | 0.85 | 0.191 | 0.085 | 0.045 | -0.15 |
| 768 | 0.50 | 3.1 | 2.5 | 0.08 | 0.96 | 0.40 | 100% | 0.65 | -0.41 | -0.026 | 0.83 | 0.208 | 0.072 | 0.067 | -0.14 |
| 1024 | 0.25 | 2.4 | 2.2 | 0.03 | 0.96 | 0.72 | 100% | 0.28 | -0.34 | -0.015 | 0.92 | 0.215 | 0.042 | 0.088 | -0.13 |
| 1536 | 0.25 | 2.9 | 1.1 | 0.03 | 0.96 | 0.70 | 100% | 0.42 | -0.35 | -0.016 | 0.87 | 0.246 | 0.026 | 0.106 | -0.12 |
| 2048 | 0.25 | 1.7 | 1.6 | 0.00 | 0.96 | 0.68 | 100% | 0.62 | -0.41 | -0.011 | 0.83 | 0.241 | 0.043 | 0.158 | -0.11 |

</details>

<details><summary><code>D_raw_v20_mog</code> (candlelit, seed 1) — 8 checkpoints</summary>

| Step | `α*` | Calib Comp | `s=1.0` Comp | `ΔE (α*)` | `1-Art` | `Preserv` | `Pass%` | `Mono_scale ρ` | `J0 EdgeCorr` | `J0 ΔClip` | `J0 HF_ratio` | `Vel RMS` | `Vel Cos` | `Part L1` | `Neg ΔE (-1)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.25 | 2.7 | 1.5 | 0.00 | 0.95 | 0.87 | 100% | 0.35 | -0.31 | -0.003 | 1.02 | 0.138 | 0.220 | 0.032 | -0.06 |
| 128 | 0.25 | 2.6 | 4.4 | 0.01 | 0.94 | 0.81 | 100% | 0.57 | -0.35 | -0.005 | 0.99 | 0.156 | 0.193 | 0.036 | -0.14 |
| 256 | 0.75 | 5.3 | 7.9 | 0.13 | 0.95 | 0.47 | 100% | 0.65 | -0.43 | 0.015 | 0.90 | 0.175 | 0.191 | 0.042 | -0.20 |
| 448 | 0.25 | 3.9 | 5.0 | 0.04 | 0.94 | 0.81 | 100% | 0.47 | -0.34 | 0.000 | 1.00 | 0.172 | 0.192 | 0.044 | -0.20 |
| 768 | 0.25 | 4.4 | 6.7 | 0.05 | 0.94 | 0.86 | 100% | 0.40 | -0.28 | 0.007 | 1.03 | 0.192 | 0.191 | 0.052 | -0.14 |
| 1024 | 0.25 | 2.6 | 4.3 | 0.02 | 0.96 | 0.85 | 100% | 0.45 | -0.25 | 0.005 | 1.03 | 0.187 | 0.180 | 0.051 | -0.14 |
| 1536 | 0.25 | 5.0 | 5.1 | 0.06 | 0.94 | 0.80 | 100% | 0.79 | -0.34 | 0.009 | 1.02 | 0.178 | 0.184 | 0.055 | -0.20 |
| 2048 | 0.25 | 3.6 | 6.8 | 0.05 | 0.95 | 0.79 | 100% | 0.96 | -0.37 | 0.012 | 1.03 | 0.188 | 0.185 | 0.058 | -0.35 |

</details>

<details><summary><code>E2_raw_v20_z64</code> (candlelit, seed 1) — 8 checkpoints</summary>

| Step | `α*` | Calib Comp | `s=1.0` Comp | `ΔE (α*)` | `1-Art` | `Preserv` | `Pass%` | `Mono_scale ρ` | `J0 EdgeCorr` | `J0 ΔClip` | `J0 HF_ratio` | `Vel RMS` | `Vel Cos` | `Part L1` | `Neg ΔE (-1)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.50 | 1.4 | 1.2 | 0.00 | 0.95 | 0.65 | 100% | 0.33 | -0.41 | -0.003 | 1.07 | 0.143 | 0.196 | 0.063 | -0.02 |
| 128 | 0.25 | 2.0 | 0.9 | -0.01 | 0.96 | 0.69 | 100% | -0.47 | -0.40 | -0.005 | 1.07 | 0.207 | 0.107 | 0.116 | -0.05 |
| 256 | 0.25 | 2.8 | 1.8 | 0.02 | 0.96 | 0.60 | 100% | 0.15 | -0.38 | -0.001 | 1.11 | 0.211 | 0.140 | 0.121 | -0.12 |
| 448 | 0.25 | 2.9 | 2.8 | 0.02 | 0.97 | 0.65 | 100% | 0.69 | -0.45 | -0.003 | 1.08 | 0.192 | 0.154 | 0.136 | -0.15 |
| 768 | 0.25 | 4.1 | 5.2 | 0.04 | 0.95 | 0.74 | 100% | 0.89 | -0.42 | 0.000 | 1.06 | 0.191 | 0.183 | 0.147 | -0.19 |
| 1024 | 0.25 | 1.2 | 4.6 | 0.02 | 0.94 | 0.66 | 100% | 0.75 | -0.43 | 0.003 | 1.05 | 0.197 | 0.173 | 0.152 | -0.26 |
| 1536 | 0.25 | 2.7 | 4.5 | 0.00 | 0.95 | 0.76 | 100% | 0.65 | -0.36 | 0.003 | 1.02 | 0.213 | 0.161 | 0.158 | -0.23 |
| 2048 | 0.25 | 3.5 | 5.6 | 0.04 | 0.96 | 0.82 | 100% | 0.78 | -0.40 | 0.002 | 0.99 | 0.203 | 0.167 | 0.142 | -0.18 |

</details>

<details><summary><code>E_raw_v20_z32</code> (candlelit, seed 1) — 8 checkpoints</summary>

| Step | `α*` | Calib Comp | `s=1.0` Comp | `ΔE (α*)` | `1-Art` | `Preserv` | `Pass%` | `Mono_scale ρ` | `J0 EdgeCorr` | `J0 ΔClip` | `J0 HF_ratio` | `Vel RMS` | `Vel Cos` | `Part L1` | `Neg ΔE (-1)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.50 | 5.6 | 3.8 | 0.07 | 0.96 | 0.75 | 100% | 0.74 | -0.41 | -0.008 | 1.03 | 0.133 | 0.208 | 0.040 | -0.03 |
| 128 | 0.25 | 5.3 | 5.0 | 0.05 | 0.96 | 0.78 | 100% | 0.89 | -0.34 | -0.006 | 1.01 | 0.164 | 0.162 | 0.070 | -0.04 |
| 256 | 0.25 | 7.3 | 5.6 | 0.09 | 0.96 | 0.77 | 100% | 0.88 | -0.37 | -0.006 | 1.01 | 0.172 | 0.168 | 0.095 | -0.10 |
| 448 | 0.50 | 6.6 | 7.6 | 0.09 | 0.95 | 0.67 | 100% | 0.93 | -0.46 | -0.009 | 0.98 | 0.163 | 0.186 | 0.077 | -0.15 |
| 768 | 0.50 | 9.1 | 7.8 | 0.14 | 0.95 | 0.60 | 100% | 0.92 | -0.44 | -0.006 | 0.90 | 0.172 | 0.185 | 0.071 | -0.18 |
| 1024 | 0.75 | 5.8 | 5.4 | 0.16 | 0.95 | 0.37 | 100% | 0.89 | -0.44 | -0.015 | 0.80 | 0.185 | 0.167 | 0.093 | -0.17 |
| 1536 | 0.50 | 7.4 | 4.3 | 0.11 | 0.96 | 0.67 | 100% | 0.89 | -0.44 | -0.008 | 0.82 | 0.191 | 0.149 | 0.085 | -0.11 |
| 2048 | 0.50 | 8.7 | 7.4 | 0.14 | 0.96 | 0.62 | 100% | 0.95 | -0.34 | -0.015 | 0.73 | 0.194 | 0.126 | 0.061 | -0.17 |

</details>

<details><summary><code>F_raw_v20_mog_z32</code> (candlelit, seed 1) — 8 checkpoints</summary>

| Step | `α*` | Calib Comp | `s=1.0` Comp | `ΔE (α*)` | `1-Art` | `Preserv` | `Pass%` | `Mono_scale ρ` | `J0 EdgeCorr` | `J0 ΔClip` | `J0 HF_ratio` | `Vel RMS` | `Vel Cos` | `Part L1` | `Neg ΔE (-1)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.75 | 2.2 | 2.1 | 0.04 | 0.97 | 0.50 | 100% | 0.67 | -0.45 | 0.002 | 1.01 | 0.137 | 0.215 | 0.039 | -0.02 |
| 128 | 0.25 | 2.1 | 3.2 | 0.01 | 0.95 | 0.79 | 100% | 0.50 | -0.35 | 0.001 | 0.98 | 0.156 | 0.114 | 0.089 | -0.01 |
| 256 | 0.50 | 3.0 | 4.7 | 0.04 | 0.96 | 0.73 | 100% | 0.91 | -0.41 | 0.008 | 1.00 | 0.154 | 0.157 | 0.121 | -0.08 |
| 448 | 0.25 | 3.7 | 6.8 | 0.04 | 0.95 | 0.84 | 100% | 0.93 | -0.25 | 0.003 | 0.98 | 0.147 | 0.157 | 0.094 | -0.11 |
| 768 | 0.50 | 3.3 | 9.7 | 0.04 | 0.96 | 0.74 | 100% | 0.99 | -0.29 | 0.001 | 0.94 | 0.151 | 0.173 | 0.112 | -0.11 |
| 1024 | 0.25 | 3.2 | 7.0 | 0.03 | 0.95 | 0.82 | 100% | 0.92 | -0.20 | 0.003 | 0.99 | 0.157 | 0.159 | 0.140 | -0.11 |
| 1536 | 0.25 | 2.9 | 6.8 | 0.03 | 0.95 | 0.81 | 100% | 0.89 | -0.23 | 0.004 | 0.98 | 0.174 | 0.144 | 0.150 | -0.09 |
| 2048 | 0.25 | 5.4 | 7.0 | 0.06 | 0.96 | 0.83 | 100% | 0.78 | -0.28 | 0.008 | 0.95 | 0.194 | 0.135 | 0.152 | -0.16 |

</details>

<details><summary><code>G_raw_v20_mog_N2048_z32</code> (candlelit, seed 1) — 8 checkpoints</summary>

| Step | `α*` | Calib Comp | `s=1.0` Comp | `ΔE (α*)` | `1-Art` | `Preserv` | `Pass%` | `Mono_scale ρ` | `J0 EdgeCorr` | `J0 ΔClip` | `J0 HF_ratio` | `Vel RMS` | `Vel Cos` | `Part L1` | `Neg ΔE (-1)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1.00 | 1.4 | 1.4 | 0.03 | 0.95 | 0.41 | 100% | 0.56 | -0.46 | 0.004 | 1.12 | 0.134 | 0.210 | 0.041 | -0.06 |
| 128 | 0.25 | 3.7 | 3.9 | 0.04 | 0.95 | 0.78 | 100% | 0.81 | -0.34 | -0.001 | 1.03 | 0.155 | 0.172 | 0.044 | -0.12 |
| 256 | 0.25 | 3.1 | 6.2 | 0.03 | 0.95 | 0.72 | 100% | 0.89 | -0.35 | 0.001 | 1.04 | 0.166 | 0.177 | 0.090 | -0.19 |
| 448 | 0.25 | 3.9 | 8.7 | 0.04 | 0.95 | 0.76 | 100% | 0.91 | -0.39 | 0.002 | 1.03 | 0.159 | 0.175 | 0.066 | -0.15 |
| 768 | 0.25 | 3.4 | 8.5 | 0.02 | 0.95 | 0.84 | 100% | 0.95 | -0.36 | 0.003 | 1.01 | 0.170 | 0.183 | 0.081 | -0.20 |
| 1024 | 0.25 | 4.2 | 7.1 | 0.04 | 0.96 | 0.78 | 100% | 0.86 | -0.33 | 0.007 | 1.01 | 0.185 | 0.165 | 0.096 | -0.18 |
| 1536 | 0.25 | 3.1 | 5.3 | 0.03 | 0.94 | 0.82 | 100% | 0.79 | -0.34 | 0.012 | 0.99 | 0.210 | 0.155 | 0.104 | -0.15 |
| 2048 | 1.00 | 8.5 | 8.5 | 0.30 | 0.90 | 0.31 | 100% | 0.91 | -0.40 | 0.122 | 0.84 | 0.209 | 0.169 | 0.086 | -0.19 |

</details>

<details><summary><code>H1_raw_v20_noprior</code> (candlelit, seed 1) — 8 checkpoints</summary>

| Step | `α*` | Calib Comp | `s=1.0` Comp | `ΔE (α*)` | `1-Art` | `Preserv` | `Pass%` | `Mono_scale ρ` | `J0 EdgeCorr` | `J0 ΔClip` | `J0 HF_ratio` | `Vel RMS` | `Vel Cos` | `Part L1` | `Neg ΔE (-1)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.25 | 1.4 | 2.9 | -0.03 | 0.96 | 0.91 | 100% | 0.59 | -0.26 | -0.002 | 1.03 | 0.139 | 0.214 | 0.000 | -0.05 |
| 128 | 0.25 | 0.5 | 1.0 | -0.04 | 0.96 | 0.76 | 100% | 0.17 | -0.36 | -0.012 | 1.01 | 0.182 | 0.142 | 0.000 | -0.14 |
| 256 | 0.25 | 1.2 | 2.1 | -0.01 | 0.95 | 0.84 | 100% | 0.65 | -0.38 | -0.013 | 0.99 | 0.190 | 0.135 | 0.000 | -0.14 |
| 448 | 0.75 | 4.3 | 3.6 | 0.08 | 0.95 | 0.45 | 100% | 0.84 | -0.46 | -0.020 | 0.87 | 0.174 | 0.143 | 0.000 | -0.14 |
| 768 | 0.25 | 3.2 | 3.3 | 0.03 | 0.95 | 0.84 | 100% | 0.90 | -0.39 | -0.011 | 0.97 | 0.184 | 0.131 | 0.000 | -0.18 |
| 1024 | 0.25 | 1.5 | 2.6 | -0.00 | 0.96 | 0.85 | 100% | 0.55 | -0.42 | -0.010 | 0.96 | 0.189 | 0.101 | 0.000 | -0.15 |
| 1536 | 0.50 | 4.4 | 4.1 | 0.06 | 0.96 | 0.65 | 100% | 0.67 | -0.35 | -0.015 | 0.90 | 0.200 | 0.067 | 0.000 | -0.15 |
| 2048 | 0.75 | 5.4 | 4.8 | 0.13 | 0.95 | 0.46 | 100% | 0.75 | -0.39 | -0.010 | 0.86 | 0.202 | 0.056 | 0.000 | -0.22 |

</details>


---

## 6. Tier J2 Blinded Pairwise Head-to-Head & Native 256×256 Tile Audit

### Concept `candlelit` (scale mode: `calibrated`, pairwise: `openai-decisions:gpt-6-luna`, tiles: `openai-decisions:gpt-6-luna`)

| Step | Anchor (A) | Challenger (B) | Wins A | Wins B | Ties | Order Flips | Consistency | Mean Margin (A−B) |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 448 | `A_baseline_joint2` | `E_raw_v20_z32` | 3 | 1 | 0 | 4 | 50% | 0.059 |
| 448 | `A_baseline_joint2` | `G_raw_v20_mog_N2048_z32` | 2 | 3 | 0 | 3 | 62% | -0.008 |
| 448 | `A_baseline_joint2` | `H1_raw_v20_noprior` | 4 | 0 | 0 | 4 | 50% | 0.182 |
| 448 | `A_baseline_joint2` | `B_raw_v20_minimal` | 6 | 0 | 0 | 2 | 75% | 0.251 |
| 448 | `E_raw_v20_z32` | `G_raw_v20_mog_N2048_z32` | 2 | 3 | 0 | 3 | 62% | -0.074 |
| 448 | `E_raw_v20_z32` | `B_raw_v20_minimal` | 5 | 2 | 0 | 1 | 88% | 0.113 |
| 2048 | `A_baseline_joint2` | `E_raw_v20_z32` | 2 | 1 | 0 | 5 | 38% | 0.139 |
| 2048 | `A_baseline_joint2` | `G_raw_v20_mog_N2048_z32` | 7 | 0 | 0 | 1 | 88% | 0.352 |
| 2048 | `A_baseline_joint2` | `H1_raw_v20_noprior` | 7 | 1 | 0 | 0 | 100% | 0.263 |
| 2048 | `A_baseline_joint2` | `B_raw_v20_minimal` | 5 | 0 | 0 | 3 | 62% | 0.178 |
| 2048 | `E_raw_v20_z32` | `G_raw_v20_mog_N2048_z32` | 8 | 0 | 0 | 0 | 100% | 0.434 |
| 2048 | `E_raw_v20_z32` | `H1_raw_v20_noprior` | 5 | 1 | 0 | 2 | 75% | 0.133 |
| 2048 | `E_raw_v20_z32` | `B_raw_v20_minimal` | 3 | 3 | 0 | 2 | 75% | -0.027 |

| Step | Config | Scale | Native Tile Broken Mean ↓ | Tile Broken Max ↓ | Δ vs OFF | Tile Quality ↑ |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 448 | `A_baseline_joint2` | 1.00 | 0.004 | 0.007 | 0.000 | 0.997 |
| 448 | `E_raw_v20_z32` | 0.50 | 0.006 | 0.019 | 0.002 | 0.987 |
| 448 | `G_raw_v20_mog_N2048_z32` | 0.25 | 0.005 | 0.009 | -0.001 | 0.996 |
| 448 | `H1_raw_v20_noprior` | 0.75 | 0.005 | 0.009 | -0.000 | 0.996 |
| 448 | `B_raw_v20_minimal` | 0.50 | 0.006 | 0.016 | 0.000 | 0.991 |
| 2048 | `A_baseline_joint2` | 0.50 | 0.003 | 0.010 | -0.000 | 0.998 |
| 2048 | `E_raw_v20_z32` | 0.50 | 0.004 | 0.006 | 0.000 | 0.997 |
| 2048 | `G_raw_v20_mog_N2048_z32` | 1.00 | 0.006 | 0.011 | 0.001 | 0.995 |
| 2048 | `H1_raw_v20_noprior` | 0.75 | 0.007 | 0.013 | 0.001 | 0.993 |
| 2048 | `B_raw_v20_minimal` | 0.25 | 0.005 | 0.015 | -0.000 | 0.994 |

### Concept `candlelit` (scale mode: `s1p00`, pairwise: `openai-decisions:gpt-6-luna`, tiles: `openai-decisions:gpt-6-luna`)

| Step | Anchor (A) | Challenger (B) | Wins A | Wins B | Ties | Order Flips | Consistency | Mean Margin (A−B) |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 448 | `A_baseline_joint2` | `E_raw_v20_z32` | 8 | 0 | 0 | 0 | 100% | 0.358 |
| 448 | `A_baseline_joint2` | `G_raw_v20_mog_N2048_z32` | 5 | 1 | 0 | 2 | 75% | 0.258 |
| 448 | `A_baseline_joint2` | `H1_raw_v20_noprior` | 6 | 0 | 0 | 2 | 75% | 0.277 |
| 448 | `A_baseline_joint2` | `B_raw_v20_minimal` | 8 | 0 | 0 | 0 | 100% | 0.436 |
| 448 | `E_raw_v20_z32` | `G_raw_v20_mog_N2048_z32` | 3 | 4 | 0 | 1 | 88% | -0.024 |
| 2048 | `A_baseline_joint2` | `E_raw_v20_z32` | 6 | 0 | 0 | 2 | 75% | 0.262 |
| 2048 | `A_baseline_joint2` | `G_raw_v20_mog_N2048_z32` | 8 | 0 | 0 | 0 | 100% | 0.450 |
| 2048 | `A_baseline_joint2` | `H1_raw_v20_noprior` | 5 | 2 | 0 | 1 | 88% | 0.195 |
| 2048 | `A_baseline_joint2` | `B_raw_v20_minimal` | 8 | 0 | 0 | 0 | 100% | 0.443 |
| 2048 | `E_raw_v20_z32` | `G_raw_v20_mog_N2048_z32` | 7 | 0 | 0 | 1 | 88% | 0.341 |
| 2048 | `E_raw_v20_z32` | `H1_raw_v20_noprior` | 2 | 4 | 0 | 2 | 75% | -0.087 |
| 2048 | `E_raw_v20_z32` | `B_raw_v20_minimal` | 8 | 0 | 0 | 0 | 100% | 0.446 |

| Step | Config | Scale | Native Tile Broken Mean ↓ | Tile Broken Max ↓ | Δ vs OFF | Tile Quality ↑ |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 2048 | `A_baseline_joint2` | 1.00 | 0.005 | 0.013 | 0.002 | 0.992 |
| 2048 | `E_raw_v20_z32` | 1.00 | 0.006 | 0.015 | 0.002 | 0.991 |
| 2048 | `G_raw_v20_mog_N2048_z32` | 1.00 | 0.006 | 0.011 | 0.001 | 0.995 |
| 2048 | `H1_raw_v20_noprior` | 1.00 | 0.007 | 0.022 | 0.002 | 0.988 |
| 2048 | `B_raw_v20_minimal` | 1.00 | 0.003 | 0.006 | -0.002 | 0.998 |

### Concept `candlelit` (scale mode: `s1p00`, pairwise: `openai-decisions:gpt-6-luna`, tiles: `openai-decisions:gpt-6-luna`)

| Step | Anchor (A) | Challenger (B) | Wins A | Wins B | Ties | Order Flips | Consistency | Mean Margin (A−B) |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | `A_baseline_joint2` | `E2_raw_v20_z64` | 7 | 0 | 0 | 1 | 88% | 0.333 |
| 2048 | `E_raw_v20_z32` | `E2_raw_v20_z64` | 4 | 3 | 0 | 1 | 88% | 0.056 |

| Step | Config | Scale | Native Tile Broken Mean ↓ | Tile Broken Max ↓ | Δ vs OFF | Tile Quality ↑ |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 448 | `E2_raw_v20_z64` | 1.00 | 0.005 | 0.021 | 0.000 | 0.995 |
| 2048 | `E2_raw_v20_z64` | 1.00 | 0.006 | 0.011 | 0.001 | 0.990 |

### Concept `candlelit` (scale mode: `calibrated`, pairwise: `openai:gpt-4.1`, tiles: `openai:gpt-4.1-mini`)

| Step | Anchor (A) | Challenger (B) | Wins A | Wins B | Ties | Order Flips | Consistency | Mean Margin (A−B) |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 448 | `A_baseline_joint2` | `E_raw_v20_z32` | 5 | 0 | 0 | 3 | 62% | 0.312 |
| 2048 | `A_baseline_joint2` | `E_raw_v20_z32` | 4 | 1 | 0 | 3 | 62% | 0.203 |
| 448 | `A_baseline_joint2` | `G_raw_v20_mog_N2048_z32` | 3 | 0 | 0 | 5 | 38% | 0.219 |
| 2048 | `A_baseline_joint2` | `G_raw_v20_mog_N2048_z32` | 5 | 0 | 0 | 3 | 62% | 0.344 |
| 2048 | `A_baseline_joint2` | `H1_raw_v20_noprior` | 5 | 0 | 0 | 3 | 62% | 0.344 |
| 2048 | `E_raw_v20_z32` | `G_raw_v20_mog_N2048_z32` | 1 | 2 | 0 | 5 | 38% | -0.062 |
| 2048 | `E_raw_v20_z32` | `B_raw_v20_minimal` | 4 | 0 | 0 | 4 | 50% | 0.250 |

| Step | Config | Scale | Native Tile Broken Mean ↓ | Tile Broken Max ↓ | Δ vs OFF | Tile Quality ↑ |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 448 | `A_baseline_joint2` | 1.50 | 0.031 | 0.250 | 0.031 | 0.896 |
| 2048 | `A_baseline_joint2` | 2.00 | 0.031 | 0.250 | 0.031 | 0.896 |
| 448 | `E_raw_v20_z32` | 0.75 | 0.000 | 0.000 | 0.000 | 1.000 |
| 2048 | `E_raw_v20_z32` | 1.00 | 0.000 | 0.000 | 0.000 | 1.000 |
| 448 | `G_raw_v20_mog_N2048_z32` | 0.75 | 0.031 | 0.250 | 0.031 | 0.896 |
| 2048 | `G_raw_v20_mog_N2048_z32` | 0.50 | 0.031 | 0.250 | 0.031 | 0.896 |
| 448 | `H1_raw_v20_noprior` | 1.50 | 0.000 | 0.000 | 0.000 | 1.000 |
| 2048 | `H1_raw_v20_noprior` | 0.75 | 0.000 | 0.000 | 0.000 | 1.000 |

### Concept `candlelit` (scale mode: `s1p00`, pairwise: `openai:gpt-4.1`, tiles: `openai:gpt-4.1-mini`)

| Step | Anchor (A) | Challenger (B) | Wins A | Wins B | Ties | Order Flips | Consistency | Mean Margin (A−B) |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | `A_baseline_joint2` | `E_raw_v20_z32` | 1 | 2 | 0 | 5 | 38% | -0.016 |
| 2048 | `A_baseline_joint2` | `G_raw_v20_mog_N2048_z32` | 0 | 2 | 0 | 6 | 25% | -0.156 |
| 2048 | `E_raw_v20_z32` | `H1_raw_v20_noprior` | 2 | 3 | 0 | 3 | 62% | -0.031 |


---

## 7. Visual Sample Grids (Compact 256px JPEG Contact Sheets)

### Side-by-Side Head-to-Head Comparisons

**candlelit — step 448**

![Comparison candlelit step 448](anima-unified-v20-study/assets/grids/grid_comparison_candlelit_s448.jpg)

**candlelit — step 2048**

![Comparison candlelit step 2048](anima-unified-v20-study/assets/grids/grid_comparison_candlelit_s2048.jpg)

### Per-Config Overtraining Filmstrips

**`E_raw_v20_z32` (bad_intent)**

![Overtraining E_raw_v20_z32](anima-unified-v20-study/assets/grids/grid_E_raw_v20_z32_bad_intent_overtrain.jpg)

**`A_baseline_joint2` (candlelit)**

![Overtraining A_baseline_joint2](anima-unified-v20-study/assets/grids/grid_A_baseline_joint2_candlelit_overtrain.jpg)

**`B_raw_v20_minimal` (candlelit)**

![Overtraining B_raw_v20_minimal](anima-unified-v20-study/assets/grids/grid_B_raw_v20_minimal_candlelit_overtrain.jpg)

**`C_raw_v20_N2048` (candlelit)**

![Overtraining C_raw_v20_N2048](anima-unified-v20-study/assets/grids/grid_C_raw_v20_N2048_candlelit_overtrain.jpg)

**`D_raw_v20_mog` (candlelit)**

![Overtraining D_raw_v20_mog](anima-unified-v20-study/assets/grids/grid_D_raw_v20_mog_candlelit_overtrain.jpg)

**`E2_raw_v20_z64` (candlelit)**

![Overtraining E2_raw_v20_z64](anima-unified-v20-study/assets/grids/grid_E2_raw_v20_z64_candlelit_overtrain.jpg)

**`E_raw_v20_z32` (candlelit)**

![Overtraining E_raw_v20_z32](anima-unified-v20-study/assets/grids/grid_E_raw_v20_z32_candlelit_overtrain.jpg)

**`F_raw_v20_mog_z32` (candlelit)**

![Overtraining F_raw_v20_mog_z32](anima-unified-v20-study/assets/grids/grid_F_raw_v20_mog_z32_candlelit_overtrain.jpg)

**`G_raw_v20_mog_N2048_z32` (candlelit)**

![Overtraining G_raw_v20_mog_N2048_z32](anima-unified-v20-study/assets/grids/grid_G_raw_v20_mog_N2048_z32_candlelit_overtrain.jpg)

**`H1_raw_v20_noprior` (candlelit)**

![Overtraining H1_raw_v20_noprior](anima-unified-v20-study/assets/grids/grid_H1_raw_v20_noprior_candlelit_overtrain.jpg)

### Scale-Sweep Grids

**`E_raw_v20_z32` (bad_intent, step 448)**

![Scale sweep E_raw_v20_z32 step 448](anima-unified-v20-study/assets/grids/grid_E_raw_v20_z32_bad_intent_scales_s448.jpg)

**`E_raw_v20_z32` (bad_intent, step 2048)**

![Scale sweep E_raw_v20_z32 step 2048](anima-unified-v20-study/assets/grids/grid_E_raw_v20_z32_bad_intent_scales_s2048.jpg)

**`A_baseline_joint2` (candlelit, step 448)**

![Scale sweep A_baseline_joint2 step 448](anima-unified-v20-study/assets/grids/grid_A_baseline_joint2_candlelit_scales_s448.jpg)

**`A_baseline_joint2` (candlelit, step 2048)**

![Scale sweep A_baseline_joint2 step 2048](anima-unified-v20-study/assets/grids/grid_A_baseline_joint2_candlelit_scales_s2048.jpg)

**`B_raw_v20_minimal` (candlelit, step 448)**

![Scale sweep B_raw_v20_minimal step 448](anima-unified-v20-study/assets/grids/grid_B_raw_v20_minimal_candlelit_scales_s448.jpg)

**`B_raw_v20_minimal` (candlelit, step 2048)**

![Scale sweep B_raw_v20_minimal step 2048](anima-unified-v20-study/assets/grids/grid_B_raw_v20_minimal_candlelit_scales_s2048.jpg)

**`C_raw_v20_N2048` (candlelit, step 448)**

![Scale sweep C_raw_v20_N2048 step 448](anima-unified-v20-study/assets/grids/grid_C_raw_v20_N2048_candlelit_scales_s448.jpg)

**`C_raw_v20_N2048` (candlelit, step 2048)**

![Scale sweep C_raw_v20_N2048 step 2048](anima-unified-v20-study/assets/grids/grid_C_raw_v20_N2048_candlelit_scales_s2048.jpg)

**`D_raw_v20_mog` (candlelit, step 448)**

![Scale sweep D_raw_v20_mog step 448](anima-unified-v20-study/assets/grids/grid_D_raw_v20_mog_candlelit_scales_s448.jpg)

**`D_raw_v20_mog` (candlelit, step 2048)**

![Scale sweep D_raw_v20_mog step 2048](anima-unified-v20-study/assets/grids/grid_D_raw_v20_mog_candlelit_scales_s2048.jpg)

**`E2_raw_v20_z64` (candlelit, step 448)**

![Scale sweep E2_raw_v20_z64 step 448](anima-unified-v20-study/assets/grids/grid_E2_raw_v20_z64_candlelit_scales_s448.jpg)

**`E2_raw_v20_z64` (candlelit, step 2048)**

![Scale sweep E2_raw_v20_z64 step 2048](anima-unified-v20-study/assets/grids/grid_E2_raw_v20_z64_candlelit_scales_s2048.jpg)

**`E_raw_v20_z32` (candlelit, step 448)**

![Scale sweep E_raw_v20_z32 step 448](anima-unified-v20-study/assets/grids/grid_E_raw_v20_z32_candlelit_scales_s448.jpg)

**`E_raw_v20_z32` (candlelit, step 2048)**

![Scale sweep E_raw_v20_z32 step 2048](anima-unified-v20-study/assets/grids/grid_E_raw_v20_z32_candlelit_scales_s2048.jpg)

**`F_raw_v20_mog_z32` (candlelit, step 448)**

![Scale sweep F_raw_v20_mog_z32 step 448](anima-unified-v20-study/assets/grids/grid_F_raw_v20_mog_z32_candlelit_scales_s448.jpg)

**`F_raw_v20_mog_z32` (candlelit, step 2048)**

![Scale sweep F_raw_v20_mog_z32 step 2048](anima-unified-v20-study/assets/grids/grid_F_raw_v20_mog_z32_candlelit_scales_s2048.jpg)

**`G_raw_v20_mog_N2048_z32` (candlelit, step 448)**

![Scale sweep G_raw_v20_mog_N2048_z32 step 448](anima-unified-v20-study/assets/grids/grid_G_raw_v20_mog_N2048_z32_candlelit_scales_s448.jpg)

**`G_raw_v20_mog_N2048_z32` (candlelit, step 2048)**

![Scale sweep G_raw_v20_mog_N2048_z32 step 2048](anima-unified-v20-study/assets/grids/grid_G_raw_v20_mog_N2048_z32_candlelit_scales_s2048.jpg)

**`H1_raw_v20_noprior` (candlelit, step 448)**

![Scale sweep H1_raw_v20_noprior step 448](anima-unified-v20-study/assets/grids/grid_H1_raw_v20_noprior_candlelit_scales_s448.jpg)

**`H1_raw_v20_noprior` (candlelit, step 2048)**

![Scale sweep H1_raw_v20_noprior step 2048](anima-unified-v20-study/assets/grids/grid_H1_raw_v20_noprior_candlelit_scales_s2048.jpg)


---

## 8. Run Log & Observations

- **2026-12-16T05:17:52Z** | `A_baseline_joint2__candlelit__seed1__lr-tuned` (`A_baseline_joint2` / `candlelit`) | Peak `10.1` (`@t=448`), Final `7.6` (`@t=2048`), `R_overtrain=0.75`, `Mono_step τ=-0.07`, `MaxDD=2.8`, API `$0.1355`.
- **2026-12-16T05:28:17Z** | `E_raw_v20_z32__candlelit__seed1__lr-tuned` (`E_raw_v20_z32` / `candlelit`) | Peak `9.1` (`@t=768`), Final `8.7` (`@t=2048`), `R_overtrain=0.96`, `Mono_step τ=0.50`, `MaxDD=3.3`, API `$0.1355`.
- **2026-12-16T05:28:22Z** | `C_raw_v20_N2048__candlelit__seed1__lr-tuned` (`C_raw_v20_N2048` / `candlelit`) | Peak `3.8` (`@t=256`), Final `1.7` (`@t=2048`), `R_overtrain=0.43`, `Mono_step τ=-0.14`, `MaxDD=2.1`, API `$0.1380`.
- **2026-12-16T05:28:33Z** | `B_raw_v20_minimal__candlelit__seed1__lr-tuned` (`B_raw_v20_minimal` / `candlelit`) | Peak `5.6` (`@t=768`), Final `2.6` (`@t=2048`), `R_overtrain=0.47`, `Mono_step τ=-0.21`, `MaxDD=3.0`, API `$0.1388`.
- **2026-12-16T05:28:46Z** | `D_raw_v20_mog__candlelit__seed1__lr-tuned` (`D_raw_v20_mog` / `candlelit`) | Peak `5.3` (`@t=256`), Final `3.6` (`@t=2048`), `R_overtrain=0.68`, `Mono_step τ=0.14`, `MaxDD=2.6`, API `$0.1448`.
- **2026-12-16T05:42:00Z** | `G_raw_v20_mog_N2048_z32__candlelit__seed1__lr-tuned` (`G_raw_v20_mog_N2048_z32` / `candlelit`) | Peak `8.5` (`@t=2048`), Final `8.5` (`@t=2048`), `R_overtrain=1.00`, `Mono_step τ=0.43`, `MaxDD=1.2`, API `$0.1400`.
- **2026-12-16T05:42:08Z** | `E_raw_v20_z32__bad_intent__seed1__lr-tuned` (`E_raw_v20_z32` / `bad_intent`) | Peak `3.3` (`@t=448`), Final `2.4` (`@t=2048`), `R_overtrain=0.73`, `Mono_step τ=0.43`, `MaxDD=2.5`, API `$0.1426`.
- **2026-12-16T05:42:08Z** | `F_raw_v20_mog_z32__candlelit__seed1__lr-tuned` (`F_raw_v20_mog_z32` / `candlelit`) | Peak `5.4` (`@t=2048`), Final `5.4` (`@t=2048`), `R_overtrain=1.00`, `Mono_step τ=0.43`, `MaxDD=0.8`, API `$0.1400`.
- **2026-12-16T05:42:12Z** | `H1_raw_v20_noprior__candlelit__seed1__lr-tuned` (`H1_raw_v20_noprior` / `candlelit`) | Peak `5.4` (`@t=2048`), Final `5.4` (`@t=2048`), `R_overtrain=1.00`, `Mono_step τ=0.64`, `MaxDD=2.8`, API `$0.1420`.
- **2026-12-16T07:42:41Z** | `E2_raw_v20_z64__candlelit__seed1__lr-tuned` (`E2_raw_v20_z64` / `candlelit`) | Peak `4.1` (`@t=768`), Final `3.5` (`@t=2048`), `R_overtrain=0.86`, `Mono_step τ=0.36`, `MaxDD=2.9`, API `$0.1420`.

### Manual Study Notes

#### OpenAI Decisions API (`gpt-6-luna`, `POST /v1/decisions`) Full Cohort Synthesis

- **Cohort upgrade & cost efficiency:** Re-scored all 9 completed 2048-step runs (`8` `candlelit` configs `A..G + H1` + `1` `bad_intent` `E_raw_v20_z32`) plus full Tier J2 native 3-way `choice` order-swapped pairwise (`25` matchups, `400` calls) and native 256×256 4-tile audits (`15` audits) with `openai-decisions:gpt-6-luna` (`$0.10/M` input tokens, `$0` output tokens, exact probability-weighted expectations). Total incremental spend for the entire 9-run + dual Tier J2 sweep was **`$1.32`** (`~5.5×` cheaper than legacy `gpt-4.1-mini`/`gpt-4.1`), with zero integer-rounding quantization.
- **Cross-judge rank agreement (`gpt-6-luna` vs `gpt-4.1-mini`):** Spearman rank correlation across the 8 `candlelit` configs at step 2048 (calibrated `α*`) is **`ρ = +0.690`**. Both judges independently confirm:
  1. **`E_raw_v20_z32` is `#1` overall at step 2048** (`8.75` on `gpt-6-luna`, `20.78` on `gpt-4.1-mini`).
  2. **Clean two-axis structural separation:** Under continuous `gpt-6-luna` probabilities, **all four non-`z=4` raw configs** (`E=8.75`, `G=8.47`, `F=5.38`, `H1=5.36`) are overtraining-monotone (`R_overtrain = 0.96–1.00`, `τ = +0.43..+0.64`) and rank strictly ahead of **every `z=4` prior config** (`D=3.61`, `B=2.63`, `C=1.65`; `R_overtrain = 0.43–0.68`). Both `E` and `G` outperform `A_baseline_joint2` (`7.60`, `R_overtrain = 0.75`, `τ = -0.07`) at calibrated step 2048.
- **Key diagnostic finding — preservation is the remaining gap (not overcooking):** Because `gpt-6-luna` returns calibrated continuous probabilities rather than quantized integers, `Pres` smoothly penalizes background/identity drift. All finalists achieve near-perfect rendering cleanliness (`1-Art = 0.95–0.96`, native 256×256 4-tile quality `0.988–0.998`), whereas `A_baseline_joint2` retains higher preservation (`Pres = 0.86` at `α*=0.50`) than `E_raw_v20_z32` (`Pres = 0.62` at `α*=0.50`) and `G_raw_v20_mog_N2048_z32` (`Pres = 0.31` at `α*=1.00`). Consequently, in Tier J2 native 3-way `choice` pairwise at step 2048, `E(0.50)` sweeps `G(1.00)` (`8-0`, `+0.434`) and `H1(0.75)` (`5-1`, `+0.133`) and narrows the gap against `A(0.50)` to `2-1` (5 order flips = near parity), while at `s=1.0` `A` maintains a clear preservation edge (`6-0` vs `E`, `8-0` vs `G`). This sharpens the scientific target for Wave 6 (`E2_raw_v20_z64` and `E3_raw_v20_z32_B4_d36`): closing the preservation gap against `A` while retaining `raw_v20`'s `R_overtrain ≈ 1.00` monotonicity.

#### Wave 6A Finding — `z_dim` Scaling Law (`z = 4 -> 32 -> 64`: `B` vs `E` vs `E2_raw_v20_z64`, `candlelit`)

- **`z = 32` is confirmed as the unnormalized optimum; `z = 64` sharpens monotonicity slightly further but shows diminishing returns on preservation & peak strength:**
  - **`B` (`z=4`)**: Cal `Y_2048 = 2.63` (`R_over = 0.47`, `τ = -0.21`), `s=1.0` `Y_2048 = 0.07` (`R_over = 0.01`, `τ = -0.86`, `Pres = 0.03`) — bipolar collapse.
  - **`E` (`z=32`)**: Cal `Y_2048 = 8.75` (`α*=0.50`, `R_over = 0.96`, `τ = +0.50`, `Pres = 0.62`, `ρ = 0.95`), `s=1.0` `Y_2048 = 7.37` (`R_over = 0.94`, `Pres = 0.35`) — **#1 overall**.
  - **`E2` (`z=64`)**: Cal `Y_2048 = 3.54` (`α*=0.25`, `Pres = 0.83`, `R_over = 0.86`, `τ = +0.36`; at `s=0.50` heldout reaches `7.94`, `Pres = 0.61`, `1-Art = 0.96`, `hf = 0.96`), **`s=1.0` `Y_2048 = 5.61` (`R_over = 1.00`, `τ = +0.71` #1 overall, `MaxDD = 0.61` #1 lowest, `Pres = 0.29`, `hf = 0.91`)**.
- **Tier J2 native 3-way `choice` pairwise (`gpt-6-luna`, step 2048, `s=1.0`):** `E(z=32)` edges `E2(z=64)` **`4-3`** (`88%` consistent, margin `+0.056`), while `A_baseline_joint2` beats `E2` `7-0` (`+0.333`, vs `6-0`/`+0.262` over `E`). Native 256×256 4-tile quality remains spotless (`0.995` at step 448, `0.990` at step 2048).
- **Mechanistic confirmation:** Doubling `z_dim` from `32 -> 64` retains rock-solid overtraining stability (`s=1.0` `R_over = 1.00`, `τ = +0.71`, `hf = 0.91`) without improving `Pres` (`0.29` vs `0.35` at `s=1.0`; `0.61` vs `0.62` at `s=0.50`) — consistent with unnormalized `SharedDirectMLP([h, z])` amplifying `z`-over-`h` input energy. This leaves **`E3_raw_v20_z32_B4_d36`** (`z=32, B=4, d_lr_mult=36`) as the decisive Wave 6 test for waking the critic past `step_scale = 0.15` to boost preservation directly.
