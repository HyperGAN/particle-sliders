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
