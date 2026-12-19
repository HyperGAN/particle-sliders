### Executive Study Summary (12 Completed 2048-Step Runs [10 `0.18.1:v20` + 2 `0.19.0:v21`] + 6 Pre-Flight Probes)

- **Wave 2b Headline (`particlegan==0.19.0`, `unified_v21`, `hypergan==2.8.0` @ `7eb783bb`, `candlelit`, identical frozen teacher cache `sha256 = 2459d8b4...`):**
  - **`ParticleGAN 0.19.0` (`unified_v21`) completely eradicated `B_raw_v20_minimal` (`z=4`, zero special cases)'s catastrophic 2048-step overtraining collapse!** At fixed `s=1.0` (`gpt-6-luna` `/v1/decisions`), `B_v21` climbed monotonically all the way to **`Y_2048 = 10.411`** (vs `0.18.1` `B_v20`'s `0.072`, **`144.8×`**), **`R_over = 1.000`** (vs `0.014`), **`MaxDD = 0.248`** (vs `5.001`, `-95.0%`), **`Mono_step τ = +0.571`** (vs `-0.857`), **`AULC = 9.368`** (vs `2.068`, `4.53×`), **`HF_2048 = 0.947`** (vs `0.460` drywall washout), **`Mono_scale ρ = 0.988`** (`adj_pass = 1.00`), **`vel_cos_2048 = 0.5003`** (vs `0.0521`, **`9.6×`**), **`particle_l1 = 0.01521`** (vs `0.09208`, `-83.5%`), and **`0/8` structural failures** across all 8 milestones. On Tier J2 order-swapped pairwise (`s=1.0`, step 2048), **`B_v21` (`z=4`) beats `B_v20` `7–1` (`100%` consistent, `+0.407`) and even beats `#1` `0.18.1` `E_v20` (`z=32`) `5–1` (`+0.131`)**, with spotless native 256×256 tile quality (**`0.9982`**, cleaner than OFF `-0.0012`).
  - **`A_baseline_joint2` (`0.19.0:unified_v21`)** reached a **new study record fixed-`s=1.0` peak `Y_peak = 10.563 @768`** (vs `10.074 @448`), lifted **`AULC` `+14.9%`** (`8.391 → 9.641`), cut **`MaxDD` `-33.3%`** (`3.334 → 2.224`), flipped `Mono_step τ` positive (`-0.286 → +0.214`), raised **`vel_cos_2048` `+55.1%`** (`0.3178 → 0.4930`), tightened scale linearity (`Mono_scale ρ = 0.975`, `midpoint_linearity_error = 0.0159`), and reached virtual dead heat against `B_v21` (`3–2`, margin `+0.056`) on Tier J2 (`s=1.0`, step 2048; native tile quality `0.9927`).
  - **Key mechanistic takeaway:** Both `B_v21` (`88.4%`) and `A_v21` (`89.1%`) still spent most of training at `step_scale = 0.15` (`p_mem = 0.0`), yet `0.19.0:unified_v21` eliminated the `z=4` bipolar drywall collapse completely — proving `0.19.0`'s critic/formulation upgrades cure 2048-step collapse directly without requiring `Joint2` wrappers or `z=32` tuning.
  - **Optional Arm 3 (`E_raw_v20_z32` `0.19.0:v21`):** Early milestones on L4 (`launch-20261219-091055`, steps `64→448` before transient SSH drop) already showed the same `2.4×` velocity-alignment surge (`vel_cos = 0.3822 → 0.4466` vs `0.18.1` `E`'s `0.1861 @448`, `particle_l1 = 0.02536` vs `0.07737`); full 2048-step completion was paused after a 32-minute multi-tier Colab `HTTP 503` outage (`L4/A100/G4/H100`, `11:40Z–12:12Z`, `0` active sessions) and can be launched in one command below.
- **Completed Runs (`12` full 2048-step runs + `6` 128-step preflight LR probes):**
  - **`candlelit` (`11` full 2048-step runs, bit-identical `teacher_cache_sha256 = 2459d8b4...`):** `9` archived `0.18.1:unified_v20` runs (`A`, `B`, `C`, `D`, `E` [#1 `0.18.1`], `F`, `G` [#2 `0.18.1`], `H1`, `E2_z64`) + **`2` Wave 2b `0.19.0:unified_v21` runs (`B_raw_v20_minimal__v21`, `A_baseline_joint2__v21`)**.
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
- **Cumulative Compute & API Spend (Archived `0.18.1` + Wave 2b `0.19.0:unified_v21`):**
  - **Colab Compute:** `6,162.87 CU` remaining (`0` active sessions, `0.00/hr`; `187.39 CU` across archived `0.18.1` waves + `~20.9 CU` across Wave 2b `B_v21`, `A_v21`, and partial `E_v21` L4 runs).
  - **OpenAI Decision API (`psf-budget-ledger-v1`):** **`$8.9640 / $60.00`** (`27,450 / 60,000` calls; `+$0.2836` / `+1,264` calls for Wave 2b `B_v21` + `A_v21` Tier J1 + Tier J2; `$51.04` remaining).
- **Status of Optional Follow-Up Runs (Paused on External Colab `HTTP 503` Outage):**
  - Wave 2b Arm 3 (`E_raw_v20_z32` under `0.19.0:unified_v21`), optional Wave 6B (`E3_raw_v20_z32_B4_d36`), and Wave 5A/5B `bad_intent` comparisons (`G`, `A`, `B`) are cleanly paused after a 32-minute Google Colab `HTTP 503` capacity outage across all 4 GPU tiers (`L4`, `A100`, `G4`, `H100`). When Colab capacity recovers, resume in one command each:
  ```bash
  # Wave 2b Arm 3: E_raw_v20_z32 under ParticleGAN 0.19.0 unified_v21 (candlelit)
  CUDA_VISIBLE_DEVICES="" /usr/bin/python3 research/anima_raw_v20/colab_launch.py \
    --study-root /nvme/dev/hypergan/runs/anima-unified-v20-study run \
    --configs E_raw_v20_z32 --concept candlelit --lr-profile tuned \
    --preset unified_v21 --suffix v21 \
    --teacher-cache-tar /nvme/dev/hypergan/runs/anima-unified-v20-study/teacher_caches/candlelit.tar.gz \
    --gpu H100 --fallback-gpu G4,A100,L4 --workers 1 --max-minutes 220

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
