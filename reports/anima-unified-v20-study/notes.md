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

#### Wave 2b Settlement — ParticleGAN `0.19.0` (`unified_v21`) + HyperGAN `2.8.0` on Anima (`candlelit`, 2048 Steps)

Controlled upgrade study porting the Anima 2048-step overtraining benchmark onto `particlegan==0.19.0` (`unified_v21` / `unified_v21_equil`, `boundary_mode="strict"`) + `hypergan==2.8.0` (`7eb783bb`), reusing the exact frozen `candlelit` teacher cache (`sha256 = 2459d8b41e224636...`) on Colab `NVIDIA L4` and scoring with the identical `openai-decisions:gpt-6-luna` judge (`runs_decisions/*_v21_candlelit.json`, `tier_j2_decisions/candlelit_tier_j2_wave2b_*_v21_s1p00.json`; all archived `0.18.1` receipts preserved untouched).

##### Side-by-Side Comparison (`candlelit`, `gpt-6-luna` `/v1/decisions`, Fixed `s=1.0` & Calibrated `α*`)

| Arm & Engine | `s=1.0` Peak (step) | `s=1.0` `Y_448` | `s=1.0` `Y_2048` | `s=1.0` `R_over` | `s=1.0` `MaxDD` | `s=1.0` `τ` | `s=1.0` `AULC` | `HF_2048` | `Mono_scale ρ` | `vel_cos_2048` | `p_l1_2048` | Cal `Y_2048` (`α*`, `R_over`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `B_raw_v20_minimal` (`0.18.1:v20`) | `5.073` (`64`) | `1.965` | `0.072` | `0.014` | `5.001` | `-0.857` | `2.068` | `0.460` | `0.710` | `0.0521` | `0.09208` | `2.631` (`0.25`, `0.466`) |
| **`B_raw_v20_minimal` (`0.19.0:v21`)** | **`10.411` (`2048`)** | **`9.412`** | **`10.411`** | **`1.000`** | **`0.248`** | **`+0.571`** | **`9.368`** | **`0.947`** | **`0.988`** | **`0.5003`** | **`0.01521`** | **`6.690` (`0.50`, `0.815`)** |
| `A_baseline_joint2` (`0.18.1:v20`) | `10.074` (`448`) | `10.074` | `9.818` | `0.975` | `3.334` | `-0.286` | `8.391` | `1.003` | `0.900` | `0.3178` | `0.00000` | `7.596` (`0.50`, `0.754`) |
| **`A_baseline_joint2` (`0.19.0:v21`)** | **`10.563` (`768`)** | `9.834` | `8.339` | `0.789` | **`2.224`** | **`+0.214`** | **`9.641`** | `0.955` | **`0.975`** | **`0.4930`** | `0.00000` | `7.198` (`0.75`, **`0.847`**) |
| *Ref:* `E_raw_v20_z32` (`0.18.1:v20`) | `7.836` (`768`) | `7.560` | `7.373` | `0.941` | `3.541` | `+0.286` | `5.787` | `0.574` | `0.950` | `0.1260` | `0.06118` | `8.746` (`0.50`, `0.962`) |

##### Full 8-Milestone Trajectories (`0.19.0:unified_v21`, `s=1.0` Heldout + Velocity Telemetry)

| Step | `B_v21` `s=1.0 Y` | `B_v21` `ΔE` | `B_v21` `Pres` | `B_v21` `HF` | `B_v21` `vel_cos` | `B_v21` `p_l1` | `A_v21` `s=1.0 Y` | `A_v21` `ΔE` | `A_v21` `Pres` | `A_v21` `HF` | `A_v21` `vel_cos` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `64` | `9.158` | `+0.148` | `0.654` | `0.956` | `0.3742` | `0.00855` | `7.517` | `+0.140` | `0.554` | `0.963` | `0.4222` |
| `128` | `9.166` | `+0.181` | `0.536` | `0.987` | `0.4175` | `0.01340` | `9.118` | `+0.173` | `0.570` | `0.967` | `0.4516` |
| `256` | `9.403` | `+0.208` | `0.479` | `0.932` | `0.4700` | `0.01604` | `10.366` | `+0.189` | `0.580` | `0.938` | `0.4730` |
| `448` | `9.412` | `+0.194` | `0.494` | `0.935` | `0.4987` | `0.01717` | `9.834` | `+0.177` | `0.545` | `0.944` | `0.5022` |
| `768` | `9.280` | `+0.188` | `0.492` | `0.930` | `0.5023` | `0.01563` | **`10.563`** | `+0.201` | `0.527` | `0.950` | `0.5076` |
| `1024` | `9.164` | `+0.195` | `0.504` | `0.933` | `0.4949` | `0.01529` | `10.072` | `+0.182` | `0.539` | `0.940` | `0.4844` |
| `1536` | `9.726` | `+0.206` | `0.472` | `0.919` | `0.5078` | `0.01489` | `10.200` | `+0.182` | `0.536` | `0.936` | `0.5026` |
| `2048` | **`10.411`** | `+0.216` | `0.472` | `0.947` | `0.5003` | `0.01521` | `8.339` | `+0.164` | `0.494` | `0.955` | `0.4930` |

##### Tier J2 Order-Swapped Pairwise & Native 256×256 4-Tile Audit (`gpt-6-luna`, `s=1.0`, Step 2048)

| Matchup (`Anchor A` vs `Challenger B`, `s=1.0 @2048`) | Wins A | Wins B | Ties | Order Flips | Consistency | Mean Margin (`A−B`) | Receipt |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `B_v20` (`0.18.1`) vs **`B_v21` (`0.19.0`)** | `1` | **`7`** | `0` | `0` | **`100%`** | **`-0.407`** | `candlelit_tier_j2_wave2b_b_v21_s1p00.json` |
| `E_v20` (`0.18.1, z=32`) vs **`B_v21` (`0.19.0, z=4`)** | `1` | **`5`** | `0` | `2` | `75%` | **`-0.131`** | `candlelit_tier_j2_wave2b_b_v21_s1p00.json` |
| `A_v20` (`0.18.1`) vs `B_v21` (`0.19.0`) | `4` | `0` | `0` | `4` | `50%` | `+0.183` | `candlelit_tier_j2_wave2b_b_v21_s1p00.json` |
| `A_v21` (`0.19.0`) vs `B_v21` (`0.19.0`) | `3` | `2` | `0` | `3` | `62.5%` | `+0.056` | `candlelit_tier_j2_wave2b_a_v21_s1p00.json` |
| `A_v20` (`0.18.1`) vs `A_v21` (`0.19.0`) | `3` | `0` | `0` | `5` | `37.5%` | `+0.095` | `candlelit_tier_j2_wave2b_a_v21_s1p00.json` |

- **Native 256×256 4-Tile Quality (`s=1.0 @2048`):** `B_v21` achieves **`0.9982`** mean tile quality / `0.0036` broken (`-0.0012` vs OFF, cleaner than base OFF renders); `A_v21` achieves **`0.9927`** mean tile quality / `0.0059` broken (`+0.0012` vs OFF). Both arms pass `0/8` structural vetoes across all 8 milestones.
- **Training Telemetry (`train_log.jsonl`):** `B_v21` (`8714.8s` L4) logged `step_scale <= 0.151` on `1811/2048` steps (`88.4%`, first lock step `238`, `p_mem_max = 0.0`, `ema_rt_mean = +0.0298`); `A_v21` (`11980.6s` L4) logged `step_scale <= 0.151` on `1825/2048` steps (`89.1%`, first lock step `224`, `p_mem_max = 0.0`, `ema_rt_mean = -0.1210`). Crucially, even while spending `~89%` of steps at the `0.15` floor, `0.19.0:unified_v21` completely prevented `B`'s 1D bipolar drywall washout (`HF_2048 = 0.947` vs `0.460`, `vel_cos = 0.5003` vs `0.0521`, `particle_l1 = 0.01521` vs `0.09208`), confirming `0.19.0` fixes the core 2048-step overtraining collapse natively.
- **Arm 3 (`E_raw_v20_z32` `0.19.0:v21`) Early Telemetry & Deferred Status:** Before a transient Colab SSH `Broken pipe` at step 576 (`launch-20261219-091055`, L4), `E_v21` recorded `vel_cos = 0.3822 → 0.4135 → 0.4457 → 0.4466` at steps `64 / 128 / 256 / 448` (`2.4×` above `0.18.1` `E_v20`'s `0.1861 @448`), `vel_rms = 0.1167 → 0.1120` (vs `0.1630`), and `particle_l1 = 0.03147 → 0.02536` (vs `0.07737`, `-67%`), replicated at steps `64/128` in `launch-20261219-102319` (`vel_cos = 0.4031 / 0.4153`, `particle_l1 = 0.03108 / 0.03369`). Subsequent polite provisioning attempts across `11:40Z–12:12Z` hit a persistent 32-minute multi-tier Google Colab `HTTP 503` capacity outage (`L4`, `A100`, `G4`, `H100`; `0` active sessions verified); full 2048-step `E_v21` can be executed in one command once Colab recovers (see Section 1).
