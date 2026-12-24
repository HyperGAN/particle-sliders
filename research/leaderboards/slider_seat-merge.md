# Leaderboard: `slider_seat` / `merge`

Generated deterministically by `slider-forge compile` from committed `psf-readout-v1` records.
Denominators are fixed per cohort; `UNMEASURED` is never coerced to `0`.

## Cohort: `HyperGAN/particle-sliders` · `anima-turbo-routed-particles-v1` · `v42-anima-224branch-merge`

- **Updates:** `0` · **ParticleGAN:** `0.19.0:unified_v21` · **Judge:** `local:anima_224_block_retention_fp64` · **Metric:** `v42-anima-224-v1`
- **Fixed Seed Denominator:** `1`

| Candidate | Control | Verdict | Upstream | Seeds (95% CI) | Unmeasured | Primary Mean ± SD | Paired Delta | Interaction | USD | GPU-s |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `iter211` | `naive_weight_average` | **PASS** | `stale_upstream` | 1/1 [0.03, 1.00] | 0 | 0.9801 ± 0.0000 | +15.7764 | `n/a` | $0.00 | 2000.0 |
| `iter212` | `naive_weight_average` | **PASS** | `stale_upstream` | 1/1 [0.03, 1.00] | 0 | 0.9800 ± 0.0000 | +15.7764 | `n/a` | $0.00 | 1031.6 |
| `iter213_combined` | `naive_weight_average` | **PASS** | `stale_upstream` | 1/1 [0.03, 1.00] | 0 | 0.9801 ± 0.0000 | +15.7764 | `n/a` | $0.00 | 1911.9 |
| `iter214` | `naive_weight_average` | **PASS** | `stale_upstream` | 1/1 [0.03, 1.00] | 0 | 0.9801 ± 0.0000 | +15.7764 | `n/a` | $0.00 | 2166.0 |
| `iter215` | `naive_weight_average` | **PASS** | `stale_upstream` | 1/1 [0.03, 1.00] | 0 | 0.9801 ± 0.0000 | +15.7764 | `n/a` | $0.00 | 1915.5 |
| `v4.2` | `naive_weight_average` | **PASS** | `stale_upstream` | 1/1 [0.03, 1.00] | 0 | 0.9800 ± 0.0000 | +15.7764 | `n/a` | $0.00 | 1211.3 |

## Cohort: `HyperGAN/particle-sliders` · `routed-particle-toy-v7` · `v42-toy-multi-slider-merge`

- **Updates:** `0` · **ParticleGAN:** `0.19.0:unified_v21` · **Judge:** `local:v42_toy_retention_fp64` · **Metric:** `v42-toy-v7-v1`
- **Fixed Seed Denominator:** `5`

| Candidate | Control | Verdict | Upstream | Seeds (95% CI) | Unmeasured | Primary Mean ± SD | Paired Delta | Interaction | USD | GPU-s |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cand_merge_iter000` | `naive_weight_averaging` | **PASS** | `stale_upstream` | 5/5 [0.48, 1.00] | 0 | 0.9362 ± 0.0122 | +0.9274 | `n/a` | $0.00 | 0.0 |
| `iter211_minimax_ridge_cv` | `naive_weight_averaging` | **PASS** | `stale_upstream` | 5/5 [0.48, 1.00] | 0 | 0.9370 ± 0.0115 | +0.9283 | `n/a` | $0.00 | 0.0 |
| `iter212_fp8_refit_and_group_scale` | `naive_weight_averaging` | **PASS** | `stale_upstream` | 5/5 [0.48, 1.00] | 0 | 0.9344 ± 0.0119 | +0.9257 | `n/a` | $0.00 | 0.0 |
| `iter214_v43_guarded` | `naive_weight_averaging` | **PASS** | `stale_upstream` | 5/5 [0.48, 1.00] | 0 | 0.9379 ± 0.0121 | +0.9291 | `n/a` | $0.00 | 0.0 |
| `iter215_v43_champion` | `naive_weight_averaging` | **PASS** | `stale_upstream` | 5/5 [0.48, 1.00] | 0 | 0.9384 ± 0.0127 | +0.9297 | `n/a` | $0.00 | 0.0 |
