# Leaderboard: `core_architecture` / `core`

Generated deterministically by `slider-forge compile` from committed `psf-readout-v1` records.
Denominators are fixed per cohort; `UNMEASURED` is never coerced to `0`.

## Cohort: `HyperGAN/particle-sliders` · `particle-joint2-r16-v1` · `paired-response-invariant`

- **Updates:** `0` · **ParticleGAN:** `0.18.0:unified_v20` · **Judge:** `local:paired_invariant` · **Metric:** `v1`
- **Fixed Seed Denominator:** `1`

| Candidate | Control | Verdict | Upstream | Seeds (95% CI) | Unmeasured | Primary Mean ± SD | Paired Delta | Interaction | USD | GPU-s |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `particle-joint2-r16-v1` | `single-pass-mean` | **PASS** | `current` | 1/1 [0.03, 1.00] | 0 | 0.0000 ± 0.0000 | -0.0025 | `n/a` | $0.00 | 0.0 |

## Cohort: `HyperGAN/particle-sliders` · `particle-joint2-r16-v1` · `paired-response-mse`

- **Updates:** `3000` · **ParticleGAN:** `0.17.0:unified_v17` · **Judge:** `local:paired_mse` · **Metric:** `v1`
- **Fixed Seed Denominator:** `1`

| Candidate | Control | Verdict | Upstream | Seeds (95% CI) | Unmeasured | Primary Mean ± SD | Paired Delta | Interaction | USD | GPU-s |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `particle-joint2-r16-v1` | `single-pass-mean` | **PASS** | `stale_upstream` | 1/1 [0.03, 1.00] | 0 | 0.1073 ± 0.0000 | -0.0091 | `n/a` | $0.00 | 0.0 |
