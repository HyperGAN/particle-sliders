# Leaderboard: `core_architecture` / `core`

Generated deterministically by `slider-forge compile` from committed `psf-readout-v1` records.
Denominators are fixed per cohort; `UNMEASURED` is never coerced to `0`.

## Cohort: `HyperGAN/particle-sliders` · `particle-joint2-r16-v1` · `paired-response-invariant`

- **Updates:** `0` · **ParticleGAN:** `0.18.0:unified_v20` · **Judge:** `local:paired_invariant` · **Metric:** `v1`
- **Fixed Seed Denominator:** `1`

| Candidate | Control | Verdict | Upstream | Seeds (95% CI) | Unmeasured | Primary Mean ± SD | Paired Delta | Interaction | USD | GPU-s |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `particle-joint2-r16-v1` | `single-pass-mean` | **PASS** | `stale_upstream` | 1/1 [0.03, 1.00] | 0 | 0.0000 ± 0.0000 | -0.0025 | `n/a` | $0.00 | 0.0 |

## Cohort: `HyperGAN/particle-sliders` · `identity-preservation-v1-pg018` · `identity-sign-background-preservation`

- **Updates:** `120` · **ParticleGAN:** `0.18.0:unified_v20` · **Judge:** `local:identity_preservation_fp64` · **Metric:** `identity-preservation-v1-pg018`
- **Fixed Seed Denominator:** `5`

| Candidate | Control | Verdict | Upstream | Seeds (95% CI) | Unmeasured | Primary Mean ± SD | Paired Delta | Interaction | USD | GPU-s |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cand_joint2-tail_plus_anchor_pg018` | `cand_joint2_pg018` | **PASS** | `stale_upstream` | 5/5 [0.48, 1.00] | 0 | 0.1862 ± 0.0576 | +0.1163 | `overlap` | $0.00 | 451.5 |

## Cohort: `HyperGAN/particle-sliders` · `identity-preservation-v1-pg018` · `identity-sign-background-preservation`

- **Updates:** `120` · **ParticleGAN:** `0.19.0:unified_v21` · **Judge:** `local:identity_preservation_fp64` · **Metric:** `identity-preservation-v1-pg018`
- **Fixed Seed Denominator:** `5`

| Candidate | Control | Verdict | Upstream | Seeds (95% CI) | Unmeasured | Primary Mean ± SD | Paired Delta | Interaction | USD | GPU-s |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cand_joint2-tail_plus_anchor_pg018` | `cand_joint2_pg018` | **PASS** | `stale_upstream` | 5/5 [0.48, 1.00] | 0 | 0.0410 ± 0.0160 | +0.1336 | `overlap` | $0.00 | 517.5 |

## Cohort: `HyperGAN/particle-sliders` · `particle-joint2-r16-v1` · `paired-response-mse`

- **Updates:** `3000` · **ParticleGAN:** `0.17.0:unified_v17` · **Judge:** `local:paired_mse` · **Metric:** `v1`
- **Fixed Seed Denominator:** `1`

| Candidate | Control | Verdict | Upstream | Seeds (95% CI) | Unmeasured | Primary Mean ± SD | Paired Delta | Interaction | USD | GPU-s |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `particle-joint2-r16-v1` | `single-pass-mean` | **PASS** | `stale_upstream` | 1/1 [0.03, 1.00] | 0 | 0.1073 ± 0.0000 | -0.0091 | `n/a` | $0.00 | 0.0 |

## Cohort: `HyperGAN/particle-sliders` · `paired-lb-v2-pg018` · `paired-response-settle`

- **Updates:** `60` · **ParticleGAN:** `0.18.0:unified_v20` · **Judge:** `local:paired_lb_fp64` · **Metric:** `paired-lb-v2-pg018`
- **Fixed Seed Denominator:** `5`

| Candidate | Control | Verdict | Upstream | Seeds (95% CI) | Unmeasured | Primary Mean ± SD | Paired Delta | Interaction | USD | GPU-s |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cand_joint2_shared_net_r16_v1` | `cand_knockout_blind_critic_v1` | **PASS** | `stale_upstream` | 5/5 [0.48, 1.00] | 0 | 0.0772 ± 0.0185 | +3.3325 | `n/a` | $0.00 | 382.4 |

## Cohort: `HyperGAN/particle-sliders` · `paired-lb-v2-pg018` · `paired-response-settle`

- **Updates:** `60` · **ParticleGAN:** `0.19.0:unified_v21` · **Judge:** `local:paired_lb_fp64` · **Metric:** `paired-lb-v2-pg018`
- **Fixed Seed Denominator:** `5`

| Candidate | Control | Verdict | Upstream | Seeds (95% CI) | Unmeasured | Primary Mean ± SD | Paired Delta | Interaction | USD | GPU-s |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cand_joint2_shared_net_r16_v1` | `cand_knockout_blind_critic_v1` | **PASS** | `stale_upstream` | 5/5 [0.48, 1.00] | 0 | 0.0242 ± 0.0043 | +1.6991 | `n/a` | $0.00 | 470.4 |
