### Stock-LR Pre-Flight Probe (`candlelit`, 128 steps, `max_train_seeds=4`, `stock` LR `g=0.014, d=0.021, prior=0.0406`)

Completed cleanly on Colab (`6.84 CU` total; `0` leaked sessions; `$0.4719 / $20.00` cumulative OpenAI spend incl. 6/6 judge qualification; SHA-256 receipt caching verified `396/396` hits at `$0.0000`).

#### Blinded OpenAI Vision Heldout Scores (`gpt-4.1-mini`)

| Config (GPU) | Step | `α*` (Search) | Cal. Comp | `s=1.0` Comp | `s=1.0` `ΔE` | `s=1.0` `art` | `s=1.0` Pres | `s=1.0` `Q` | `Mono_scale ρ` | `struct_pass` (`s=1.0`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `A_baseline_joint2` (A100) | 32 | `0.5` | `2.19` | `0.94` | `-0.062` | `0.125` | `0.312` | `0.300` | `0.086` | `100% (0/8)` |
| `A_baseline_joint2` (A100) | 64 | `1.0` | `17.19` | `17.19` | `+0.219` | `0.062` | `0.800` | `0.794` | `0.780` | `100% (0/8)` |
| `A_baseline_joint2` (A100) | 128 | `0.5`\* | `0.00`\* | `11.72` | `+0.156` | `0.094` | `0.725` | `0.694` | `0.698` | `100% (0/8)` |
| `B_raw_v20_minimal` (L4) | 32 | `0.25` | `2.81` | `0.00` | `+0.000` | `0.156` | `0.050` | `0.050` | `0.501` | `100% (0/8)` |
| `B_raw_v20_minimal` (L4) | 64 | `0.25` | `2.97` | `0.00` | `+0.344` | `0.250` | `0.000` | `0.000` | `0.690` | `100% (0/8)` |
| `B_raw_v20_minimal` (L4) | 128 | `0.25` | `7.19` | `0.00` | `+0.531` | `0.281` | `0.000` | `0.000` | `0.247` | `100% (0/8)` |

\*_At step 128, `A_baseline_joint2` peaked at `s=0.5` on `search` (`35.31` vs `33.66` at `s=1.5`), while on `heldout` it climbed cleanly with `0/8` structural failures at every scale: `s=1.0 → 11.72`, `s=1.5 → 26.43`, `s=2.0 → 30.02`. By contrast, stock-LR `B_raw_v20_minimal` destroyed preservation at `s=1.0` (`Pres=0.00`) and hit `2/8` (`s=1.5`) and `5/8` (`s=2.0`) structural failures._

#### Mechanistic Root Cause & Zero-Special-Cases Fix

- **Zero code bugs in `RawV20Game`, `PlainNormlessCritic`, `DirectPriorAdapter`, or `engine.py`**:
  1. **`g_loss ≈ 18.5` in B vs `3.56` in A** is purely `unified_v20_conditional_loss` `cond_ot` scaling linearly with target RMS (`ell_rms ≈ 1.0` for raw target velocity vs `≈ 0.15` for `noise_sigma=0.15` residual targets); `d_loss` remained rock-steady at `1.039` across steps `1–64`.
  2. **Overdrive & non-medoid collapse under `lr=0.014`**: Direct `prior.sample()` injects unaveraged `N(0, I_4)` (`||z||_rms = 2.0`, `10–15×` larger than `Joint2`'s softmax-averaged `||z_routed||_rms = 0.13`) across all 224 Anima attention layers, creating `3.5–4.5×` larger per-layer residual drive at `lr=0.014` (`0.158` spectral norm/step via `unified_v20_equil` Gram-polar).
  3. **Pure uniform base-LR scaling fixes both medoid and non-medoid particles**: In 4-block Anima-SNR CPU reproduction, scaling base `lr` uniformly to `0.1×–0.2×` stock (`stock_01x`: `0.0014/0.0021/0.00406`, `stock_02x`: `0.0028/0.0042/0.00812` — preserving raw `unified_v20`'s exact `d_lr_mult=1.5, prior_lr_mult=2.9` ratios with zero code hacks) eliminated the collapse and restored monotonic convergence (`orth_rms` `5×` lower; non-medoid particle cosine `+0.83` matching medoid).

#### Infrastructure & Hardware Parity Findings

- **Use `2× L4` (`SM89`, `2.73 CU/hr` each) for Waves 1–4**: `L4` proved `3.5×` cheaper than `A100` (`9.59 CU/hr`), faster per step/render on Anima (`2.90 s/step`, `2.40 s/img` vs `4.58 s/step`, `2.99 s/img`), avoided `H100`/`G4` boot timeouts and the 1-concurrent-A100 HTTP 412 cap, and guarantees identical SM89 hardware parity + bit-identical OFF renders (enabling 100% shared OFF OpenAI judge cache hits across runs).
- **Shared full teacher cache**: Pre-flight on A100 (SM80) vs L4 (SM89) produced distinct `teacher_cache_sha256` (`46a05a02...` vs `99a73d79...`); next `2× L4` LR-calibration probe (`B_raw_v20_minimal@stock_01x` vs `B_raw_v20_minimal@stock_02x`, `--max-train-seeds 0 --save-teacher-cache-tar`) builds the frozen 384-shard `teacher_caches/candlelit.tar.gz` once for bit-identical reuse across Waves 1–4.
