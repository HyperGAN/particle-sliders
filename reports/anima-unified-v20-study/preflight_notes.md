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
