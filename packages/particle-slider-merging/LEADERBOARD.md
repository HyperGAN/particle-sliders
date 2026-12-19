# Sliders Merge Leaderboard

Generated deterministically by `merging/export_leaderboard.py` strictly from verified on-disk `results/iter*.json` artifacts.
**Evidence rule:** A claim without a result file on disk does not exist.

- **Lane:** Particle Slider Merging (`slider_seat` / `merge`)
- **Champion Procedure:** [PROCEDURE.md](PROCEDURE.md) (Procedure v4.2)
- **Research Ledger:** [LEDGER.md](LEDGER.md)
- **Core SHA:** `cdd9c2830512` · **Generated:** `2026-12-19T21:30:41Z` · **Verified Result Files:** `2`

---

## 1. Champion Procedure v4.2

1. **Block-union** (never weight-average; preserves independent per-slider routing & strength rescaling)
2. **Attention-mass-weighted particle clustering** (`attention_mass` + deterministic weighted Lloyd `weighted_centers`)
3. **Gradient-importance hidden pruning** (1st-order Taylor saliency on `||W_u h||^2`)
4. **Per-source `W_d` rank factorisation** (independent per-source SVD; never shared `W_d` basis)
5. **Per-branch anchored ridge / TSVD refit** (anchor weights normalized by target energy; ridge/TSVD conditioning mandatory — plain LS explodes to `-28.6`)
6. **Scalar alpha check** (checks ensemble + worst-branch retention; vector alpha is killed)
7. **Worst-first repair + optional scaled FP8 storage** (closes 224-branch floor incl. hardest `192–223`; unscaled FP8 is killed)

---

## 2. Real Anima 224-Branch Standings (`Moonlit`, `Dusk` Canary, `N=3`)

| Iter | Candidate | GPU | N=2 Ens / Min / Dusk | N=3 Ens / Min / Dusk | Size vs Summed | Rescale x0.5/x1.5 | Result SHA-256 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `iter210` | `v4.2` | `NVIDIA L4` | 0.9974 / 0.9800 / 0.9965 | 0.9980 / 0.9802 / 0.9969 | 0.59x | 0.9750 | `b5bedebccdad` |

## 3. Real Anima `N=10` Battery & Hardest Range (`192–223`)

### `iter210` · `v4.2` (`packages/particle-slider-merging/results/iter210_v42_anima_real.json`, sha256 `b5bedebccdad`)

| N=10 Metric | Measured |
| :--- | :---: |
| Repaired Min Branch (all 224) | `0.9800` |
| Repaired Ensemble Mean | `0.9990` |
| Size vs Summed Singles | `0.61x` |
| Scaled FP8 Min Branch (Δ round-trip) | `0.9218` (`-0.058241`) |
| Unscaled FP8 Control Min *(KILLED)* | `-7.7850` |
| Triple Crossings Min | `0.9750` |
| Incremental Merge-In Min | `0.9445` |
| Unseen Audit Draws Min | `0.9730` |
| Shift/Scale Stress Min | `0.9611` |

| Branch Range | Base Min | Repaired Min | Repaired Mean | `<0.98` | `<0.90` | Repaired Count | Size vs Summed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0-31 | 0.5126 | 0.9832 | 0.9982 | 0 | 0 | 16 | 0.54x |
| 128-159 | 0.3410 | 0.9828 | 0.9993 | 0 | 0 | 20 | 0.66x |
| 160-191 | 0.1082 | 0.9800 | 0.9998 | 0 | 0 | 20 | 0.68x |
| **192-223** | 0.1524 | 0.9806 | 1.0000 | 0 | 0 | 20 | 0.74x |
| 32-63 | 0.8176 | 0.9826 | 0.9985 | 0 | 0 | 13 | 0.48x |
| 64-95 | 0.3559 | 0.9812 | 0.9986 | 0 | 0 | 19 | 0.57x |
| 96-127 | 0.5644 | 0.9837 | 0.9989 | 0 | 0 | 21 | 0.60x |

---

## 4. CPU Toy Harness Standings (`merging/v7.py`, Untouched Fresh Seeds)

Success bar at `N=4`: `mean >= 0.90`, `worst >= 0.80`, `size <= 2.0x single`, beats killed naive weight averaging by `>= +0.20`.

| Iter | Candidate | N | Mean Ret | Worst Ret | Cross-Interf | Unrel. Drift | Size vs Single | Oracle Gap | Naive Mean | N=4 Bar | Result SHA-256 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `iter000` | `cand_merge_iter000` | 2 | 0.9788 | 0.9706 | 0.0056 | 0.0024 | 1.44x | -0.0089 | 0.0404 | — | `e9296105d01f` |
| `iter000` | `cand_merge_iter000` | 3 | 0.9494 | 0.9260 | 0.0084 | 0.0022 | 1.75x | -0.0200 | -0.0048 | — | `e9296105d01f` |
| `iter000` | `cand_merge_iter000` | 4 | 0.9362 | 0.8911 | 0.0090 | 0.0043 | 1.96x | -0.0622 | 0.0088 | PASS | `e9296105d01f` |
| `iter000` | `cand_merge_iter000` | 6 | 0.9151 | 0.8222 | 0.0094 | 0.0038 | 3.01x | -0.1519 | 0.0073 | — | `e9296105d01f` |
| `iter000` | `cand_merge_iter000` | 8 | 0.9065 | 0.8348 | 0.0102 | 0.0051 | 4.11x | -0.2607 | 0.0015 | — | `e9296105d01f` |

---

## 5. Reference Board (Cofounder Frozen Benchmarks)

| Reference Arm | Status | N=2 | N=3 | N=4 | N=6 | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Ensemble-sum (uncompressed upper bound) | `REFERENCE` | ~0.976-0.984 | ~0.976-0.984 | ~0.976-0.984 | ~0.976-0.984 | Upper-bound reference (sum of uncompressed singles, Nx size). |
| Jointly trained oracle (same size) | `REFERENCE` | 0.950 | — | 0.917 | — | Same-size jointly trained reference oracle. |
| Champion v7 reference (17th fresh seed set) | `REFERENCE` | — | — | >=0.90 / >=0.80 bar | 0.890 / 0.863 worst | Cofounder frozen target bar (<=2.0x single size, >=+0.20 vs naive). |
| Naive weight averaging (KILLED) | `KILLED` | 0.354 | 0.164 | 0.086 | 0.043 | Permanently killed family; must never re-enter. |

---

## 6. Climb Iterations Standings

| Iter | Suite | Candidate | Hypothesis | Frozen Metrics | Verdict | Result File | SHA-256 |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- | :---: |
| `iter000` | `toy` | `cand_merge_iter000` | iter000 (toy) | N=4 mean=0.9362, worst=0.8911, size=1.96x, naive=0.0088, 17 seed sets | **BASELINE** | `packages/particle-slider-merging/results/iter000_v7_toy.json` | `e9296105d01f` |
| `iter210` | `anima_real` | `v4.2` | Procedure v4.2 (block-union + attention-mass clustering + Taylor hidden pruning + per-source Wd SVD + target-energy-normalized anchored ridge/TSVD + scalar alpha + worst-first repair + scaled FP8) preserves all 224 Anima branches including Dusk canary and N=10 hardest range 192-223. | N=2 ens=0.9974 dusk=0.9965, N=3 ens=0.9980 min=0.9802, N=10 min=0.9800, sFP8 min=0.9218 | **BASELINE** | `packages/particle-slider-merging/results/iter210_v42_anima_real.json` | `b5bedebccdad` |

---

## 7. Permanently Killed Families (Never Re-Enter)

| Family ID | Killed Approach | Why Killed |
| :--- | :--- | :--- |
| `weight_averaging` | Weight averaging (naive / perm / TIES / DARE / Fisher / RegMean) | Collapses routed particle adapters sharply with N (0.354 -> 0.043 toy; collapses Dusk canary on real Anima). |
| `global_only_mirage_refit` | Global ensemble-only refits ("mirage merges") | High ensemble sum masks catastrophic per-slider contribution and strength-rescaling collapse. |
| `shared_wd_basis` | Shared Wd basis | Couples independent slider down-projections; per-source Wd SVD is mandatory. |
| `weighted_refit` | Weighted refit (without energy-normalized per-branch anchoring) | Underperforms target-energy-normalized per-branch anchored ridge refit. |
| `extended_affine_refit` | Extended affine refit | Overfits calibration probes and degrades held-out / rescaled retention. |
| `plain_ls_refit` | Plain unconditioned LS / pinv refit | Explodes numerically under collinear probes (observed down to -28.6); ridge/TSVD conditioning is mandatory. |
| `vector_alpha` | Vector alpha (per-coordinate output scaling) | Breaks scalar strength monotonicity and overfits calibration probes; scalar alpha only. |
| `unscaled_fp8` | Unscaled FP8 storage | Destroys dynamic range and collapses branch retention; scaled float8_e4m3fn + FP32 scales required. |

---

## 8. Discovered Failure Cases & Next Hypotheses

### Discovered Failure Cases
- **`iter210`:** Branch 168 (transformer_blocks.21.attn1.to_q, 160-191): base=0.7579 -> repaired=0.9800 (worst_slider=dusk)
- **`iter210`:** Branch 164 (transformer_blocks.20.attn2.to_q, 160-191): base=0.7216 -> repaired=0.9805 (worst_slider=soft-floor45)
- **`iter210`:** Branch 203 (transformer_blocks.25.attn1.to_out.0, 192-223): base=0.8701 -> repaired=0.9806 (worst_slider=candlelit)
- **`iter210`:** Branch 171 (transformer_blocks.21.attn1.to_out.0, 160-191): base=0.8539 -> repaired=0.9809 (worst_slider=soft-floor45)
- **`iter210`:** Branch 76 (transformer_blocks.9.attn2.to_q, 64-95): base=0.3723 -> repaired=0.9812 (worst_slider=candlelit)

### Next Climb Hypotheses
- **`iter210`:** Branch 168 (transformer_blocks.21.attn1.to_q, range 160-191) base=0.7579 -> repaired=0.9800 (rung=gentle, worst_slider=dusk)
- **`iter210`:** Range 192-223: base_min=0.1524, repaired_min=0.9806, size_vs_summed=0.737x
