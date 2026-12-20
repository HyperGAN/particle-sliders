# Sliders Merge Leaderboard

Generated deterministically by `merging/export_leaderboard.py` strictly from verified on-disk `results/iter*.json` artifacts.
**Evidence rule:** A claim without a result file on disk does not exist.

- **Lane:** Particle Slider Merging (`slider_seat` / `merge`)
- **Current Champion:** `iter215` (`iter215`, Procedure v4.3) — **PROMOTED over v4.2**
- **Champion Procedure:** [PROCEDURE.md](PROCEDURE.md) (Procedure v4.3)
- **Research Ledger:** [LEDGER.md](LEDGER.md)
- **Core SHA:** `61f5f7565f66` · **Generated:** `2026-12-20T01:56:26Z` · **Verified Result Files:** `11`

---

## 1. Champion Procedure v4.3 & Current Standing

**PROMOTED NEW CHAMPION:** `iter215` (`iter215`, sha256 `e1797f3d8b76`) — scaled FP8 min 0.9218 -> 0.9563 (+0.0345); repaired branches 129 -> 79 (-50); N=10 size 0.611x -> 0.544x (-0.067x).

| Frozen Metric (224-Branch Anima N=10) | Baseline `iter210` (`v4.2`) | Champion `iter215` (`iter215`) | Delta |
| :--- | :---: | :---: | :---: |
| Base Min Branch (pre-repair) | `0.1082` | `0.5319` | `+0.4237` |
| Repaired Min Branch (all 224) | `0.9800` | `0.9801` | `+0.0001` |
| Repaired Branches Count | `129` | `79` | `-50` |
| Size vs Summed Singles | `0.611x` | `0.544x` | `-0.067` |
| Scaled FP8 Min Branch | `0.9218` | `0.9563` | `+0.0345` |
| Scaled FP8 Hardest `192–223` Min | `0.9218` | `0.9631` | `+0.0413` |
| Unseen Audit Draws Min | `0.9730` | `0.9727` | `-0.0004` |
| Unseen Audit + Scaled FP8 Min | `0.9258` | `0.9510` | `+0.0252` |

1. **Block-union** (never weight-average; preserves independent per-slider routing & strength rescaling)
2. **Attention-mass-weighted particle clustering** (`attention_mass` + deterministic weighted Lloyd `weighted_centers`)
3. **Gradient-importance hidden pruning** (1st-order Taylor saliency on `||W_u h||^2`)
4. **Per-source `W_d` rank factorisation** (independent per-source SVD; never shared `W_d` basis)
5. **Per-branch anchored ridge / TSVD refit** (anchor weights normalized by target energy; ridge/TSVD conditioning mandatory — plain LS explodes to `-28.6`)
6. **Scalar alpha check** (checks ensemble + worst-branch retention; vector alpha is killed)
7. **Worst-first repair + optional scaled FP8 storage** (closes 224-branch floor incl. hardest `192–223`; unscaled FP8 is killed)
8. **Procedure v4.3 extensions (`particle_slider_merging.v43`):** exact Procedure v4.2 + `per_row` scaled FP8 delegation for `N <= 3` (zero regression on N=2/N=3/rescaling/triples), paired with 3-fold leak-free minimax ridge-CV + cov-weighted `up`-SVD, 3-way leak-free `x_train`-only FP8 gate (`per_row` / `group_32_pure` / OOF-gated `group_32_refit`), and exact full-space (`G_U = up_q^T up_q`) OOF+jitter FP8-guarded worst-first repair for `N >= 4`.

---

## 2. Real Anima 224-Branch Standings (`Moonlit`, `Dusk` Canary, `N=3`)

| Rank | Iter | Candidate | GPU | N=2 Ens / Min / Dusk | N=2 sFP8 / Audit | N=3 Ens / Min / Dusk | N=3 sFP8 | Size vs Summed | Rescale x0.5/x1.5 | Result SHA-256 |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `iter215` | `iter215` ★ | `NVIDIA L4` | 0.9974 / 0.9800 / 0.9965 | 0.9721 / 0.9754 | 0.9980 / 0.9802 / 0.9969 | 0.9701 | 0.593x | 0.9750 | `e1797f3d8b76` |
| 2 | `iter210` | `v4.2` | `NVIDIA L4` | 0.9974 / 0.9800 / 0.9965 | 0.9721 / 0.9754 | 0.9980 / 0.9802 / 0.9969 | 0.9701 | 0.593x | 0.9750 | `b5bedebccdad` |
| 3 | `iter214` | `iter214` | `NVIDIA L4` | 0.9975 / 0.9800 / 0.9965 | 0.9183 / 0.9681 | 0.9981 / 0.9802 / 0.9969 | 0.9519 | 0.589x | 0.9681 | `f2485b142d1a` |
| 4 | `iter212` | `iter212` | `NVIDIA L4` | 0.9974 / 0.9800 / 0.9965 | 0.8815 / 0.9754 | 0.9980 / 0.9802 / 0.9969 | 0.9049 | 0.593x | 0.9750 | `475a57b4dc54` |
| 5 | `iter211` | `iter211` | `NVIDIA L4` | 0.9975 / 0.9800 / 0.9966 | 0.9300 / 0.9636 | 0.9982 / 0.9802 / 0.9970 | 0.8792 | 0.589x | 0.9636 | `d74de7207478` |
| 6 | `iter213` | `iter213_combined` | `NVIDIA L4` | 0.9975 / 0.9800 / 0.9966 | 0.8615 / 0.9636 | 0.9982 / 0.9802 / 0.9970 | 0.9016 | 0.589x | 0.9636 | `7c74fa3cff8f` |

## 3. Real Anima `N=10` Battery Standings & Hardest Range (`192–223`)

### Head-to-Head N=10 Ranking (All 224 Branches)

| Rank | Iter | Candidate | Verdict | Base Min | Repaired Min | Repaired | Size/Sum | Scaled FP8 Min (Ratio) | Audit Min | Audit+sFP8 | `192–223` Min | Triple | Incr | Shift | SHA-256 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `iter215` | `iter215` | **KEEP** **CHAMPION** | 0.5319 | **0.9801** | 79 | 0.544x | **0.9563** (0.293x) | 0.9727 | 0.9510 | 0.9810 | 0.9727 | 0.9446 | 0.9580 | `e1797f3d8b76` |
| 2 | `iter210` | `v4.2` | **BASELINE** | 0.1082 | **0.9800** | 129 | 0.611x | **0.9218** (0.271x) | 0.9730 | 0.9258 | 0.9806 | 0.9750 | 0.9445 | 0.9611 | `b5bedebccdad` |
| 3 | `iter214` | `iter214` | **REFINE** | 0.5319 | **0.9801** | 76 | 0.539x | **0.9143** (0.293x) | 0.9727 | 0.9131 | 0.9810 | 0.9683 | 0.9446 | 0.9580 | `f2485b142d1a` |
| 4 | `iter212` | `iter212` | **REFINE** | 0.1082 | **0.9800** | 129 | 0.611x | **0.9512** (0.293x) | 0.9730 | 0.9507 | 0.9806 | 0.9750 | 0.9445 | 0.9611 | `475a57b4dc54` |
| 5 | `iter211` | `iter211` | **REFINE** | 0.5319 | **0.9801** | 76 | 0.539x | **0.8802** (0.273x) | 0.9727 | 0.8788 | 0.9810 | 0.9629 | 0.9427 | 0.9580 | `d74de7207478` |
| 6 | `iter213` | `iter213_combined` | **REFINE** | 0.5319 | **0.9801** | 76 | 0.539x | **0.9143** (0.295x) | 0.9727 | 0.9131 | 0.9810 | 0.9629 | 0.9427 | 0.9580 | `7c74fa3cff8f` |

### `iter215` · `iter215` (`packages/particle-slider-merging/results/iter215_v43_champion_anima_real.json`, sha256 `e1797f3d8b76`)

| N=10 Metric | Measured |
| :--- | :---: |
| Base Min -> Repaired Min (all 224) | `0.5319` -> **`0.9801`** |
| Repaired Ensemble Mean / Repaired Branches | `0.9991` / `79` |
| Size vs Summed Singles | `0.544x` |
| Scaled FP8 Min Branch (Δ vs FP32 / Ratio) | **`0.9563`** (`-0.0238` / `0.293x`) |
| Unscaled FP8 Control Min *(KILLED)* | `skipped (--skip-killed-controls; frozen in iter210)` |
| Triple Crossings Min | `0.9727` |
| Incremental Merge-In Min | `0.9446` |
| Unseen Audit Draws Min (Audit + sFP8) | `0.9727` (`0.9510`) |
| Shift/Scale Stress Min | `0.9580` |

| Branch Range | Base Min | Repaired Min | Repaired Mean | `<0.98` | `<0.90` | Repaired Count | Size vs Summed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0-31 | 0.7766 | 0.9833 | 0.9983 | 0 | 0 | 5 | 0.437x |
| 128-159 | 0.7163 | 0.9815 | 0.9994 | 0 | 0 | 17 | 0.636x |
| 160-191 | 0.5646 | 0.9801 | 0.9998 | 0 | 0 | 19 | 0.675x |
| **192-223** | 0.5319 | 0.9810 | 1.0000 | 0 | 0 | 20 | 0.742x |
| 32-63 | 0.9646 | 0.9861 | 0.9991 | 0 | 0 | 1 | 0.368x |
| 64-95 | 0.7041 | 0.9815 | 0.9989 | 0 | 0 | 5 | 0.437x |
| 96-127 | 0.8268 | 0.9802 | 0.9984 | 0 | 0 | 12 | 0.512x |

### `iter210` · `v4.2` (`packages/particle-slider-merging/results/iter210_v42_anima_real.json`, sha256 `b5bedebccdad`)

| N=10 Metric | Measured |
| :--- | :---: |
| Base Min -> Repaired Min (all 224) | `0.1082` -> **`0.9800`** |
| Repaired Ensemble Mean / Repaired Branches | `0.9990` / `129` |
| Size vs Summed Singles | `0.611x` |
| Scaled FP8 Min Branch (Δ vs FP32 / Ratio) | **`0.9218`** (`-0.0582` / `0.271x`) |
| Unscaled FP8 Control Min *(KILLED)* | `-7.7850` |
| Triple Crossings Min | `0.9750` |
| Incremental Merge-In Min | `0.9445` |
| Unseen Audit Draws Min (Audit + sFP8) | `0.9730` (`0.9258`) |
| Shift/Scale Stress Min | `0.9611` |

| Branch Range | Base Min | Repaired Min | Repaired Mean | `<0.98` | `<0.90` | Repaired Count | Size vs Summed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0-31 | 0.5126 | 0.9832 | 0.9982 | 0 | 0 | 16 | 0.542x |
| 128-159 | 0.3410 | 0.9828 | 0.9993 | 0 | 0 | 20 | 0.665x |
| 160-191 | 0.1082 | 0.9800 | 0.9998 | 0 | 0 | 20 | 0.685x |
| **192-223** | 0.1524 | 0.9806 | 1.0000 | 0 | 0 | 20 | 0.737x |
| 32-63 | 0.8176 | 0.9826 | 0.9985 | 0 | 0 | 13 | 0.483x |
| 64-95 | 0.3559 | 0.9812 | 0.9986 | 0 | 0 | 19 | 0.569x |
| 96-127 | 0.5644 | 0.9837 | 0.9989 | 0 | 0 | 21 | 0.596x |

### `iter214` · `iter214` (`packages/particle-slider-merging/results/iter214_v43_guarded_anima_real.json`, sha256 `f2485b142d1a`)

| N=10 Metric | Measured |
| :--- | :---: |
| Base Min -> Repaired Min (all 224) | `0.5319` -> **`0.9801`** |
| Repaired Ensemble Mean / Repaired Branches | `0.9991` / `76` |
| Size vs Summed Singles | `0.539x` |
| Scaled FP8 Min Branch (Δ vs FP32 / Ratio) | **`0.9143`** (`-0.0658` / `0.293x`) |
| Unscaled FP8 Control Min *(KILLED)* | `skipped (--skip-killed-controls; frozen in iter210)` |
| Triple Crossings Min | `0.9683` |
| Incremental Merge-In Min | `0.9446` |
| Unseen Audit Draws Min (Audit + sFP8) | `0.9727` (`0.9131`) |
| Shift/Scale Stress Min | `0.9580` |

| Branch Range | Base Min | Repaired Min | Repaired Mean | `<0.98` | `<0.90` | Repaired Count | Size vs Summed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0-31 | 0.7786 | 0.9833 | 0.9983 | 0 | 0 | 5 | 0.437x |
| 128-159 | 0.7163 | 0.9815 | 0.9994 | 0 | 0 | 17 | 0.636x |
| 160-191 | 0.5646 | 0.9801 | 0.9998 | 0 | 0 | 19 | 0.675x |
| **192-223** | 0.5319 | 0.9810 | 1.0000 | 0 | 0 | 20 | 0.737x |
| 32-63 | 0.9646 | 0.9861 | 0.9991 | 0 | 0 | 1 | 0.368x |
| 64-95 | 0.7041 | 0.9815 | 0.9989 | 0 | 0 | 5 | 0.437x |
| 96-127 | 0.8268 | 0.9802 | 0.9981 | 0 | 0 | 9 | 0.483x |

### `iter212` · `iter212` (`packages/particle-slider-merging/results/iter212_fp8_refit_anima_real.json`, sha256 `475a57b4dc54`)

| N=10 Metric | Measured |
| :--- | :---: |
| Base Min -> Repaired Min (all 224) | `0.1082` -> **`0.9800`** |
| Repaired Ensemble Mean / Repaired Branches | `0.9990` / `129` |
| Size vs Summed Singles | `0.611x` |
| Scaled FP8 Min Branch (Δ vs FP32 / Ratio) | **`0.9512`** (`-0.0288` / `0.293x`) |
| Unscaled FP8 Control Min *(KILLED)* | `skipped (--skip-killed-controls; frozen in iter210)` |
| Triple Crossings Min | `0.9750` |
| Incremental Merge-In Min | `0.9445` |
| Unseen Audit Draws Min (Audit + sFP8) | `0.9730` (`0.9507`) |
| Shift/Scale Stress Min | `0.9611` |

| Branch Range | Base Min | Repaired Min | Repaired Mean | `<0.98` | `<0.90` | Repaired Count | Size vs Summed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0-31 | 0.5126 | 0.9832 | 0.9982 | 0 | 0 | 16 | 0.542x |
| 128-159 | 0.3410 | 0.9828 | 0.9993 | 0 | 0 | 20 | 0.665x |
| 160-191 | 0.1082 | 0.9800 | 0.9998 | 0 | 0 | 20 | 0.685x |
| **192-223** | 0.1524 | 0.9806 | 1.0000 | 0 | 0 | 20 | 0.737x |
| 32-63 | 0.8176 | 0.9826 | 0.9985 | 0 | 0 | 13 | 0.483x |
| 64-95 | 0.3559 | 0.9812 | 0.9986 | 0 | 0 | 19 | 0.569x |
| 96-127 | 0.5644 | 0.9837 | 0.9989 | 0 | 0 | 21 | 0.596x |

### `iter211` · `iter211` (`packages/particle-slider-merging/results/iter211_minimax_cv_anima_real.json`, sha256 `d74de7207478`)

| N=10 Metric | Measured |
| :--- | :---: |
| Base Min -> Repaired Min (all 224) | `0.5319` -> **`0.9801`** |
| Repaired Ensemble Mean / Repaired Branches | `0.9991` / `76` |
| Size vs Summed Singles | `0.539x` |
| Scaled FP8 Min Branch (Δ vs FP32 / Ratio) | **`0.8802`** (`-0.0999` / `0.273x`) |
| Unscaled FP8 Control Min *(KILLED)* | `skipped (--skip-killed-controls; frozen in iter210)` |
| Triple Crossings Min | `0.9629` |
| Incremental Merge-In Min | `0.9427` |
| Unseen Audit Draws Min (Audit + sFP8) | `0.9727` (`0.8788`) |
| Shift/Scale Stress Min | `0.9580` |

| Branch Range | Base Min | Repaired Min | Repaired Mean | `<0.98` | `<0.90` | Repaired Count | Size vs Summed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0-31 | 0.7786 | 0.9832 | 0.9983 | 0 | 0 | 5 | 0.437x |
| 128-159 | 0.7169 | 0.9815 | 0.9994 | 0 | 0 | 17 | 0.636x |
| 160-191 | 0.5654 | 0.9801 | 0.9998 | 0 | 0 | 19 | 0.675x |
| **192-223** | 0.5319 | 0.9810 | 1.0000 | 0 | 0 | 20 | 0.737x |
| 32-63 | 0.9648 | 0.9864 | 0.9991 | 0 | 0 | 1 | 0.368x |
| 64-95 | 0.7041 | 0.9815 | 0.9990 | 0 | 0 | 5 | 0.437x |
| 96-127 | 0.8268 | 0.9802 | 0.9981 | 0 | 0 | 9 | 0.483x |

### `iter213` · `iter213_combined` (`packages/particle-slider-merging/results/iter213_combined_anima_real.json`, sha256 `7c74fa3cff8f`)

| N=10 Metric | Measured |
| :--- | :---: |
| Base Min -> Repaired Min (all 224) | `0.5319` -> **`0.9801`** |
| Repaired Ensemble Mean / Repaired Branches | `0.9991` / `76` |
| Size vs Summed Singles | `0.539x` |
| Scaled FP8 Min Branch (Δ vs FP32 / Ratio) | **`0.9143`** (`-0.0658` / `0.295x`) |
| Unscaled FP8 Control Min *(KILLED)* | `skipped (--skip-killed-controls; frozen in iter210)` |
| Triple Crossings Min | `0.9629` |
| Incremental Merge-In Min | `0.9427` |
| Unseen Audit Draws Min (Audit + sFP8) | `0.9727` (`0.9131`) |
| Shift/Scale Stress Min | `0.9580` |

| Branch Range | Base Min | Repaired Min | Repaired Mean | `<0.98` | `<0.90` | Repaired Count | Size vs Summed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0-31 | 0.7786 | 0.9832 | 0.9983 | 0 | 0 | 5 | 0.437x |
| 128-159 | 0.7169 | 0.9815 | 0.9994 | 0 | 0 | 17 | 0.636x |
| 160-191 | 0.5654 | 0.9801 | 0.9998 | 0 | 0 | 19 | 0.675x |
| **192-223** | 0.5319 | 0.9810 | 1.0000 | 0 | 0 | 20 | 0.737x |
| 32-63 | 0.9648 | 0.9864 | 0.9991 | 0 | 0 | 1 | 0.368x |
| 64-95 | 0.7041 | 0.9815 | 0.9990 | 0 | 0 | 5 | 0.437x |
| 96-127 | 0.8268 | 0.9802 | 0.9981 | 0 | 0 | 9 | 0.483x |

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
| `iter211` | `iter211_minimax_ridge_cv` | 2 | 0.9788 | 0.9706 | 0.0055 | 0.0023 | 1.44x | — | 0.0404 | — | `3a329466343a` |
| `iter211` | `iter211_minimax_ridge_cv` | 3 | 0.9496 | 0.9262 | 0.0084 | 0.0022 | 1.75x | — | -0.0048 | — | `3a329466343a` |
| `iter211` | `iter211_minimax_ridge_cv` | 4 | 0.9370 | 0.8910 | 0.0091 | 0.0045 | 1.96x | — | 0.0087 | PASS | `3a329466343a` |
| `iter211` | `iter211_minimax_ridge_cv` | 6 | 0.9164 | 0.8240 | 0.0094 | 0.0038 | 3.01x | — | 0.0073 | — | `3a329466343a` |
| `iter211` | `iter211_minimax_ridge_cv` | 8 | 0.9073 | 0.8356 | 0.0102 | 0.0051 | 4.11x | — | 0.0016 | — | `3a329466343a` |
| `iter212` | `iter212_fp8_refit_and_group_scale` | 2 | 0.9784 | 0.9700 | 0.0055 | 0.0024 | 1.44x | — | 0.0404 | — | `f215866c3cc6` |
| `iter212` | `iter212_fp8_refit_and_group_scale` | 3 | 0.9466 | 0.9239 | 0.0088 | 0.0022 | 1.75x | — | -0.0048 | — | `f215866c3cc6` |
| `iter212` | `iter212_fp8_refit_and_group_scale` | 4 | 0.9344 | 0.8866 | 0.0093 | 0.0047 | 1.96x | — | 0.0087 | PASS | `f215866c3cc6` |
| `iter212` | `iter212_fp8_refit_and_group_scale` | 6 | 0.9144 | 0.8213 | 0.0095 | 0.0044 | 3.01x | — | 0.0073 | — | `f215866c3cc6` |
| `iter212` | `iter212_fp8_refit_and_group_scale` | 8 | 0.9041 | 0.8305 | 0.0103 | 0.0055 | 4.11x | — | 0.0016 | — | `f215866c3cc6` |
| `iter214` | `iter214_v43_guarded` | 2 | 0.9788 | 0.9706 | 0.0056 | 0.0024 | 1.44x | — | 0.0404 | — | `b2ce98f5d117` |
| `iter214` | `iter214_v43_guarded` | 3 | 0.9493 | 0.9260 | 0.0084 | 0.0022 | 1.75x | — | -0.0048 | — | `b2ce98f5d117` |
| `iter214` | `iter214_v43_guarded` | 4 | 0.9379 | 0.8930 | 0.0089 | 0.0044 | 1.96x | — | 0.0088 | PASS | `b2ce98f5d117` |
| `iter214` | `iter214_v43_guarded` | 6 | 0.9176 | 0.8259 | 0.0093 | 0.0035 | 3.01x | — | 0.0073 | — | `b2ce98f5d117` |
| `iter214` | `iter214_v43_guarded` | 8 | 0.9080 | 0.8364 | 0.0101 | 0.0050 | 4.11x | — | 0.0015 | — | `b2ce98f5d117` |
| `iter215` | `iter215_v43_champion` | 2 | 0.9788 | 0.9706 | 0.0056 | 0.0024 | 1.44x | — | 0.0404 | — | `efb36278a5f6` |
| `iter215` | `iter215_v43_champion` | 3 | 0.9493 | 0.9260 | 0.0084 | 0.0022 | 1.75x | — | -0.0048 | — | `efb36278a5f6` |
| `iter215` | `iter215_v43_champion` | 4 | 0.9384 | 0.8932 | 0.0088 | 0.0044 | 1.96x | — | 0.0088 | PASS | `efb36278a5f6` |
| `iter215` | `iter215_v43_champion` | 6 | 0.9167 | 0.8230 | 0.0094 | 0.0038 | 3.01x | — | 0.0073 | — | `efb36278a5f6` |
| `iter215` | `iter215_v43_champion` | 8 | 0.9069 | 0.8353 | 0.0102 | 0.0051 | 4.11x | — | 0.0016 | — | `efb36278a5f6` |

### Multi-Seed Replication Summary (`17` Untouched Seed Sets)

| Iter | Candidate | Seed Sets | N=4 Mean / Worst | N=6 Mean / Worst | N=4 Bar | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `iter000` | `cand_merge_iter000` | 17 | 0.9404 / 0.9071 | 0.9239 / 0.8454 | PASS | **BASELINE** |
| `iter211` | `iter211_minimax_ridge_cv` | 17 | 0.9421 / 0.9091 | 0.9254 / 0.8472 | PASS | **KEEP** |
| `iter212` | `iter212_fp8_refit_and_group_scale` | 17 | 0.9404 / 0.9070 | 0.9228 / 0.8440 | PASS | **KEEP** |
| `iter214` | `iter214_v43_guarded` | 17 | 0.9422 / 0.9094 | 0.9252 / 0.8475 | PASS | **KEEP** |
| `iter215` | `iter215_v43_champion` | 17 | 0.9420 / 0.9089 | 0.9253 / 0.8471 | PASS | **KEEP** |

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
| `iter000` | `toy` | `cand_merge_iter000` | iter000 (toy) | N=4 mean=0.9362, worst=0.8911, size=1.96x, naive=0.0088, 17 seed sets (N=4 0.9404/0.9071) | **BASELINE** | `packages/particle-slider-merging/results/iter000_v7_toy.json` | `e9296105d01f` |
| `iter210` | `anima_real` | `v4.2` | Procedure v4.2 (block-union + attention-mass clustering + Taylor hidden pruning + per-source Wd SVD + target-energy-normalized anchored ridge/TSVD + scalar alpha + worst-first repair + scaled FP8) preserves all 224 Anima branches including Dusk canary and N=10 hardest range 192-223. | N=10 min=0.1082->0.9800, rep=129, size=0.61x, sFP8=0.9218, audit=0.9730, N=2 dusk=0.9965 | **BASELINE** | `packages/particle-slider-merging/results/iter210_v42_anima_real.json` | `b5bedebccdad` |
| `iter211` | `anima_real` | `iter211` | 3-fold leak-free ridge CV + 2-pass minimax anchor & cov-weighted up-SVD | N=10 min=0.5319->0.9801, rep=76, size=0.54x, sFP8=0.8802, audit=0.9727, N=2 dusk=0.9966 | **REFINE** | `packages/particle-slider-merging/results/iter211_minimax_cv_anima_real.json` | `d74de7207478` |
| `iter211` | `toy` | `iter211_minimax_ridge_cv` | 2-pass minimax residual-weighted per-slider anchoring + activation-covariance-weighted up-SVD + 3-fold strided leak-free inner-CV ridge selection improves worst-slider retention and prevents unseen-draw overfitting without extra parameters. | N=4 mean=0.9370, worst=0.8910, size=1.96x, naive=0.0087, 17 seed sets (N=4 0.9421/0.9091) | **KEEP** | `packages/particle-slider-merging/results/iter211_v7_toy.json` | `3a329466343a` |
| `iter212` | `anima_real` | `iter212` | group_size=32 scaled FP8 + leak-free post-quant ridge refit + up/reduce equilibration | N=10 min=0.1082->0.9800, rep=129, size=0.61x, sFP8=0.9512, audit=0.9730, N=2 dusk=0.9965 | **REFINE** | `packages/particle-slider-merging/results/iter212_fp8_refit_anima_real.json` | `475a57b4dc54` |
| `iter212` | `toy` | `iter212_fp8_refit_and_group_scale` | Groupwise scaled FP8 (group_size=32 along last dim) + post-quantization anchored ridge refit on quantized front-end features H_j_q + lossless up/reduce diagonal equilibration + 2-stage up compensation closes the scaled-FP8 drop while maintaining ~0.28-0.33x FP32 storage. | N=4 mean=0.9344, worst=0.8866, size=1.96x, naive=0.0087, 17 seed sets (N=4 0.9404/0.9070) | **KEEP** | `packages/particle-slider-merging/results/iter212_v7_toy.json` | `f215866c3cc6` |
| `iter213` | `anima_real` | `iter213_combined` | combined iter211 minimax ridge CV + iter212 post-quant groupwise FP8 refit | N=10 min=0.5319->0.9801, rep=76, size=0.54x, sFP8=0.9143, audit=0.9727, N=2 dusk=0.9966 | **REFINE** | `packages/particle-slider-merging/results/iter213_combined_anima_real.json` | `7c74fa3cff8f` |
| `iter214` | `anima_real` | `iter214` | v4.3-guarded: leak-free 3-way OOF+jitter+trust-region FP8 gate, small-N conservative ridge floor, and FP8-guarded worst-first repair | N=10 min=0.5319->0.9801, rep=76, size=0.54x, sFP8=0.9143, audit=0.9727, N=2 dusk=0.9965 | **REFINE** | `packages/particle-slider-merging/results/iter214_v43_guarded_anima_real.json` | `f2485b142d1a` |
| `iter214` | `toy` | `iter214_v43_guarded` | Guarded v4.3 combines N>=4 minimax ridge-CV + cov-SVD (with small-N v4.2 inner-CV fallback and conservative ridge>=1e-3 preference), a leak-free 3-way x_train FP8 gate (per_row vs group_32 pure vs OOF-gated group_32 refit), and FP8-guarded worst-first repair to dominate v4.2 across both FP32 and scaled FP8 at every N. | N=4 mean=0.9379, worst=0.8930, size=1.96x, naive=0.0088, 17 seed sets (N=4 0.9422/0.9094) | **KEEP** | `packages/particle-slider-merging/results/iter214_v7_toy.json` | `b2ce98f5d117` |
| `iter215` | `anima_real` | `iter215` | v4.3 champion: exact v4.2 + per_row FP8 for N<=3, minimax ridge CV + 3-way leak-free FP8 gate + OOF exact full-space G_U FP8 repair guard for N>=4 | N=10 min=0.5319->0.9801, rep=79, size=0.54x, sFP8=0.9563, audit=0.9727, N=2 dusk=0.9965 | **KEEP** (CHAMPION) | `packages/particle-slider-merging/results/iter215_v43_champion_anima_real.json` | `e1797f3d8b76` |
| `iter215` | `toy` | `iter215_v43_champion` | Procedure v4.3 Champion (iter215) delegates N<=3 strictly to exact v4.2 + per_row scaled FP8 (0.0000 regression on N=2/N=3/rescaling/standalone triples) while applying N>=4 minimax ridge-CV (conservative ridge>=1e-3 tol=1e-3), 3-way leak-free FP8 gate, and exact full-space OOF+jitter FP8-guarded worst-first repair to dominate v4.2 on every frozen FP32, sFP8, audit, and compression gate. | N=4 mean=0.9384, worst=0.8932, size=1.96x, naive=0.0088, 17 seed sets (N=4 0.9420/0.9089) | **KEEP** | `packages/particle-slider-merging/results/iter215_v7_toy.json` | `efb36278a5f6` |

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
- **`iter210`:** N=10 sFP8 outlier Branch 217 (192-223, gentle, worst=vibe12-soft45-bg-ortho): rep=0.9821 -> sFP8=0.9218
- **`iter210`:** N=10 sFP8 outlier Branch 216 (192-223, gentle, worst=vibe12-soft45-bg-ortho): rep=0.9924 -> sFP8=0.9401
- **`iter210`:** Worst non-killed stress delta: n10_scaled_fp8 (min_combined_delta=-0.0582)
- **`iter211`:** Branch 168 (transformer_blocks.21.attn1.to_q, 160-191): base=0.9076 -> repaired=0.9801 (worst_slider=dusk)
- **`iter211`:** Branch 99 (transformer_blocks.12.attn1.to_out.0, 96-127): base=0.9802 -> repaired=0.9802 (worst_slider=bad-intent)
- **`iter211`:** Branch 164 (transformer_blocks.20.attn2.to_q, 160-191): base=0.9059 -> repaired=0.9805 (worst_slider=soft-floor45)
- **`iter211`:** Branch 203 (transformer_blocks.25.attn1.to_out.0, 192-223): base=0.8753 -> repaired=0.9810 (worst_slider=candlelit)
- **`iter211`:** Branch 98 (transformer_blocks.12.attn1.to_v, 96-127): base=0.9813 -> repaired=0.9813 (worst_slider=candlelit)
- **`iter211`:** N=10 sFP8 outlier Branch 123 (96-127, compact, worst=candlelit): rep=0.9865 -> sFP8=0.8802
- **`iter211`:** N=10 sFP8 outlier Branch 112 (96-127, compact, worst=vibe12-soft45-bg-ortho): rep=0.9835 -> sFP8=0.9440
- **`iter211`:** Worst non-killed stress delta: n10_scaled_fp8 (min_combined_delta=-0.0999)
- **`iter211`:** Fresh N=2: iter211 mean=0.9788 (+0.0000 vs v42 0.9788), worst=0.9706 (+0.0000), min_blk=0.9825 (-0.0000)
- **`iter211`:** Fresh N=3: iter211 mean=0.9496 (+0.0002 vs v42 0.9493), worst=0.9262 (+0.0002), min_blk=0.9489 (+0.0004)
- **`iter211`:** Fresh N=4: iter211 mean=0.9370 (+0.0013 vs v42 0.9357), worst=0.8910 (+0.0019), min_blk=0.9382 (+0.0020)
- **`iter211`:** Fresh N=6: iter211 mean=0.9164 (+0.0015 vs v42 0.9149), worst=0.8240 (+0.0014), min_blk=0.9258 (+0.0015)
- **`iter211`:** Fresh N=8: iter211 mean=0.9073 (+0.0012 vs v42 0.9061), worst=0.8356 (+0.0007), min_blk=0.9092 (+0.0013)
- **`iter212`:** Branch 168 (transformer_blocks.21.attn1.to_q, 160-191): base=0.7579 -> repaired=0.9800 (worst_slider=dusk)
- **`iter212`:** Branch 164 (transformer_blocks.20.attn2.to_q, 160-191): base=0.7216 -> repaired=0.9805 (worst_slider=soft-floor45)
- **`iter212`:** Branch 203 (transformer_blocks.25.attn1.to_out.0, 192-223): base=0.8701 -> repaired=0.9806 (worst_slider=candlelit)
- **`iter212`:** Branch 171 (transformer_blocks.21.attn1.to_out.0, 160-191): base=0.8539 -> repaired=0.9809 (worst_slider=soft-floor45)
- **`iter212`:** Branch 76 (transformer_blocks.9.attn2.to_q, 64-95): base=0.3723 -> repaired=0.9812 (worst_slider=candlelit)
- **`iter212`:** N=10 sFP8 outlier Branch 216 (192-223, gentle, worst=vibe12-soft45-bg-ortho): rep=0.9924 -> sFP8=0.9512
- **`iter212`:** N=10 sFP8 outlier Branch 1 (0-31, gentle, worst=vibe12-soft45-bg-ortho): rep=0.9849 -> sFP8=0.9566
- **`iter212`:** Worst non-killed stress delta: n10_scaled_fp8 (min_combined_delta=-0.0288)
- **`iter212`:** Fresh N=2: iter212_sFP8 mean=0.9784 (+0.0020 vs per_row 0.9764, -0.0004 vs FP32), worst=0.9700 (+0.0020 vs per_row), ratio=0.338x
- **`iter212`:** Fresh N=3: iter212_sFP8 mean=0.9466 (+0.0017 vs per_row 0.9449, -0.0028 vs FP32), worst=0.9239 (+0.0028 vs per_row), ratio=0.341x
- **`iter212`:** Fresh N=4: iter212_sFP8 mean=0.9344 (+0.0035 vs per_row 0.9309, -0.0013 vs FP32), worst=0.8866 (+0.0038 vs per_row), ratio=0.349x
- **`iter212`:** Fresh N=6: iter212_sFP8 mean=0.9144 (+0.0052 vs per_row 0.9092, -0.0005 vs FP32), worst=0.8213 (+0.0069 vs per_row), ratio=0.343x
- **`iter212`:** Fresh N=8: iter212_sFP8 mean=0.9041 (+0.0086 vs per_row 0.8955, -0.0019 vs FP32), worst=0.8305 (+0.0167 vs per_row), ratio=0.338x
- **`iter213`:** Branch 168 (transformer_blocks.21.attn1.to_q, 160-191): base=0.9076 -> repaired=0.9801 (worst_slider=dusk)
- **`iter213`:** Branch 99 (transformer_blocks.12.attn1.to_out.0, 96-127): base=0.9802 -> repaired=0.9802 (worst_slider=bad-intent)
- **`iter213`:** Branch 164 (transformer_blocks.20.attn2.to_q, 160-191): base=0.9059 -> repaired=0.9805 (worst_slider=soft-floor45)
- **`iter213`:** Branch 203 (transformer_blocks.25.attn1.to_out.0, 192-223): base=0.8753 -> repaired=0.9810 (worst_slider=candlelit)
- **`iter213`:** Branch 98 (transformer_blocks.12.attn1.to_v, 96-127): base=0.9813 -> repaired=0.9813 (worst_slider=candlelit)
- **`iter213`:** N=10 sFP8 outlier Branch 123 (96-127, compact, worst=candlelit): rep=0.9865 -> sFP8=0.9143
- **`iter213`:** N=10 sFP8 outlier Branch 216 (192-223, gentle, worst=vibe12-soft45-bg-ortho): rep=0.9924 -> sFP8=0.9501
- **`iter213`:** Worst non-killed stress delta: n10_scaled_fp8 (min_combined_delta=-0.0658)
- **`iter214`:** Branch 168 (transformer_blocks.21.attn1.to_q, 160-191): base=0.9068 -> repaired=0.9801 (worst_slider=dusk)
- **`iter214`:** Branch 99 (transformer_blocks.12.attn1.to_out.0, 96-127): base=0.9802 -> repaired=0.9802 (worst_slider=bad-intent)
- **`iter214`:** Branch 164 (transformer_blocks.20.attn2.to_q, 160-191): base=0.9059 -> repaired=0.9805 (worst_slider=soft-floor45)
- **`iter214`:** Branch 203 (transformer_blocks.25.attn1.to_out.0, 192-223): base=0.8753 -> repaired=0.9810 (worst_slider=candlelit)
- **`iter214`:** Branch 98 (transformer_blocks.12.attn1.to_v, 96-127): base=0.9813 -> repaired=0.9813 (worst_slider=candlelit)
- **`iter214`:** N=10 sFP8 outlier Branch 123 (96-127, compact, worst=candlelit): rep=0.9865 -> sFP8=0.9143
- **`iter214`:** N=10 sFP8 outlier Branch 216 (192-223, gentle, worst=vibe12-soft45-bg-ortho): rep=0.9924 -> sFP8=0.9501
- **`iter214`:** Worst non-killed stress delta: n10_scaled_fp8 (min_combined_delta=-0.0658)
- **`iter214`:** Fresh N=2: iter214 FP32=0.9788/0.9706 (+0.0000/+0.0000 vs v42), sFP8=0.9765/0.9683 (+0.0001/+0.0002 vs per_row, ratio=0.334x)
- **`iter214`:** Fresh N=3: iter214 FP32=0.9493/0.9260 (+0.0000/+0.0000 vs v42), sFP8=0.9457/0.9235 (+0.0008/+0.0024 vs per_row, ratio=0.339x)
- **`iter214`:** Fresh N=4: iter214 FP32=0.9379/0.8930 (+0.0013/+0.0017 vs v42), sFP8=0.9330/0.8864 (+0.0013/+0.0009 vs per_row, ratio=0.343x)
- **`iter214`:** Fresh N=6: iter214 FP32=0.9176/0.8259 (+0.0016/+0.0014 vs v42), sFP8=0.9118/0.8177 (+0.0021/+0.0037 vs per_row, ratio=0.338x)
- **`iter214`:** Fresh N=8: iter214 FP32=0.9080/0.8364 (+0.0012/+0.0009 vs v42), sFP8=0.8992/0.8198 (+0.0028/+0.0015 vs per_row, ratio=0.334x)
- **`iter215`:** Branch 168 (transformer_blocks.21.attn1.to_q, 160-191): base=0.9068 -> repaired=0.9801 (worst_slider=dusk)
- **`iter215`:** Branch 99 (transformer_blocks.12.attn1.to_out.0, 96-127): base=0.9802 -> repaired=0.9802 (worst_slider=bad-intent)
- **`iter215`:** Branch 164 (transformer_blocks.20.attn2.to_q, 160-191): base=0.9059 -> repaired=0.9805 (worst_slider=soft-floor45)
- **`iter215`:** Branch 203 (transformer_blocks.25.attn1.to_out.0, 192-223): base=0.8753 -> repaired=0.9810 (worst_slider=candlelit)
- **`iter215`:** Branch 98 (transformer_blocks.12.attn1.to_v, 96-127): base=0.9813 -> repaired=0.9813 (worst_slider=candlelit)
- **`iter215`:** N=10 sFP8 outlier Branch 1 (0-31, gentle, worst=vibe12-soft45-bg-ortho): rep=0.9849 -> sFP8=0.9563
- **`iter215`:** N=10 sFP8 outlier Branch 217 (192-223, gentle, worst=vibe12-soft45-bg-ortho): rep=0.9821 -> sFP8=0.9631
- **`iter215`:** Worst non-killed stress delta: strength_rescaling_n3_0.5_1.5_1.0_audit (min_combined_delta=-0.0250)
- **`iter215`:** Fresh N=2: iter215 FP32=0.9788/0.9706 (+0.0000/+0.0000 vs v42), sFP8=0.9764/0.9681 (+0.0000/+0.0000 vs per_row, ratio=0.333x)
- **`iter215`:** Fresh N=3: iter215 FP32=0.9493/0.9260 (+0.0000/+0.0000 vs v42), sFP8=0.9449/0.9211 (+0.0000/+0.0000 vs per_row, ratio=0.335x)
- **`iter215`:** Fresh N=4: iter215 FP32=0.9384/0.8932 (+0.0012/+0.0015 vs v42), sFP8=0.9343/0.8878 (+0.0023/+0.0045 vs per_row, ratio=0.345x)
- **`iter215`:** Fresh N=6: iter215 FP32=0.9167/0.8230 (+0.0016/+0.0014 vs v42), sFP8=0.9100/0.8087 (-0.0001/-0.0077 vs per_row, ratio=0.338x)
- **`iter215`:** Fresh N=8: iter215 FP32=0.9069/0.8353 (+0.0011/+0.0006 vs v42), sFP8=0.8979/0.8203 (+0.0018/+0.0028 vs per_row, ratio=0.332x)

### Next Climb Hypotheses
- **`iter210`:** Branch 168 (transformer_blocks.21.attn1.to_q, range 160-191) base=0.7579 -> repaired=0.9800 (rung=gentle, worst_slider=dusk)
- **`iter210`:** Range 192-223: base_min=0.1524, repaired_min=0.9806, size_vs_summed=0.737x
- **`iter211`:** Branch 168 (transformer_blocks.21.attn1.to_q, range 160-191) base=0.9076 -> repaired=0.9801 (rung=gentle, worst_slider=dusk)
- **`iter211`:** Range 192-223: base_min=0.5319, repaired_min=0.9810, size_vs_summed=0.737x
- **`iter211`:** Graduate iter211 to real 224-branch Anima N=10 GPU validation via iter210_v42_assembled.py --candidate iter211 to measure base compact floor lift and repair-count reduction.
- **`iter212`:** Branch 168 (transformer_blocks.21.attn1.to_q, range 160-191) base=0.7579 -> repaired=0.9800 (rung=gentle, worst_slider=dusk)
- **`iter212`:** Range 192-223: base_min=0.1524, repaired_min=0.9806, size_vs_summed=0.737x
- **`iter212`:** Graduate iter212 to real 224-branch Anima N=10 GPU validation via iter210_v42_assembled.py --candidate iter212 (and --candidate iter213_combined) targeting the b217 -0.0582 scaled-FP8 drop.
- **`iter213`:** Branch 168 (transformer_blocks.21.attn1.to_q, range 160-191) base=0.9076 -> repaired=0.9801 (rung=gentle, worst_slider=dusk)
- **`iter213`:** Range 192-223: base_min=0.5319, repaired_min=0.9810, size_vs_summed=0.737x
- **`iter214`:** Branch 168 (transformer_blocks.21.attn1.to_q, range 160-191) base=0.9068 -> repaired=0.9801 (rung=gentle, worst_slider=dusk)
- **`iter214`:** Range 192-223: base_min=0.5319, repaired_min=0.9810, size_vs_summed=0.737x
- **`iter214`:** Graduate iter214 to real 224-branch Anima GPU validation via iter210_v42_assembled.py --candidate iter214 with FP8-guarded worst-first repair.
- **`iter215`:** Branch 168 (transformer_blocks.21.attn1.to_q, range 160-191) base=0.9068 -> repaired=0.9801 (rung=gentle, worst_slider=dusk)
- **`iter215`:** Range 192-223: base_min=0.5319, repaired_min=0.9810, size_vs_summed=0.742x
- **`iter215`:** Graduate iter215 to real 224-branch Anima GPU validation via iter210_v42_assembled.py --candidate iter215 to promote Procedure v4.3 as all-gates Champion.
