# Particle Slider Merging — Research Ledger

**Lane:** Sliders Merge Leaderboard (`slider_seat` / `merge`)
**Champion Procedure:** [PROCEDURE.md](PROCEDURE.md) (Procedure v4.2)
**Evidence Policy:** Every row in this ledger MUST cite a real, finite JSON file under `packages/particle-slider-merging/results/iter*.json` with its exact SHA-256 digest. Claims without an on-disk result file do not exist.

---

## Frozen Metrics & Success Bar

- **Toy Frozen Metrics (`merging/v7.py`):** `per_slider_retention_mean`, `per_slider_retention_worst`, `cross_interference`, `unrelated_drift`, `merged_size_vs_single`, `oracle_gap` (dev seeds for tuning; untouched fresh seeds + 17-seed-set replication for confirmation).
- **Toy Success Bar ($N=4$, untouched fresh seeds):** `mean >= 0.90`, `worst >= 0.80`, `size <= 2.0x single`, beats killed naive weight averaging by `>= +0.20`, validated on real 224-branch Anima weights.
- **Real Anima 224-Branch Frozen Metrics (`merging/c15.py` + `merging/iter210_v42_assembled.py`):** `ensemble_retention` (mean / min / p05 across all 224 branches & hardest range `192–223`), per-slider `block_contribution_retention` (**Dusk** canary!), `size_vs_summed_singles`, strength rescaling (`x0.5 / x1.5`), and $N=10$ battery (worst-first repair, scaled FP8, triple crossings, incremental merge-in, unseen audit draws, repair-cap sweep, shift/scale stress).

---

## Killed Families (Permanently Closed — Never Re-Enter)

| Killed Family | Guardrail Key | Failure Mode |
| :--- | :--- | :--- |
| Weight averaging (naive, perm, TIES, DARE, Fisher, RegMean) | `weight_averaging` | Collapses routed particle adapters with $N$ (`0.354 → 0.043` toy; destroys Dusk canary on real Anima). |
| Global ensemble-only refit ("mirage merge") | `global_only_mirage_refit` | High sum retention masks severe per-slider and rescaling collapse. |
| Shared $W_d$ basis | `shared_wd_basis` | Couples independent slider down-projections; per-source $W_d$ SVD is mandatory. |
| Weighted refit | `weighted_refit` | Underperforms target-energy-normalized per-branch anchored ridge refit. |
| Extended affine refit | `extended_affine_refit` | Overfits calibration probes and degrades held-out / rescaled retention. |
| Plain unconditioned LS / `pinv` refit | `plain_ls_refit` | Explodes under collinear activation probes (down to `-28.6`). |
| Vector alpha | `vector_alpha` | Breaks scalar strength monotonicity and overfits calibration probes. |
| Unscaled FP8 storage | `unscaled_fp8` | Destroys weight dynamic range; scaled FP8 (`float8_e4m3fn` + FP32 scales) is mandatory. |

---

## Iteration Ledger

<!-- LEDGER_ENTRIES_START -->
| Iter | Suite | Candidate | Hypothesis | Result File | SHA-256 | Frozen Metrics Summary | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| _pending_ | _none_ | _none_ | _No `results/iter*.json` artifacts exported yet._ | _—_ | _—_ | _Run `merging/v7.py` / `merging/iter210_v42_assembled.py`, then `merging/export_leaderboard.py`._ | `PENDING` |
<!-- LEDGER_ENTRIES_END -->

---

## Discovered Failure Cases & Next Climb Hypotheses

<!-- FAILURE_CASES_START -->
_Pending initial v4.2 CPU toy and real 224-branch Anima N=10 diagnostic runs._
<!-- FAILURE_CASES_END -->
