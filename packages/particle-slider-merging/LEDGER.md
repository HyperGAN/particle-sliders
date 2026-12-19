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
| :--- | :---: | :--- | :--- | :--- | :---: | :--- | :---: |
| `iter000` | `toy` | `cand_merge_iter000` | iter000 (toy) | `packages/particle-slider-merging/results/iter000_v7_toy.json` | `e9296105d01f` | N=4 mean=0.9362, worst=0.8911, size=1.96x, naive=0.0088, 17 seed sets | **BASELINE** |
| `iter210` | `anima_real` | `v4.2` | Procedure v4.2 (block-union + attention-mass clustering + Taylor hidden pruning + per-source Wd SVD + target-energy-normalized anchored ridge/TSVD + scalar alpha + worst-first repair + scaled FP8) preserves all 224 Anima branches including Dusk canary and N=10 hardest range 192-223. | `packages/particle-slider-merging/results/iter210_v42_anima_real.json` | `b5bedebccdad` | N=2 ens=0.9974 dusk=0.9965, N=3 ens=0.9980 min=0.9802, N=10 min=0.9800, sFP8 min=0.9218 | **BASELINE** |
<!-- LEDGER_ENTRIES_END -->

---

## Discovered Failure Cases & Next Climb Hypotheses

<!-- FAILURE_CASES_START -->
### Discovered Failure Cases
- **`iter210`:** Branch 168 (transformer_blocks.21.attn1.to_q, 160-191): base=0.7579 -> repaired=0.9800 (worst_slider=dusk)
- **`iter210`:** Branch 164 (transformer_blocks.20.attn2.to_q, 160-191): base=0.7216 -> repaired=0.9805 (worst_slider=soft-floor45)
- **`iter210`:** Branch 203 (transformer_blocks.25.attn1.to_out.0, 192-223): base=0.8701 -> repaired=0.9806 (worst_slider=candlelit)
- **`iter210`:** Branch 171 (transformer_blocks.21.attn1.to_out.0, 160-191): base=0.8539 -> repaired=0.9809 (worst_slider=soft-floor45)
- **`iter210`:** Branch 76 (transformer_blocks.9.attn2.to_q, 64-95): base=0.3723 -> repaired=0.9812 (worst_slider=candlelit)

### Next Hypotheses
- **`iter210`:** Branch 168 (transformer_blocks.21.attn1.to_q, range 160-191) base=0.7579 -> repaired=0.9800 (rung=gentle, worst_slider=dusk)
- **`iter210`:** Range 192-223: base_min=0.1524, repaired_min=0.9806, size_vs_summed=0.737x
<!-- FAILURE_CASES_END -->
