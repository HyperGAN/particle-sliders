# Particle Slider Merging — Research Ledger

**Lane:** Sliders Merge Leaderboard (`slider_seat` / `merge`)
**Champion Procedure:** [PROCEDURE.md](PROCEDURE.md) (Procedure v4.3)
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
| `iter000` | `toy` | `cand_merge_iter000` | iter000 (toy) | `packages/particle-slider-merging/results/iter000_v7_toy.json` | `e9296105d01f` | N=4 mean=0.9362, worst=0.8911, size=1.96x, naive=0.0088, 17 seed sets (N=4 0.9404/0.9071) | **BASELINE** |
| `iter210` | `anima_real` | `v4.2` | Procedure v4.2 (block-union + attention-mass clustering + Taylor hidden pruning + per-source Wd SVD + target-energy-normalized anchored ridge/TSVD + scalar alpha + worst-first repair + scaled FP8) preserves all 224 Anima branches including Dusk canary and N=10 hardest range 192-223. | `packages/particle-slider-merging/results/iter210_v42_anima_real.json` | `b5bedebccdad` | N=10 min=0.1082->0.9800, rep=129, size=0.61x, sFP8=0.9218, audit=0.9730, N=2 dusk=0.9965 | **BASELINE** |
| `iter211` | `anima_real` | `iter211` | 3-fold leak-free ridge CV + 2-pass minimax anchor & cov-weighted up-SVD | `packages/particle-slider-merging/results/iter211_minimax_cv_anima_real.json` | `d74de7207478` | N=10 min=0.5319->0.9801, rep=76, size=0.54x, sFP8=0.8802, audit=0.9727, N=2 dusk=0.9966 | **REFINE** |
| `iter211` | `toy` | `iter211_minimax_ridge_cv` | 2-pass minimax residual-weighted per-slider anchoring + activation-covariance-weighted up-SVD + 3-fold strided leak-free inner-CV ridge selection improves worst-slider retention and prevents unseen-draw overfitting without extra parameters. | `packages/particle-slider-merging/results/iter211_v7_toy.json` | `3a329466343a` | N=4 mean=0.9370, worst=0.8910, size=1.96x, naive=0.0087, 17 seed sets (N=4 0.9421/0.9091) | **KEEP** |
| `iter212` | `anima_real` | `iter212` | group_size=32 scaled FP8 + leak-free post-quant ridge refit + up/reduce equilibration | `packages/particle-slider-merging/results/iter212_fp8_refit_anima_real.json` | `475a57b4dc54` | N=10 min=0.1082->0.9800, rep=129, size=0.61x, sFP8=0.9512, audit=0.9730, N=2 dusk=0.9965 | **REFINE** |
| `iter212` | `toy` | `iter212_fp8_refit_and_group_scale` | Groupwise scaled FP8 (group_size=32 along last dim) + post-quantization anchored ridge refit on quantized front-end features H_j_q + lossless up/reduce diagonal equilibration + 2-stage up compensation closes the scaled-FP8 drop while maintaining ~0.28-0.33x FP32 storage. | `packages/particle-slider-merging/results/iter212_v7_toy.json` | `f215866c3cc6` | N=4 mean=0.9344, worst=0.8866, size=1.96x, naive=0.0087, 17 seed sets (N=4 0.9404/0.9070) | **KEEP** |
| `iter213` | `anima_real` | `iter213_combined` | combined iter211 minimax ridge CV + iter212 post-quant groupwise FP8 refit | `packages/particle-slider-merging/results/iter213_combined_anima_real.json` | `7c74fa3cff8f` | N=10 min=0.5319->0.9801, rep=76, size=0.54x, sFP8=0.9143, audit=0.9727, N=2 dusk=0.9966 | **REFINE** |
| `iter214` | `anima_real` | `iter214` | v4.3-guarded: leak-free 3-way OOF+jitter+trust-region FP8 gate, small-N conservative ridge floor, and FP8-guarded worst-first repair | `packages/particle-slider-merging/results/iter214_v43_guarded_anima_real.json` | `f2485b142d1a` | N=10 min=0.5319->0.9801, rep=76, size=0.54x, sFP8=0.9143, audit=0.9727, N=2 dusk=0.9965 | **REFINE** |
| `iter214` | `toy` | `iter214_v43_guarded` | Guarded v4.3 combines N>=4 minimax ridge-CV + cov-SVD (with small-N v4.2 inner-CV fallback and conservative ridge>=1e-3 preference), a leak-free 3-way x_train FP8 gate (per_row vs group_32 pure vs OOF-gated group_32 refit), and FP8-guarded worst-first repair to dominate v4.2 across both FP32 and scaled FP8 at every N. | `packages/particle-slider-merging/results/iter214_v7_toy.json` | `b2ce98f5d117` | N=4 mean=0.9379, worst=0.8930, size=1.96x, naive=0.0088, 17 seed sets (N=4 0.9422/0.9094) | **KEEP** |
| `iter215` | `anima_real` | `iter215` | v4.3 champion: exact v4.2 + per_row FP8 for N<=3, minimax ridge CV + 3-way leak-free FP8 gate + OOF exact full-space G_U FP8 repair guard for N>=4 | `packages/particle-slider-merging/results/iter215_v43_champion_anima_real.json` | `e1797f3d8b76` | N=10 min=0.5319->0.9801, rep=79, size=0.54x, sFP8=0.9563, audit=0.9727, N=2 dusk=0.9965 | **KEEP** (CHAMPION) |
| `iter215` | `toy` | `iter215_v43_champion` | Procedure v4.3 Champion (iter215) delegates N<=3 strictly to exact v4.2 + per_row scaled FP8 (0.0000 regression on N=2/N=3/rescaling/standalone triples) while applying N>=4 minimax ridge-CV (conservative ridge>=1e-3 tol=1e-3), 3-way leak-free FP8 gate, and exact full-space OOF+jitter FP8-guarded worst-first repair to dominate v4.2 on every frozen FP32, sFP8, audit, and compression gate. | `packages/particle-slider-merging/results/iter215_v7_toy.json` | `efb36278a5f6` | N=4 mean=0.9384, worst=0.8932, size=1.96x, naive=0.0088, 17 seed sets (N=4 0.9420/0.9089) | **KEEP** |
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

### Next Hypotheses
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
<!-- FAILURE_CASES_END -->
