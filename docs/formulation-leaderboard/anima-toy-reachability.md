# Effect reachability on the three-effect Anima toy

The learning target is the slider transition on previously unseen scenes at half and full dose. The paired cycle28 generator and width-128 spectrally normalized critic are the reference. An untouched teacher scores 100 and a slider with zero effect scores 0. The working solution criterion is a mean of 95 on five fresh seeds with the same primary score and an adversarially trained adapter.

## Budget and position experiment

Each development seed uses the same frozen model, training rows, 64 calibration scenes and 128 held-out scenes for each contender. The experiment equally weights the constant, context-dependent and quadrant-localized effects. Its adversarial arms are the 448-update paired reference, that reference at 2,048 updates, and a 448-update router with the local token, sequence mean and four position features. Each arm selects its strength using the same calibration grid extending to 10. The fourth arm fits the same initialized generator against training velocity fields using AdamW for 2,048 updates. Its supervised score is diagnostic and cannot earn a leaderboard promotion.

An adversarial challenger advances if it gains at least four points on average, improves on both screening seeds and loses at most one point on each effect. The five-seed confirmation requires at least a 2.5-point average gain, at least four seed wins and at most a one-point loss on any effect. [Pinned implementation and selection rule](https://github.com/HyperGAN/anima-particle-sliders/blob/b71705a/research/paired-transfer/reachability_screen.py)

## First localization measurements

These measurements come from the supervised diagnostic at its calibration-selected strength. The percentages are the fraction of the full-dose change's squared energy inside the intended quadrant of each held-out scene, averaged across scenes. The quadrant occupies 25% of the image area.

| Seed | Held-out effect score | Teacher energy inside quadrant | Output energy inside quadrant |
|---:|---:|---:|---:|
| 9103 | 46.48 | 99.1% | 25.6% |
| 9209 | 39.89 | 99.2% | 26.7% |

The learned edit spread across the image on both seeds. These two fits establish what this optimization run achieved. The three-effect adversarial comparison is in progress.

## Caption-order counterfactual

Swapping two caption tokens while keeping the latent fixed moved the teacher's selected quadrant in most scenes. The original spatial-caption adapter attends over the token contents without a representation of their order. A new candidate supplies generic relative token positions and multiplies the attended content by a learned spatial gate. The null supplies the same position feature to every token. Every variant was tested with nonzero randomized weights. Its sensitivity below is the RMS change in its edit after the swap, divided by the corresponding RMS change in the teacher edit.

| Frozen-model seed | Scenes switching quadrant | Original spatial adapter | Token-order candidate | Same-parameter null |
|---:|---:|---:|---:|---:|
| 10331 | 101/128 | 0.00019% | 8.91% | 0.00018% |
| 10457 | 105/128 | 0.00030% | 17.60% | 0.00029% |

This test establishes access to token order before training. The permutation is counterfactual and can change the distribution of token correlations. The learning comparison uses the original three effects and unchanged held-out score on new seeds. [Probe and generator implementation](https://github.com/HyperGAN/anima-particle-sliders/pull/76)

## Matched toy screens

These historical version 1 screens use the mean held-out half/full effect score weighted equally across the three effects. The current solution requires the spatially sensitive version 2 score. All development rows use two matched seeds. The supervised rows are finite-budget diagnostics.

| Cycle | Arm | Training | Updates | Effect score | Paired difference |
|---|---|---|---:|---:|---:|
| Budget and routing | baseline-448 | stock-unified_v17 | 448 | 71.88 | +0.00 |
| Budget and routing | pos-seq-448 | stock-unified_v17 | 448 | 71.80 | -0.08 |
| Budget and routing | baseline-2048 | stock-unified_v17 | 2048 | 70.50 | -1.38 |
| Budget and routing | oracle-l2 | supervised-diagnostic | 2048 | 57.15 | -14.74 |
| Spatial caption conditioning | baseline-448 | stock-unified_v17 | 448 | 69.87 | +0.00 |
| Spatial caption conditioning | pos-txt-attn | stock-unified_v17 | 448 | 66.43 | -3.44 |
| Spatial caption conditioning | pos-txt-shuf | stock-unified_v17 | 448 | 66.86 | -3.01 |
| Spatial caption conditioning | pos-txt-oracle | supervised-diagnostic | 2048 | 50.11 | -19.76 |
| Caption order and spatial gating | baseline-448 | stock-unified_v17 | 448 | 69.45 | +0.00 |
| Caption order and spatial gating | pos-tok-mod | stock-unified_v17 | 448 | 69.03 | -0.42 |
| Caption order and spatial gating | pos-tok-null | stock-unified_v17 | 448 | 68.90 | -0.55 |
| Caption order and spatial gating | pos-tok-oracle | supervised-diagnostic | 2048 | 58.17 | -11.29 |

Budget and routing. The screen and any required confirmation yielded no promoted candidate.

Spatial caption conditioning. The screen and any required confirmation yielded no promoted candidate.

Caption order and spatial gating. The screen and any required confirmation yielded no promoted candidate.

[All measured seeds, source hashes, decision rules and confirmed Neon receipts](anima-toy-reachability.json)
