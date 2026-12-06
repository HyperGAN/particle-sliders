# Paired response leaderboard

Does a frozen network plus a shared adapter reproduce each held-out input’s own target? Paired MSE measures response error. Pair ID is the fraction of positions whose output is closer to its own target than to any of seven rivals chosen by neutral-state distance. Each seed trains on 256 sequences and evaluates 128 held-out sequences of 12 positions each.

## Matched seeds

| Generator and critic | Seeds | Paired MSE ↓ | Pair ID ↑ |
|---|---:|---:|---:|
| Cycle28 with per-position gmix | 9 | 0.1131 ± 0.0049 | 0.9077 |
| Cycle28 with paired MLP and spectral normalization | 9 | 0.1160 ± 0.0066 | 0.9343 |
| Cycle28 with paired MLP and spectral normalization | 3 | 0.1117 ± 0.0071 | 0.9360 |
| Cycle28 with per-position gmix | 3 | 0.1121 ± 0.0054 | 0.9069 |
| Cycle28 with paired MLP, ordinary matrices initialized from raw weights | 3 | 0.3670 ± 0.0516 | 0.6204 |
| Cycle28 with paired MLP, ordinary matrices initialized from first effective spectral weights | 3 | 0.3428 ± 0.0226 | 0.6228 |

MSE is the mean ± sample standard deviation across seeds. Each row in the three-seed block uses the same data seeds, 20261204 through 20261206. The nine-seed block extends it through 20261212. At nine seeds, the pointwise critic has the lower mean error and the paired critic has the higher mean pair ID. The normalized replay of the first seed is excluded from both means. [Per-seed measurements and run hashes](formulation-leaderboard/paired-form-results.json)

## What was trained

Both cycle28 variants use rank 16, a shared 256 × 4 particle bank, branch width 96 and alpha 8. The paired critic uses one shared per-position MLP with two width-128 GELU hidden layers. It averages the learned scores for the candidate paired with the neutral and subtracts the mean score for the target paired with the same neutral. The stock engine supplies the same noise to both branches, with sigma 0.15 and response scale 1. Each run used 3,000 updates, batch 32 and the unified_v17 recipe in ParticleGAN 0.16.2. [Anima implementation](https://github.com/HyperGAN/anima-particle-sliders/blob/b567df096957076c79369fec1547f2ed2f1902c0/lumen_studio/comparison.py)

The original normalization check matched the toy, seeds, raw pre-normalization weights and RNG state. Disabling spectral normalization on all three linear layers increased paired MSE and reduced pair ID on each of the three matched seeds.

A separate 24-fit test measured held-out half- and full-strength **local effect transitions** on two small native image backbones. With ordinary critic matrices initialized to the normalized critic’s first effective weights, the unnormalized arm met the preregistered one-point margin in every matched pair. Mean nominal scores for both arms ranged from 1.17 to 4.93 out of 100 across cells. One three-model interval crossed the margin. On six fresh Cosmos magnitude models, the unnormalized arm scored 2.319 versus 1.662 with normalization (paired difference +0.657, two-sided 95% interval [+0.110, +1.204]). All six paired differences met the one-point margin. The production default retains spectral normalization. [Local transition results and per-seed differences](formulation-leaderboard/anima-toy-located-score.md#does-the-cycle28-paired-critic-still-need-spectral-normalization-for-local-edits) · [Independent confirmation and RAW hashes](formulation-leaderboard/anima-cycle28-cosmos-magnitude-confirmation.json)

The toy also has a direct comparison with the Studio control architecture on seed 20261204. The rank-8 pooled gmix control scored 0.2459 paired MSE and 0.7005 pair ID. The paired cycle28 combination scored 0.1036 and 0.9486 on the same held-out data. This is a single-seed comparison.

### Can first-effective initialization recover paired response fidelity?

Six 3,000-update runs repeated the exact original benchmark on its published three seeds. Each ordinary critic began with the same effective matrices as the normalized critic’s first encoder pass. The initial outputs and RNG states matched bit for bit on all three seeds. All other training inputs remained fixed.

| Model seed | SN MSE ↓ | Ordinary MSE ↓ | MSE change | SN pair ID ↑ | Ordinary pair ID ↑ |
|---:|---:|---:|---:|---:|---:|
| 20261204 | 0.1036 | 0.3549 | +0.2513 | 0.9486 | 0.5970 |
| 20261205 | 0.1166 | 0.3166 | +0.2000 | 0.9414 | 0.6471 |
| 20261206 | 0.1150 | 0.3567 | +0.2417 | 0.9180 | 0.6243 |

The ordinary critic exceeded the registered MSE-loss threshold. Mean MSE changed by **+0.2310** (paired two-sided 95% interval [+0.1632, +0.2988]). Pair ID changed by **-0.3132** ([-0.3958, -0.2305]). The lower one-sided MSE bound was +0.1850 against the +0.020 material-loss threshold. The normalized controls reproduced all six archived final metric values exactly.

The separate local-edit toy measures an image trajectory at half and full strength and previously found ordinary matrices adequate within a one-point margin. These benchmarks measure different properties and reach different conclusions about the same critic initialization.

[Full-precision paired data, parameter digests and training traces](formulation-leaderboard/paired-form-first-effective-spectral.json) · [Preregistered criteria and exact original harness](https://github.com/HyperGAN/anima-particle-sliders/blob/51e10b0/research/paired-transfer/ORIGINAL_SPECTRAL_INIT.md) · [Independent local-effect confirmation](formulation-leaderboard/anima-toy-located-score.md#independent-confirmation-on-cosmos-magnitude-transitions)

## Matched Studio text refits

Qwen4 and Inkling compare a new paired-form slider with the published RAW from the same model and frozen teaching rows. Each arm uses 16 teacher pairs, 48 rows and 448 updates. The Qwen4 incumbent uses Unified v17 on ParticleGAN 0.16.0. The Inkling incumbent uses EMPF on 0.12.0. The challengers use Unified v17 on 0.16.2. Each comparison measures the combined training-method change.

The independent panel uses eight new prompts per model and a shared OFF reply per prompt. The primary outcome is the within-prompt difference in effect gain at strength 1 among replies intact in both arms. The records report broken, missing and matched counts, as well as every terminal attempt. An empty attempt list means no terminal result has been published. [Qwen4 Kvothe registration and results](formulation-leaderboard/studio-qwen4-kvothe-paired-refit.json) · [Inkling benevolent voice registration and results](formulation-leaderboard/studio-inkling-paired-refit.json)

## Bad Intent on Anima Turbo v1.1

The Studio comparison uses the same selected teachers, held-out scenes, batch size, seed, update budget and learning-rate screen in both arms. GPU 0 uses the pooled rank-8 gmix baseline. GPU 1 uses the paired rank-16 combination with spectral normalization. The transfer test uses Studio’s finished-image evaluation. [Studio experiment profile](https://github.com/255BITS/sliders.ntcai.xyz/blob/e662ecc4c1a6f3df7da08223b27574ee04119270/README.md#compare-the-paired-cycle28-generator-with-the-gmix-baseline)

Both Studio jobs completed 448 updates using the same 16 admitted teachers. The saved update receipts show identical teacher row indices for every generator and critic batch. All 448 generator losses, critic losses and critic penalties were finite in both arms. Studio selected a strength for each RAW adapter on three search scenes and then scored two disjoint three-scene panels. Higher scores indicate better finished-image performance.

| Studio arm | Selected strength | Held-out ranking ↑ | Confirmation ↑ | Confirmation cases passing | Fit wall time |
|---|---:|---:|---:|---:|---:|
| Pooled gmix control | 1.5938 | 0.4835 | 0.2821 | 0/3 | 57.3 min |
| Cycle28 with normalized paired critic | 2.3721 | 0.5262 | 0.2133 | 0/3 | 54.5 min |

The combination gained **0.0428** on the reserved ranking panel and scored higher on 2 of its three scenes. Both arms met Studio’s working-slider criterion on two ranking scenes. The control scored higher on the separate confirmation panel. Studio requires two passing confirmation scenes and each arm had zero. The toy ranking therefore transferred on the designated ranking panel for this slider and seed. Both sliders failed product qualification. [Per-scene scores, RAW hashes and timings](formulation-leaderboard/anima-bad-intent-results.json)

### Effect at the selected strength

Each image has an independent rating of the requested effect with the slider OFF and ON. Their difference measures the change in Bad Intent. The following means give each held-out scene equal weight.

| Arm | Ranking gain, points | Confirmation gain, points | All six scenes, points |
|---|---:|---:|---:|
| Pooled gmix | 59.0 | 67.7 | 63.3 |
| Paired cycle28 | 68.0 | 72.3 | 70.2 |

Paired cycle28 increased the requested effect more on all six held-out scenes at its tuned strength. On the three calibration scenes, gmix gave a larger mean effect increase at all eleven strengths both arms tried. At strength 1.0, the gains were 34 and 25 points for gmix and paired respectively. The held-out panels only cover each arm’s selected strength. [Per-scene OFF and ON ratings and matched-strength calibration](formulation-leaderboard/anima-bad-intent-results.json)

## Effect-transition transfer toy

The baseline is paired cycle28. Each run trains for 448 adversarial updates on a reduced frozen Anima-compatible backbone. The score measures agreement with the intended change at half and full strength, weighted 1 to 2. Orthogonal scene drift discounts each dose by at most 10%. Calibration selects strength on 64 separate scenes before evaluation on 128 held-out scenes. The four scene families have equal representation. [Toy protocol](https://github.com/HyperGAN/anima-particle-sliders/blob/0635e244297b67957f54ffc680c05ae8c078a4af/research/paired-transfer/README.md)

Two development rounds compared 12 recipes on three matched seeds. The highest-scoring distinct challenger was width 512, sigma 0.15, absolute coordinates. Five fresh matched seeds tested that choice.

| Recipe | Development mean ↑ | Fresh-seed mean ↑ | Fresh seeds beating baseline |
|---|---:|---:|---:|
| width 128, sigma 0.15, absolute coordinates | 75.756 | 71.753 | — |
| width 512, sigma 0.15, absolute coordinates | 76.495 | 71.696 | 3/5 |

The challenger missed the declared confirmation rule of positive mean gain and gains on at least four fresh seeds. Its mean paired change was -0.057 points. [All 46 runs](formulation-leaderboard/paired-effect-toy-results.json) · [Exact selection receipt](formulation-leaderboard/paired-effect-toy-decision.json)

## Three-effect transfer screen

Each row trains separate constant, context-gated and quadrant-edit sliders on two matched seeds. The primary score weights all three effects equally at their calibrated strengths. The unit-dial column applies the same numeric setting to every slider. The baseline is cycle28 with the width-128 spectrally normalized paired critic. [Protocol and confirmation rules](https://github.com/HyperGAN/anima-particle-sliders/blob/7a8b553/research/paired-transfer/NEON.md)

| Recipe | Constant ↑ | Context-gated ↑ | Quadrant ↑ | Mean primary ↑ | Mean at unit dial ↑ |
|---|---:|---:|---:|---:|---:|
| Paired baseline | 76.06 | 68.22 | 50.90 | 65.06 | 40.48 |
| Spatial critic | 76.62 | 68.57 | 49.63 | 64.94 | 40.38 |
| Normalized router and alpha 16 | 75.61 | 67.83 | 67.14 | 70.20 | 48.40 |
| Shuffled-neutral control | 76.46 | 68.26 | 50.09 | 64.94 | 39.96 |

Neither architecture cleared the predeclared screen. Paired cycle28 remains the incumbent. The shuffled-neutral control changes only which neutral field the critic sees. The engine still pairs every generated response with its own teacher. [Per-run scores, settings, controls and decision](formulation-leaderboard/neon-three-effect-screen.json)

## Quadrant effect and knob range

Each experiment used two matched fresh screening seeds, 448 updates and the same calibration grid from 0.25 through 10. The primary score measures half and full dose on held-out scenes.

| Screen | Arm | Selected-strength score ↑ | Unit-dial score ↑ | Selected gains |
|---|---|---:|---:|---|
| Gain ablation | baseline | 68.95 | 16.97 | 7, 6 |
| Gain ablation | scale | 68.96 | 17.64 | 7, 5 |
| Gain ablation | router | 68.82 | 16.79 | 7, 6 |
| Gain ablation | edit | 69.45 | 15.93 | 7, 7 |
| Time and routing | baseline | 67.62 | 17.88 | 5, 7 |
| Time and routing | time | 67.61 | 17.03 | 6, 7 |
| Time and routing | sequence | 67.12 | 17.84 | 6, 7 |
| Time and routing | time-shuffle | 67.67 | 17.20 | 6, 7 |

On the original two quadrant seeds, the combined normalized-router and alpha-16 generator’s mean advantage moved from +16.24 points at a maximum gain of 5 to -0.33 at a maximum of 10. The calibration scores at the original dial settings reproduced within 0.0000 points. Across five seeds the expanded-grid paired difference averaged +0.13.

The final screen promoted no architecture. The separate four-seed neutral-shuffle repetitions changed the context-gated score by -0.10 points on average and the quadrant score by +0.16. [Per-seed results, controls and both decisions](formulation-leaderboard/anima-effect-ablation-results.json)

A separate replication of eight recipes on eight fresh seeds of the original constant-shift toy gave width 128 a mean of 74.86 and width 512 a mean of 74.39. Width 512 won 3 of eight matched seeds. The result archive includes all 64 fits.

The real Studio follow-up compares the paired reference, pooled gmix and width-512 paired critic on stained-glass sunlight, gravity reversal and Bad Intent. [Held-out dial settings and transfer protocol](formulation-leaderboard/anima-studio-dose-study.md)

[Continued three-effect toy search, protocol and measured localization](formulation-leaderboard/anima-toy-reachability.md)

[Localized effect score v2, sham audit and continuing paired-cycle28 search](formulation-leaderboard/anima-toy-located-score.md)

A capacity-matched even feature in the generator improved the unsigned-magnitude transition on both model families across three fresh seeds. Its mean advantage over the odd control was +22.30 points on Cosmos and +5.54 on U-Net. The held-out cross-channel product missed the registered improvement threshold on U-Net. [All 54 matched toy fits and effect versus scene-integrity scores](formulation-leaderboard/anima-toy-located-score.md#does-an-even-generator-feature-recover-magnitude-only-edits)

The independent fit seed met the threshold on both backbones. The paired held-out gains over the same-size odd feature were Cosmos +21.96, U-Net +5.57. [Second optimizer seed, effect transition and scene integrity](formulation-leaderboard/anima-toy-located-score.md#does-the-unsigned-generator-feature-replicate-with-another-fit-seed)

With the released cycle28 projections and normalized paired critic, the smooth-even readout changed mean nominal magnitude transition relative to the same-size odd head by Cosmos +2.97, U-Net +0.36. The readout missed the complete registered two-backbone test. [All 36 matched fits, release controls and cross-channel integrity](formulation-leaderboard/anima-toy-located-score.md#do-even-native-velocity-features-transfer-to-the-paired-cycle28-generator)
