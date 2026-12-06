# Localized effect transition on the Anima-compatible toy

The previous score gave **96.26/100** to a control that knew the teacher edit and applied it everywhere. On its two held-out seeds, just 23.4% and 26.1% of its edit energy landed in the requested quadrant. A score of 95 on version 1 therefore cannot establish that the toy is solved.

Version 2 measures the dose error along the requested effect at each spatial site. It also measures how much of that same effect appears outside the requested region beyond the teacher’s own propagation. Errors at different sites contribute energy individually. Unrelated scene movement can reduce the score by at most ten points. The three training tasks, neutral inputs and adversarial trainer are unchanged. Calibration selects one dial per fit on 64 scenes, then evaluates its half and full dose on 128 separate scenes. The three effects have equal weight.

| Evaluation-only control | Mean score across the three effects |
|---|---:|
| Exact teacher at both doses | 100.00 |
| Exact effect plus a large channel-orthogonal scene change | 91.00 |
| Correct teacher edit everywhere, dial selected on calibration | 74.51 |
| Correct teacher edit in the wrong quadrant, dial selected on calibration | 66.91 |
| Full dose correct, half dose missing | 66.67 |
| Slider off | 0.00 |
| Twice the requested change at both doses | 0.00 |

The audit used three frozen-model seeds (17027, 17137 and 17257) before ranking learned candidates. Opposed dose errors at neighboring sites also scored zero on the affected quadrant test. Historical version 1 rows retain their original score.

The new candidate is a learned neutral-caption residual before frozen attention. Its direct control has the same position-aware generator branches. A third arm is the existing W128 paired-cycle28 baseline. Every arm receives 448 stock adversarial updates. The predeclared toy solution requires a confirmed mean of at least 95 on five additional seeds. Model weights and both sets of dial readings are saved for each fit. No trained model has cleared this benchmark.

[Audit measurements by seed and effect](anima-toy-located-score.json) · [Training and evaluation implementation](https://github.com/HyperGAN/anima-particle-sliders/pull/77)


## Where the first dual-field fit lost effect strength

This diagnostic trained a caption editor and a spatial mask on paired training fields for 512 supervised updates. It used one development seed. The evaluator then substituted the exact teacher edit, the exact mask, or both. Each combination chose its own dial on calibration scenes. The intact model scored 28.46 on GPU and 28.43 when replayed on CPU.

| Caption edit | Where it was applied | Training scenes | Held-out scenes |
|---|---|---:|---:|
| Learned | Learned mask | 51.84 | 28.43 |
| Exact teacher | Learned mask | 58.59 | 30.24 |
| Learned | Exact mask | 57.69 | 67.47 |
| Exact teacher | Exact mask | 100.00 | 100.00 |

On this seed, supplying the correct location recovered 39 points on unseen scenes. Even with that location supplied, the learned caption edit had room to improve. The full solution criterion requires adversarial training and five independent seeds.

The 448-update **stock adversarial** fit of the same dual-field architecture scored **15.84** on the held-out quadrant task on this seed. Its matched global control scored **15.61**. Both put **24.6%** of their edit energy in the requested region, which covers 25% of the field. Replaying its RAW on CPU scored 15.56. Substituting the teacher edit alone gave 22.38, the teacher mask alone gave 36.00, and both gave 100. The location caused the larger loss in both training methods. The adversarial fit also learned a weaker caption edit. This is one effect on one seed. [Architecture and matched controls](https://github.com/HyperGAN/anima-particle-sliders/pull/78)

The baseline paired critic also showed a structural limitation. Holding the generated field, neutral and noise fixed while shifting the desired edit by two columns gave the same score-gradient direction on two seeds (cosine 1.0000). The full generator loss can still reweight examples, and the discriminator learns from targets over time. A new comparison tests whether a learned interaction with each local reference can steer the field in the required direction. [Critic comparison](https://github.com/HyperGAN/anima-particle-sliders/pull/79)

The historical W128 baseline scored 67.06 across eight new backbones on version 1. That figure belongs to the earlier score. [Component readings, derivative counterfactual and legacy seed data](anima-toy-diagnostics.json)

## Numerical reach of the caption-edit path

With the exact teacher edit and spatial field supplied to the evaluator, applying that edit to an already-rounded BF16 neutral caption scored 94.04, 94.81 and 93.41 on three independent seeds. Applying the same edit before the frozen transformer's input cast scored 100 on each seed. Both variants ran through the actual adapter prediction entry point with the same teacher fields, dial and score. This isolates a numerical gap in the earlier generator path. The corrected path is used in a new stock-adversarial study of a learned shared caption displacement. [Implementation and native witness](https://github.com/HyperGAN/anima-particle-sliders/pull/81)

On quadrant seeds 9103 and 10331, fresh W128 replays reproduced the historical v1 scores and selected dials exactly. With the spatially sensitive v2 score and a newly calibrated dial, the same trained replays scored 21.08 and 20.76. This comparison isolates the scoring protocol from retraining variability on these two fixtures.

## Smaller spatial-mask diagnostic

The order-aware separable mask scored 18.53 on unseen quadrant scenes. Its equal-parameter training-mean control scored 16.64, and the earlier dense mask reached 28.46. All three used the same seed, training scenes and 512 supervised updates. The separable mask put 26.3% of its edit energy inside the intended quadrant. In its evaluation-only component swap, supplying the exact teacher edit gave 24.02 and supplying the exact mask gave 55.82. This configuration missed the predeclared 60-point diagnostic gate. [Matched diagnostic implementation](https://github.com/HyperGAN/anima-particle-sliders/pull/80)

## Can the training scenes teach the location?

A decision tree learned from the four neutral caption tokens and the observed changes in 64 pairs of training fields. It chose its depth by cross-validation on those training scenes. Across three independent backbones it placed the edit in the exact region on **380 of 384** held-out scenes. Reassigning the same training fields to unrelated neutral captions recovered **26 of 384**. Given the exact caption edit at evaluation, its quadrant scores were **99.22, 98.44 and 99.22**. The evidence isolates the location signal. The adversarial model must learn the edit and its location together. [Reproducible diagnostic and the learned routing experiment](https://github.com/HyperGAN/anima-particle-sliders/pull/83)

## Learning the edit from field pairs

A shared caption displacement, a learned magnitude and a tree for location were fitted using only the 64 training scenes on development seed 22003. Every held-out prediction used the neutral caption and the frozen model. The aligned fits all selected dial 1 on calibration. The control reassigned the field change to a different training scene at the same timestep and trajectory position.

| Training field assignment | Constant | Context-dependent strength | Quadrant | Mean |
|---|---:|---:|---:|---:|
| Correct scene | 86.20 | 64.01 | 79.17 | 76.46 |
| Unrelated scene | 44.73 | 38.83 | 1.89 | 28.48 |

These are 448-step supervised diagnostics. The 90-point development gate for both constant and quadrant was missed. The 79.17 quadrant reading used a learned edit and a learned location on unseen scenes. The earlier 99-point location diagnostic supplied the exact edit at evaluation. [Training and controls](https://github.com/HyperGAN/anima-particle-sliders/pull/84)

On a separate development seed, the spatially aligned reference critic changed how the training signal reached the generator. Across 32 two-scene held-out batches at the unit dial, the mean cosine between critic-score ascent and native-field error descent on mask parameters was +0.176 with the aligned head, −0.108 with shuffled sites and −0.104 with the original paired critic. Each cosine used the frozen, trained generator and critic at the same native timestep. The corresponding quadrant scores were 15.84, 15.88 and 15.97. Reference information reached the mask, but the fitted slider’s effect did not improve on this seed. [Paired critic comparison](https://github.com/HyperGAN/anima-particle-sliders/pull/79)

## Can a trained critic recognize the right dose?

We replayed three archived critics on the same 128 unseen quadrant scenes at timestep 650. Each comparison used 16 shared noise draws per scene. The misplaced and diffuse edits had the same field magnitude as the requested edit. The counts show how often each critic scored the exact dose higher.

| Critic | Half dose | Twice the dose | Wrong quadrant | Diffuse edit |
|---|---:|---:|---:|---:|
| Aligned reference | 128 | 0 | 125 | 68 |
| Site-shuffled reference | 127 | 0 | 65 | 1 |
| Original paired critic | 127 | 1 | 65 | 1 |

The aligned critic recognized the correct location on 125 scenes and preferred twice the requested dose on all 128. The trained generator itself produced a weak effect. These preferences describe how the critic ranks controlled edits. [Critic replay and training code](https://github.com/HyperGAN/anima-particle-sliders/pull/88)

In a separate discriminator-only fit, a learned comparison of local features saw 64 updates. With undersized fake edits it preferred the exact dose over half on 126 of 128 scenes and over 1.5 times the dose on four. Adding oversized, displaced and diffuse fakes reversed those counts to two and 124. Neither exposure produced a consistent preference for the requested strength on this seed.

## Learning scene-specific strength from neutral inputs

On development seed 22003, giving the previous supervised fit the correct scene magnitude at evaluation raised its context score from 64.01 to 81.65. Giving it the correct displacement direction alone yielded 64.47. A new supervised diagnostic estimated a relative strength for each training scene and learned to predict those strengths from the neutral caption. The dial for each fit was selected on a separate calibration split before evaluating the 128 held-out scenes.

| Training field assignment | Constant | Context-dependent strength | Quadrant | Mean |
|---|---:|---:|---:|---:|
| Correct scene | 83.05 | 79.59 | 80.93 | 81.19 |
| Unrelated scene | 45.93 | 39.50 | 2.17 | 29.20 |

Predicted context strength correlated with the teacher at **0.928** on unseen scenes. With training fields reassigned to unrelated scenes the correlation was **−0.105**. The previous dense predictor reached 0.015 on this same fixture. The new fit missed its predeclared score thresholds. The five-seed adversarial qualification remains open. [Implementation](https://github.com/HyperGAN/anima-particle-sliders/pull/90) · [Measurements, controls, file hashes and Neon receipts](anima-toy-dose-diagnostics.json)

## Can a trained critic reverse its advice as the generator changes?

A critic trained against an undersized edit can prefer a still stronger edit beyond the target. For two equal-variance Gaussian fields, the slope of the log likelihood ratio points from the current fake mean toward the real mean. It reverses when those means change places. The practical question is whether the trained critic gives a generator the right direction from its current output.

Each critic was fitted separately against a fixed generator producing a half-strength edit, a 1.5-times edit or a full edit in the wrong quadrant. Each fit used 64 training scenes and 64 discriminator updates. We measured the gradient of its score on 128 unseen native scenes with 16 common noise draws. Values are means over three independently seeded backbones. A teaching cosine of 1 points directly toward the remaining field error. The intended quadrant occupies 25% of the sites.

| Critic | Teaching cosine at half dose | Teaching cosine at 1.5 times | Teaching cosine for misplaced edit | Gradient energy in intended quadrant for misplaced edit |
|---|---:|---:|---:|---:|
| Learned scene intercept | 0.346 | 0.364 | 0.082 | 27.9% |
| Centered | 0.347 | 0.362 | 0.081 | 28.0% |
| Unrelated reference edit | 0.348 | 0.369 | -0.005 | 25.0% |
| Untrained critic | 0.023 | -0.022 | -0.002 | 25.0% |

The learned intercept missed its predeclared advantage over the centered critic. The scene reassignment control measures how much of the signal depends on knowing the intended edit for that scene. No generator took an optimizer step in this diagnostic. [Direction test](https://github.com/HyperGAN/anima-particle-sliders/pull/92)

A separate diagnostic compared learned and prescribed curvature with a random untrained feature-distance control at noise 0.15. The table reports the lowest of the four exact-dose win rates against half dose, 1.5 times dose, misplaced and diffuse edits, averaged over the three seeds within each exposure regime.

| Critic | Undersized training edits | Mixed training edits |
|---|---:|---:|
| Learned feature distance with prescribed sign | 0.5% | 1.0% |
| Learned sign from zero | 0.5% | 1.0% |
| Site-shuffled feature distance | 0.5% | 1.0% |
| Untrained feature distance | 53.4% | 53.4% |
| Bilinear reference | 0.3% | 0.8% |

These fixed-critic rankings describe dose sensitivity. The toy qualification uses trained generators and the calibrated half- and full-strength effect on five fresh seeds. [Curvature test](https://github.com/HyperGAN/anima-particle-sliders/pull/91) · [Per-seed measurements, weight hashes and Neon receipts](anima-toy-critic-tracking.json)

## Does subtracting the neutral field improve location guidance?

A per-site quadratic critic learned how to score candidate and reference changes relative to neutral. Both quadratic coefficient matrices can take either sign. All three quadratic arms used the same initialization law, parameter count, training-edit scale and common-noise magnitude. One control retained the absolute fields, and another permuted the reference sites. Each critic received 64 updates against a fixed generator on 64 scenes. We measured its score gradient on 128 separate scenes per backbone. The first seed cleared the development test and triggered fresh generator fits.

For a misplaced edit, a cosine of 1 means the gradient points directly toward the required correction. The desired quadrant occupies 25% of all sites. The common change magnitude across the three quadratic arms controls one difference between the edited and absolute coordinate systems. The absolute arm also has larger feature values because it retains the neutral field.

| Critic | Correction cosine on misplaced edits, three-seed mean | Gradient energy in the desired quadrant by seed (44101, 44203, 44317) | Under-dose correction cosine | Over-dose correction cosine |
|---|---:|---|---:|---:|
| Neutral-centered | 0.347 | 73.7%, 32.3%, 47.8% | 0.451 | 0.537 |
| Absolute fields | 0.013 | 25.6%, 24.9%, 24.5% | 0.305 | 0.334 |
| Site-permuted reference | 0.003 | 24.0%, 23.0%, 20.0% | 0.389 | 0.519 |
| W128 aligned reference | 0.081 | 32.2%, 25.5%, 26.3% | 0.347 | 0.362 |

1 of the three backbones cleared all predeclared thresholds. Neutral centering gave a larger wrong-site correction than both matched quadratic controls on each backbone. The improvement varied across seeds. The separate end-to-end trial measures whether it increases the generator’s held-out transition score. [Critic test](https://github.com/HyperGAN/anima-particle-sliders/pull/94) · [Fresh generator comparison](https://github.com/HyperGAN/anima-particle-sliders/pull/96) · [Per-seed measurements and hashes](anima-toy-edit-coordinate-evidence.json)

## Could the existing game teach its generator where to apply the edit?

Three archived W128 critics had already trained alongside their generators for 448 updates. We froze both models and measured how increasing the mask in each quadrant would change the critic’s score. The calculation used each generator’s own learned displacement, a uniform half-open mask, eight native training rows per scene and 16 shared noise draws per row. A depth-two tree learned to predict the highest-utility quadrant from the neutral caption on 64 training scenes. Held-out accuracy counts the exact requested quadrant on 128 separate scenes. Chance is 32 correct.

| Model seed | Trained critic | Unrelated reference | Random critic | Field-MSE diagnostic |
|---:|---:|---:|---:|---:|
| 22003 | 110 | 37 | 33 | 126 |
| 33427 | 126 | 50 | 29 | 126 |
| 33547 | 27 | 31 | 30 | 128 |

The trained critic supplied a learnable location signal on two backbones. On the third, it did worse than the unrelated-reference control even though the field-MSE diagnostic recovered every held-out quadrant. This separates unreliable critic guidance on that backbone from a generator that fails to use available guidance on the other two. These frozen-model readouts measure the critic’s score gradient. Qualification still requires fresh adversarial training and the held-out slider transition score. [Diagnostic implementation](https://github.com/HyperGAN/anima-particle-sliders/pull/97) · [Results and verification hashes](anima-toy-mask-credit.json)

## Do the critic and the generator use the same scale for the edit?

Three fresh one-step fits use the same shared generator, quadratic critic, quadrant training batch and physical noise of 0.15 on seed 41009. Changing engine units preserves the physical candidates and initial critic scores within 1e-6. The gradient of the generator loss through the fake critic logits stays nearly unchanged in physical units. A separate gradient path grows as the response unit gets smaller. The final column measures the actual shared-displacement update against the parameter-space direction that would correct that batch.

| Response unit | Through-logit gradient norm in physical units | Other gradient norm in physical units | Through-logit / total field gradient norm | Actual displacement update alignment |
|---:|---:|---:|---:|---:|
| 0.0329 | 0.00354 | 0.56645 | 0.006 | 0.470 |
| 1.0000 | 0.00354 | 0.01862 | 0.180 | 0.523 |
| 10.0000 | 0.00344 | 0.00186 | 0.805 | 0.599 |

The through-logit / total column is a ratio of vector norms. The two components can point in different directions. Replaying the smallest and largest units without the loss observer reproduced every RAW generator and critic tensor and the held-out score exactly. These single-update measurements establish a change in the source of the gradient. The full fits test whether that change helps place the effect. [Matched response-unit experiment](https://github.com/HyperGAN/anima-particle-sliders/pull/100) · [High-unit comparison](https://github.com/HyperGAN/anima-particle-sliders/pull/103)

## How much spatial edit can four neutral-caption probes express?

Four fixed orthogonal perturbations of the neutral caption produce four native fields. A least-squares diagnostic measures the target edit energy those fields span on 64 calibration scenes, over eight native trajectory and timestep strata. Allowing coefficients to vary by site gave the following results on the quadrant task.

| Backbone seed | Independent coefficients per site | Same coefficients across sites |
|---:|---:|---:|
| 53113 | 73.5% | 13.7% |
| 53201 | 71.4% | 18.1% |

The projection uses the calibration target to measure attainable energy. The fresh generator must learn coefficients from neutral captions through its adversarial updates. The full comparison keeps the four basis directions fixed and tests the location with matched spatially tied coefficients. [Diagnostic](https://github.com/HyperGAN/anima-particle-sliders/pull/101) · [Generator experiment](https://github.com/HyperGAN/anima-particle-sliders/pull/102) · [Measurements and verified receipts](anima-toy-native-units-and-basis.json)

## Do the learned masks follow the unseen scene?

In this stock experiment the spatial and amplitude heads both use signed neutral caption coordinates. A matched arm adds centered squared coordinates to both heads. Each generator trains for 448 updates. Correct quadrant counts the scenes where the learned mask has its highest mean in the intended quadrant. Each quadrant covers four of sixteen sites and chance accuracy is one in four.

| Backbone | Head inputs | Correct masks on 128 unseen scenes | Actual edit energy in target quadrant | Held-out transition | Transition with masks reassigned across scenes |
|---:|---|---:|---:|---:|---:|
| 46301 | Signed | 98 | 42.0% | 30.00 | 19.93 |
| 46301 | Signed and squared | 52 | 28.2% | 18.04 | 15.71 |
| 46411 | Signed | 107 | 41.6% | 28.74 | 21.19 |
| 46411 | Signed and squared | 51 | 28.1% | 20.89 | 19.69 |

The read-only replay removes squared inputs from one trained head at a time and preserves the original calibration dose. Independent factorial training tests whether the two heads benefit from different features. [Original experiment](https://github.com/HyperGAN/anima-particle-sliders/pull/98) · [Independent factorial and replay](https://github.com/HyperGAN/anima-particle-sliders/pull/104)

At fixed physical noise of 0.15, the following matched 448-update quadrant fits test whether increasing the share of the generator gradient through the critic improves actual placement. They use a different generator architecture and matched backbones within each row.

| Backbone | Unit 1, aligned | Unit 1, shuffled | Unit 10, aligned | Unit 10, shuffled |
|---:|---:|---:|---:|---:|
| 41009 | 21.41 | 21.27 | 21.88 | 21.37 |
| 41017 | 22.62 | 22.64 | 22.78 | 22.64 |

These are development-backbone results on the quadrant component. Qualification uses the mean of all three effect transitions on five fresh backbones. [High-unit experiment](https://github.com/HyperGAN/anima-particle-sliders/pull/103) · [Verified fit and replay records](anima-toy-spatial-followup.json)

## How much of the generator update flows through the critic score?

On the same quadrant fixture, we measured the stock generator loss during training with three critics. For each sampled update we measured the total field gradient, the component through the fake logits and the remainder. We also measured whether the actual spatial-mask parameter update moved toward the same-batch field correction. This is one development backbone. The table averages the sampled updates at each horizon.

| Updates | Critic | Logit descent alignment with field error | Full descent alignment | Direct path share of component norms | Actual mask update alignment with parameter-space error |
|---:|---|---:|---:|---:|---:|
| 64 | Edit-coordinate quadratic | 0.319 | 0.268 | 37.8% | 0.299 |
| 64 | Shuffled sites | 0.260 | 0.221 | 37.6% | 0.205 |
| 64 | Width-128 reference critic | 0.296 | 0.286 | 20.4% | 0.223 |
| 448 | Edit-coordinate quadratic | 0.308 | 0.272 | 28.0% | 0.268 |
| 448 | Shuffled sites | 0.233 | 0.205 | 27.8% | 0.177 |
| 448 | Width-128 reference critic | 0.283 | 0.275 | 15.7% | 0.214 |

The edit-coordinate head passed the 64-step gate comparing its mean signed logit-gradient projection toward the field error with the site-shuffled control. Instrumented and plain runs gave identical RAW generator and critic tensors and identical held-out scores at every reported horizon. A cosine of one indicates the same direction. The direct share divides the residual norm by the sum of the residual and logit norms. The two components can have different directions. [Experiment and parity checks](https://github.com/HyperGAN/anima-particle-sliders/pull/99) · [Per-update observations and verified archives](anima-toy-live-loss.json)

## Edit placement and strength on two held-out backbones

Each signed-caption generator trained for 448 adversarial updates. The location intervention places its learned mask mass in the true quadrant, keeps its learned caption edit and selects a new dose on 64 independent calibration scenes. The direction intervention substitutes the true caption direction at the learned edit norm, keeps the learned mask and also recalibrates. Scores use the same 128 held-out scenes per backbone and the original half/full-dose metric.

| Backbone | Learned quadrant correct | Trained slider | Reassigned masks | True location and recalibrated dose | True direction and recalibrated dose | Exact teacher |
|---:|---:|---:|---:|---:|---:|---:|
| 46301 | 98/128 | 30.00 | 19.93 | 61.18 | 31.71 | 100.00 |
| 46411 | 107/128 | 28.74 | 21.19 | 56.58 | 31.37 | 100.00 |

On both backbones the trained mask placed its largest share in the correct quadrant on most scenes, but only about 42% of the actual edit energy landed there. Correcting placement and recalibrating gained 31.18 and 27.84 points. These interventions use known teacher information and count as diagnostics. Qualification requires ordinary adversarial fits to average at least 95 across the three effects on five fresh backbones and beat matched controls. [Frozen replay code](https://github.com/HyperGAN/anima-particle-sliders/pull/106) · [Eight interventions, dials and artifact hashes](anima-toy-native-edit-components.json)

## How much does a fixed spatial mask mass constrain the edit?

This diagnostic supplies the correct native caption edit, scene gain and spatial support. For each trained-slider task, two witnesses use independent calibration scenes to choose a caption dose. The second witness also chooses a positive mask multiplier. The native teacher and wrong-support control use the same half/full-dose evaluation on 128 held-out scenes.

| Backbone | Effect | Mask mean fixed at one | Mask mean calibrated | Wrong support at calibrated strength | Exact teacher |
|---:|---|---:|---:|---:|---:|
| 46301 | quadrant | 83.14 | 91.49 | 0.26 | 100.00 |
| 46301 | context | 93.77 | 99.78 | Uniform support | 100.00 |
| 46301 | constant | 100.00 | 100.00 | Uniform support | 100.00 |
| 46411 | quadrant | 82.85 | 91.44 | 0.39 | 100.00 |
| 46411 | context | 93.84 | 94.62 | Uniform support | 100.00 |
| 46411 | constant | 100.00 | 100.00 | Uniform support | 100.00 |

A separate physical multiplier gained 8.35 and 8.59 points on the quadrant effect, below the prespecified 15-point threshold for a dedicated adversarial run. On this grid, the two ideal-support witnesses both outperform the trained generator’s quadrant scores. Their privileged inputs make these reachability measurements. [Native witness code](https://github.com/HyperGAN/anima-particle-sliders/pull/109) · [Calibrated settings, held-out readings and proof hashes](anima-toy-mask-mass.json)


## Do the strongest learned caption features carry the location signal?

Each signed-caption generator trained for 448 stock adversarial updates. The ranked replay keeps a calibration-selected fraction of the spatial head’s learned feature influence. The caption edit and magnitude head stay fixed. The scale-only control keeps all features and calibrates temperature and dose. Five independent random rankings use the same support sizes and calibration budget. Each policy is scored on the same 128 held-out scenes per backbone.

| Backbone | Trained | Scale and dose only | Ranked features | Random rankings, mean | Ranked features kept |
|---:|---:|---:|---:|---:|---:|
| 46301 | 30.00 | 31.26 | 33.84 | 31.26 | 2 |
| 46411 | 28.74 | 31.55 | 32.91 | 31.55 | 2 |
| 47101 | 33.01 | 34.22 | 35.19 | 34.22 | 3 |

This frozen replay fell short of the three-backbone rule for a new adversarial training study. The rule requires a score of at least 60 and a margin of at least 15 over each control on every backbone. This is a development result on the quadrant effect. [Pruning and controls](https://github.com/HyperGAN/anima-particle-sliders/pull/110) · [Readouts, selections and hashes](anima-toy-location-feature-selection.json)

## Does a more contiguous edit improve the transition?

Two 448-update generators learned to distribute edit strength across spatial sites. Removing their uniform component and concentrating the edit on a connected patch each improved the held-out quadrant transition on both backbones. Each row uses the same trained caption edit and RAW weights. Doses were selected on 64 separate calibration scenes and scored on 128 held-out scenes per backbone.

| Frozen spatial rule | Backbone 46301 | Backbone 46411 |
| --- | ---: | ---: |
| Uniform over the grid | 23.11 | 22.27 |
| Original learned mask | 40.00 | 33.57 |
| Spatial softmax alone | 43.61 | 36.39 |
| Highest-scoring sites, same site count as the patch | 45.18 | 35.45 |
| Connected patch with equal weight per site | 49.82 | 38.19 |

Calibration selected the original softmax temperature and a patch threshold of half the peak per axis. The patch placed 78.6% and 69.9% of the output edit energy in the target region, up from 68.1% and 61.4% with the spatial softmax alone. Its full-dose projected gain exceeded its half-dose gain on both backbones. The patch gained 6.21 and 1.80 score points over the spatial softmax. The second gain fell short of the predeclared two-point minimum. These are frozen-weight measurements on the localized effect. Five-backbone qualification requires fresh adversarial training across all three effects. [Scores, controls and artifact hashes](anima-toy-frozen-routing.json)

## Real Anima check of the overall development leader

Across the completed three-effect stock-adversarial comparisons available at selection, `units-noise-only` led with **44.48**. Its matched control averaged **43.50** on the same two development backbones. The selected generator applies a shared caption displacement through a learned sigmoid spatial mask. Its per-site quadratic critic uses common noise with standard deviation estimated from the training edit. The five-backbone toy qualification remains open.

On the real Anima Turbo v1.1 model, a two-update port check generated a nonzero iris edit. At the second update, the generator loss was 1.78290 and the critic loss was 1.03290. The observed noise standard deviation was 0.05902, and the native RAW export reproduced the edited field exactly after reloading. This verifies fitting and replay at the real caption width of 1024. Held-out slider quality requires the full Studio comparison. [Native two-update receipt](anima-real-response-noise-check.json) · [Anima implementation](https://github.com/HyperGAN/anima-particle-sliders/pull/117)

## Do more uniform caption edits improve trained sliders?

A transform estimated from neutral scenes made a fixed caption displacement produce more uniform changes in the output across caption directions. We then trained the same generator and critic from identical parameters and random states under each coordinate system. All eight fits used 50 stock ParticleGAN updates on the constant-effect task.

| Backbone | Caption coordinates | Variation across directions | Cosine with the shared target edit | Held-out effect-transition score |
| --- | --- | ---: | ---: | ---: |
| 46301 | Original | 20.4% | 0.320 | 55.05 |
| 46301 | Estimated from neutral scenes | 4.7% | 0.228 | 47.84 |
| 46301 | Randomly rotated control | 20.9% | 0.212 | 53.77 |
| 46301 | Diagonal control | 19.5% | 0.302 | 54.68 |
| 46411 | Original | 13.8% | -0.038 | 34.80 |
| 46411 | Estimated from neutral scenes | 4.4% | -0.080 | 26.75 |
| 46411 | Randomly rotated control | 18.2% | -0.105 | 29.78 |
| 46411 | Diagonal control | 11.5% | -0.067 | 35.18 |

The neutral-scene transform reduced variation across directions on both backbones. After training, it lowered the held-out effect-transition score by 7.20 and 8.04 points compared with the original coordinates. It missed the prespecified alignment threshold on both backbones, so the 3,000-update follow-up did not run. [Physical measurements](https://github.com/HyperGAN/anima-particle-sliders/pull/115) · [Stock training experiment](https://github.com/HyperGAN/anima-particle-sliders/pull/118) · [Per-arm measurements and weight hashes](anima-toy-neutral-caption-stock.json)

## What happens when every edit has to compete for location?

A frozen adapter mixes two signals. One spreads the edit over the field and one distributes a fixed share across locations. Removing the first signal forces all edits through the learned spatial distribution. Each effect had its own 448-update fit. Both policies replayed exactly the same weights, and each strength was chosen using separate calibration scenes.

| Effect | 46301, mixed | 46301, spatial only | 46411, mixed | 46411, spatial only |
| --- | ---: | ---: | ---: | ---: |
| Constant | 61.04 | 57.04 | 58.18 | 53.54 |
| Caption-dependent strength | 54.94 | 50.97 | 53.66 | 50.42 |
| Localized | 40.00 | 43.61 | 33.57 | 36.39 |
| Mean | 51.99 | 50.54 | 48.47 | 46.79 |

Every score measures the requested effect transition on held-out scenes. Removing the uniform signal improved localization on both backbones and lowered the mean across the three effects on both. The pure spatial policy missed its prespecified promotion criteria. [Replay code](https://github.com/HyperGAN/anima-particle-sliders/pull/114) · [Measurements and weight hashes](anima-toy-spatial-global-tradeoff.json)

## How much does adaptive noise differ across real sliders?

The current paired base uses noise standard deviation 0.15. The transferred recipe measures the root-mean-square difference between the positive and neutral training fields. Each of the four frozen Studio caches contained 320 matched fields from 16 admitted teachers. Running the product calculation on the iris cache reproduced its dispatched optimizer setting exactly.

| Studio slider | Measured noise | Relative to 0.15 |
| --- | ---: | ---: |
| Stained-glass irises | 0.15412 | 1.03× |
| Gravity reversal | 0.23100 | 1.54× |
| Stained-glass sunlight | 0.24557 | 1.64× |
| Bad Intent | 0.30231 | 2.02× |

The iris trial changes the noise by 2.7%. On Bad Intent the same rule would roughly double it. These are training-input measurements. Held-out slider improvement requires a matched training and rendering comparison. [Calculation used by Anima](https://github.com/HyperGAN/anima-particle-sliders/blob/5562d23c7a56eca7e6ffd3581f710fbe7ee9071a/lumen_studio/response_noise.py) · [Computed values and cache identities](anima-studio-training-edit-scales.json)

## Repeating the transferred recipe on new toy backbones

The full challenger fitted each of the three effects independently on three additional development backbones. All nine native fits completed 448 stock updates, and the score was 43.59 overall. The original two-backbone screen scored 44.48. The release qualification requires 95 on five fresh backbones.

| Backbone | Constant | Caption-dependent strength | Localized | Mean |
| --- | ---: | ---: | ---: | ---: |
| 71109 | 57.70 | 50.95 | 22.30 | 43.65 |
| 71221 | 59.22 | 52.86 | 21.59 | 44.55 |
| 71333 | 56.40 | 49.92 | 21.36 | 42.56 |

These absolute scores describe the transferred recipe on independent development data. The generator and critic crossover compares variants on precisely these same fields. [Experiment code](https://github.com/HyperGAN/anima-particle-sliders/pull/119) · [Per-fit scores, selected strengths and RAW hashes](anima-toy-response-noise-repeat.json)

## Does the selected caption slider use its learned spatial map?

Nine trained RAW sliders on three development backbones were replayed on their original 128 held-out scenes per effect. Each replay used the original calibrated half and full dial and reproduced the intact score within one millionth of a point. The constant gain is the mean of the fitted map over all 64 training captions and all sites for that fit.

| Learned map at inference | Constant effect | Context-dependent effect | Local quadrant | Equal-effect mean |
| --- | ---: | ---: | ---: | ---: |
| Intact | 57.774 | 51.242 | 21.749 | 43.588 |
| Each caption’s mean across sites | 57.756 | 51.228 | 21.727 | 43.570 |
| One constant from training scenes | 57.778 | 51.183 | 21.739 | 43.567 |
| Map rotated 180° | 57.740 | 51.180 | 21.710 | 43.543 |

Removing spatial variation at inference cost 0.018 points on average. Replacing the whole head with one training-set constant cost 0.021. The native generator still uses a caption-dependent displacement. These figures measure the incremental value of the output map in trained toy adapters. A fresh scalar-only fit and a separate backbone family are needed to establish training and cross-family transfer. [Per-fit weights, dials and measurements](anima-toy-grid-replay.json)

## Frozen cross-backbone transfer for the selected caption slider

Nine trained Cosmos generators supplied their caption displacement and field gain to a separately frozen conditional U-Net. Both backbones used the same synthetic caption coordinates and 128 held-out latent scenes per fit. The primary transfer used the original calibration dial. Secondary controls reversed that dial or selected its strength on 64 independent target-backbone calibration scenes. The target received zero optimizer updates.

| Weight and dial setting | Constant | Context-dependent | Localized | Mean |
| --- | ---: | ---: | ---: | ---: |
| Original Cosmos | 57.77 | 51.24 | 21.75 | 43.59 |
| U-Net, source dial | 26.82 | 25.53 | 11.26 | 21.20 |
| U-Net, recalibrated dial | 41.80 | 35.89 | 17.14 | 31.61 |
| U-Net, reversed source dial | 0.33 | 0.53 | 0.33 | 0.40 |

Higher scores mean the measured effect followed the requested half and full transitions. Both frozen networks are miniatures. The separate from-scratch U-Net fits test the training recipe. [Experiment code](https://github.com/HyperGAN/anima-particle-sliders/pull/123) · [Weights and dial measurements](anima-toy-unet-frozen-full.json)

## Can the scalar slider render the effect in one frozen forward?

Nine Cosmos RAW checkpoints were replayed on the same 128 held-out scenes per fit. The two-forward slider blends the original and edited outputs. The one-forward path applies the edit directly to the caption. Multiplying the dial by the learned gain matches the two-forward model's first-order response at zero dose.

| Checkpoint replay | Constant | Caption-dependent strength | Localized | Mean |
| --- | ---: | ---: | ---: | ---: |
| Two forwards, original dial | 57.47 | 51.17 | 21.77 | 43.47 |
| One forward, original dial | 25.41 | 32.57 | 13.01 | 23.66 |
| One forward, original dial times learned gain | 57.33 | 50.87 | 21.76 | 43.32 |
| One forward, dial selected on 64 calibration scenes | 56.60 | 50.46 | 21.73 | 42.93 |

A hook on the frozen model counted one active forward for the direct edit and two for the output blend on Cosmos and U-Net. The fit comparison measures fresh training separately. [Experiment code](https://github.com/HyperGAN/anima-particle-sliders/pull/124) · [Dials, checkpoints and scores](anima-toy-single-forward-replay.json)

## Frozen cross-backbone transfer for the single-gain caption slider

Nine trained Cosmos generators supplied their caption displacement and field gain to a separately frozen conditional U-Net. Both backbones used the same synthetic caption coordinates and 128 held-out latent scenes per fit. The primary transfer used the original calibration dial. Secondary controls reversed that dial or selected its strength on 64 independent target-backbone calibration scenes. The target received zero optimizer updates.

| Weight and dial setting | Constant | Context-dependent | Localized | Mean |
| --- | ---: | ---: | ---: | ---: |
| Original Cosmos | 57.47 | 51.17 | 21.77 | 43.47 |
| U-Net, source dial | 26.85 | 25.60 | 10.71 | 21.05 |
| U-Net, recalibrated dial | 41.74 | 35.80 | 16.92 | 31.49 |
| U-Net, reversed source dial | 0.33 | 0.49 | 0.33 | 0.39 |

Higher scores mean the measured effect followed the requested half and full transitions. Both frozen networks are miniatures. The separate from-scratch U-Net fits test the training recipe. [Experiment code](https://github.com/HyperGAN/anima-particle-sliders/pull/123) · [Weights and dial measurements](anima-toy-unet-frozen-scalar.json)

## Stained-glass irises on matched native training fields

The Studio runs used the same 16 teachers, frozen target cache, seed, learning rates and 48 updates. For each teacher, one native latent was selected using the fixed cache-admission rotation. OFF was reproduced exactly. The signed projection onto the full teacher edit measures progress in the requested direction. A projection of 100% matches its magnitude along that direction. These are training fields at fixed dial settings. Held-out image ranking and confirmation are separate.

| Studio arm at update 48 | Half-dial projection | Full-dial projection | Full-dial edit RMS relative to teacher |
| --- | ---: | ---: | ---: |
| Paired product base | 14.33% | 23.40% | 57.63% |
| Overall-score caption challenger | 0.47% | 0.97% | 5.86% |

The base had the larger teacher-direction projection on 16/16 fields at half strength and 16/16 at full strength. The measurement covers one slider and an early checkpoint.

### Does the learned map matter on the real checkpoint?

At 224 updates the challenger was replayed on the same 16 training latents. The comparison measures the error of each approximation against the exact native edit. Native active outputs were independently reproduced bit for bit. The uniform two-forward blend uses the average of the fitted map for that caption. The scaled single-forward edit moves that average inside the caption displacement.

| Approximation | Half-dial relative RMS error | Full-dial relative RMS error | Full-dial cosine to native edit | Full-dial amplitude relative to native |
| --- | ---: | ---: | ---: | ---: |
| Uniform gain, two forwards | 1.59% | 1.46% | 1.000 | 0.996× |
| Scaled caption edit, one forward | 48.62% | 65.19% | 0.879 | 1.324× |
| Unscaled caption edit, one forward | 88.54% | 88.73% | 1.000 | 1.887× |

The uniform two-forward blend approximated the native field more closely at both strengths. Folding the gain into the caption changed the magnitude and direction of the trained response. The checkpoint replay measures fidelity to the current model. Image effects require the separate held-out panel.
[Replay code](https://github.com/HyperGAN/anima-particle-sliders/pull/125) · [Matched fields, gain controls and RAW receipts](anima-iris-native-checkpoint-fields.json)

## Effect acquisition after 48 toy updates

The base and caption challenger used the same fixtures and 1,024-update schedule across three effects and three toy backbones. The transition score uses a dial calibrated on separate scenes. Fixed-dial columns give the percentage of the full teacher edit recovered along its direction, averaged equally across the nine fits.

| Updates | Recipe | Held-out transition score | Training half dial | Training full dial | Held-out half dial | Held-out full dial |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 48 | Paired base | 38.76 | 3.92% | 8.90% | 4.15% | 9.16% |
| 48 | Caption challenger | 16.69 | 1.02% | 1.85% | 1.14% | 2.03% |

Each fit supplied one field per scene for 16 training and 128 held-out scenes. The early toy ranking agrees with the real iris training fields at update 48. The real-slider verdict uses Studio's held-out dose evaluation. [Matched real measurements](https://github.com/HyperGAN/particle-sliders/pull/530) · [Toy replay code](https://github.com/HyperGAN/anima-particle-sliders/pull/126) · [Raw field statistics and weight hashes](anima-toy-effect-acquisition-48.json)

## Generator learning rate on the grid-free slider (48 updates)

The single-gain arms used generator learning rates of 0.00075, 0.0015 and 0.003. Each native optimizer used 0.009 for the critic and 0.03 for the particle prior. The comparison holds the training fields, initialization, schedule and batch size fixed across the three rates.

| Split | Recipe | Mean held-out effect-transition score |
| --- | --- | ---: |
| 48 development updates | Single gain, 1× | 16.65 |
| 48 development updates | Single gain, 2× | 30.00 |
| 48 development updates | Single gain, 4× | 38.16 |
| 48 development updates | Caption with grid | 16.69 |
| 48 development updates | Paired product base | 38.76 |

The 48-update score measures acquisition speed. Selection uses the 448-update development comparison. [Experiment code](https://github.com/HyperGAN/anima-particle-sliders/pull/127) · [Native receipts and qualification rules](anima-toy-grid-free-generator-rates-early.json)

## How much does the learned grid change the final iris edit?

On the Stained-glass Irises Studio challenger, each replay replaces the learned 4×4 grid with that caption’s mean gain. The caption displacement, trained weights, two backbone evaluations and requested dial stay fixed. Each measurement uses one cached field from each of 16 training teachers. Independent reconstruction reproduced the native edit exactly before substitution.

| Studio update | Dial | RMS difference as a percentage of native edit | Alignment with native edit | Native progress toward teacher | Uniform-gain progress toward teacher |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 224 | 0.5 | 1.59% | 0.99988 | 9.91% | 9.85% |
| 224 | 1 | 1.46% | 0.99990 | 14.74% | 14.65% |
| 448 | 0.5 | 3.28% | 0.99953 | 18.52% | 18.11% |
| 448 | 1 | 3.25% | 0.99953 | 22.63% | 21.94% |

These readings quantify native field fidelity on training scenes. Studio evaluates visible effect transition on separate ranking and confirmation scenes. [Native replay implementation](https://github.com/HyperGAN/anima-particle-sliders/pull/125) · [Per-teacher measurements and checkpoint hashes](anima-real-iris-final-grid-replay.json)

## Effect acquisition after 448 toy updates

The base and caption challenger used the same fixtures and 1,024-update schedule across three effects and three toy backbones. The transition score uses a dial calibrated on separate scenes. Fixed-dial columns give the percentage of the full teacher edit recovered along its direction, averaged equally across the nine fits.

| Updates | Recipe | Held-out transition score | Training half dial | Training full dial | Held-out half dial | Held-out full dial |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 48 | Paired base | 38.76 | 3.92% | 8.90% | 4.15% | 9.16% |
| 48 | Caption challenger | 16.69 | 1.02% | 1.85% | 1.14% | 2.03% |
| 448 | Paired base | 39.38 | 15.95% | 31.84% | 16.58% | 33.03% |
| 448 | Caption challenger | 43.59 | 21.28% | 42.09% | 21.69% | 42.87% |

Each fit supplied one field per scene for 16 training and 128 held-out scenes. The early toy ranking agrees with the real iris training fields at update 48. The real-slider verdict uses Studio's held-out dose evaluation. [Matched real measurements](https://github.com/HyperGAN/particle-sliders/pull/530) · [Toy replay code](https://github.com/HyperGAN/anima-particle-sliders/pull/126) · [Raw field statistics and weight hashes](anima-toy-effect-acquisition-448.json)

## How does the mixed spatial contender rank with matched training exposure?

All three arms used batch 2 and 448 stock adversarial updates on the same scenes and fields. The mixed spatial arm and full challenger also shared the training-derived noise. The paired product base retained its fixed 0.15. The earlier mixed spatial result used batch 8.

| Split | Recipe | Constant | Caption-dependent strength | Localized | Mean |
| --- | --- | ---: | ---: | ---: | ---: |
| Development | Mixed spatial | 51.87 | 46.71 | 20.12 | 39.57 |
| Development | Transferred challenger | 57.77 | 51.24 | 21.75 | 43.59 |
| Development | Paired base | 51.54 | 46.21 | 20.38 | 39.38 |

The mixed spatial recipe did not meet the five-backbone toy qualification requirement. [Experiment code](https://github.com/HyperGAN/anima-particle-sliders/pull/121) · [Per-fit readings and weight hashes](anima-toy-matched-spatial-contender.json)

## Which part of the transferred recipe helps the projection adapter?

The four generator and critic combinations used the same inputs, target fields, measured noise and 448 stock updates. Within each backbone, matching components started from the same parameters. A separate product control used its original fixed noise of 0.15.

| Configuration | Constant | Caption-dependent strength | Localized | Mean |
| --- | ---: | ---: | ---: | ---: |
| Projection adapter + paired MLP | 52.83 | 46.55 | 20.34 | 39.91 |
| Caption displacement + quadratic | 57.77 | 51.24 | 21.75 | 43.59 |
| Projection adapter + quadratic | 53.63 | 47.37 | 20.45 | 40.48 |
| Caption displacement + paired MLP | 52.31 | 47.04 | 20.32 | 39.89 |
| Projection adapter + paired MLP, fixed noise | 51.54 | 46.21 | 20.38 | 39.38 |

Each development score is the mean on three backbones. Each effect had its own fit and a gain chosen on separate calibration scenes.

Neither crossed recipe cleared the advancement rule on the development backbones.

[Experiment code](https://github.com/HyperGAN/anima-particle-sliders/pull/120) · [Per-fit measurements and initialization checks](anima-toy-portable-critic.json)

## Can the effect transfer without a learned spatial mask?

Three new development backbones received the same scenes, targets, 448 stock updates, and held-out dial evaluation. The three projection-adapter arms used the same paired MLP critic. The complete Anima challenger used a caption displacement, a spatial mask and a quadratic critic.

| Configuration | Constant | Caption-dependent strength | Localized | Mean |
| --- | ---: | ---: | ---: | ---: |
| Projection adapter, fixed 0.15 | 51.54 | 46.21 | 20.38 | 39.38 |
| Projection adapter, fixed low noise | 52.77 | 46.61 | 20.54 | 39.97 |
| Projection adapter, noise from training edits | 52.83 | 46.55 | 20.34 | 39.91 |
| Selected full challenger, noise from training edits | 57.77 | 51.24 | 21.75 | 43.59 |

The mask-free arm did not meet the predeclared qualification rule. [Experiment code](https://github.com/HyperGAN/anima-particle-sliders/pull/119) · [Individual readings and provenance](anima-mask-free-noise-comparison.json)


## Stained-glass Irises challenger on held-out Studio scenes

Studio trained the overall-score caption challenger for 448 updates. The search selected strength 1.0 and labeled the effect weak. The frozen panel compares each ON render with its own OFF render and prompt. These numbers measure the challenger alone.

| Strength | Ranking gain, 8 scenes | Confirmation gain, 16 scenes | All 24 scenes |
| ---: | ---: | ---: | ---: |
| 0.5 | -0.13 | +1.69 | +1.08 |
| 1.0 | -0.25 | +3.31 | +2.12 |

At full strength 13 of 16 confirmation scenes improved. The native fit took 76.9 minutes on GPU 0. The first job saved its native weights and all dose measurements before Studio rejected the incomplete ordinary-LoRA package. The repaired export achieved a relative velocity MSE of 0.519 against the trained adapter on four separate distillation scenes. [Studio export fix](https://github.com/255BITS/sliders.ntcai.xyz/pull/354) · [Matched scene measurements, fit and export receipts](anima-real-iris-challenger-panels.json)

## Generator learning rate on the grid-free slider (448 development updates)

The single-gain arms used generator learning rates of 0.00075, 0.0015 and 0.003. Each native optimizer used 0.009 for the critic and 0.03 for the particle prior. The comparison holds the training fields, initialization, schedule and batch size fixed across the three rates.

| Split | Recipe | Mean held-out effect-transition score |
| --- | --- | ---: |
| 48 development updates | Single gain, 1× | 16.65 |
| 48 development updates | Single gain, 2× | 30.00 |
| 48 development updates | Single gain, 4× | 38.16 |
| 48 development updates | Caption with grid | 16.69 |
| 48 development updates | Paired product base | 38.76 |
| 448 development updates | Single gain, 1× | 43.47 |
| 448 development updates | Single gain, 2× | 51.75 |
| 448 development updates | Single gain, 4× | 51.20 |
| 448 development updates | Caption with grid | 43.59 |
| 448 development updates | Paired product base | 39.38 |

Single gain, 2× advanced to the fresh five-backbone comparison. [Experiment code](https://github.com/HyperGAN/anima-particle-sliders/pull/127) · [Native receipts and qualification rules](anima-toy-grid-free-generator-rates-development.json)

## Compare both generator rates with and without the spatial grid on 3 development backbones

The 448-update fits shared the same scenes, frozen teacher fields, noise rule across the caption arms, stock optimizer schedule and batch size. Each backbone contributed three equally weighted effects to the primary score. Each rate factor applies only to the generator.

| Recipe | Constant | Caption-dependent strength | Localized | Mean effect-transition score |
| --- | ---: | ---: | ---: | ---: |
| Learned grid, 2× | 71.42 | 60.92 | 23.45 | 51.93 |
| Learned grid, 4× | 73.39 | 60.70 | 20.00 | 51.37 |
| Single gain, 2× | 71.23 | 60.68 | 23.33 | 51.75 |
| Single gain, 4× | 74.14 | 60.38 | 19.08 | 51.20 |
| Learned grid, 1× | 57.77 | 51.24 | 21.75 | 43.59 |
| Paired product base | 51.54 | 46.21 | 20.38 | 39.38 |

The same factorial comparison continues on five fresh backbones. [Experiment code](https://github.com/HyperGAN/anima-particle-sliders/pull/129) · [All native receipts and per-backbone scores](anima-toy-shape-rate-development.json)

## Two grid-free rates on five fresh toy backbones

Each rate ran 448 updates on the same 15 backbone–effect combinations. The held-out score measures the effect at half and full strength. Each contrast shares a native generator initialization, critic, noise level, training data and held-out panel.

| Generator rate | Broad | Caption-dependent | Localized | Overall | Backbone wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2× | 70.58 | 59.69 | 23.10 | 51.12 | 3 / 5 |
| 4× | 72.94 | 60.08 | 20.11 | 51.04 | 2 / 5 |

The 2× minus 4× difference was +0.08 points. Neither rate reached the registered four-of-five preference. [All 30 native fit receipts and five paired differences](anima-toy-five-backbone-scalar-rate-pair.json) · [Independent three-rate follow-up](https://github.com/HyperGAN/anima-particle-sliders/pull/132)

## Stained-glass Irises through 224 matched Studio updates

These are the V2 paired base and the earlier caption model with a learned grid at its original rate. Each native checkpoint was replayed on 16 matched teacher fields. The image results are the two watched scenes used for Studio’s quick strength probes. Scores give percentage-point gains over each arm’s own OFF reading.

| Updates | Recipe | Teacher edit at half strength | Teacher edit at unit strength | Image gain at 0.75 | Image gain at 1.0 | Image gain at 1.25 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 48 | Paired base | 14.33% | 23.40% | +3.0 | +1.0 | +0.5 |
| 48 | Caption grid, 1× | 0.47% | 0.97% | -1.0 | -1.5 | -1.5 |
| 112 | Paired base | 15.59% | 25.54% | +2.5 | +0.0 | +4.5 |
| 112 | Caption grid, 1× | 1.59% | 3.51% | -1.0 | -1.5 | -1.0 |
| 224 | Paired base | 17.90% | 28.53% | +5.0 | +12.0 | +20.5 |
| 224 | Caption grid, 1× | 9.91% | 14.74% | -1.0 | -1.0 | +0.0 |

At step 224 and unit strength, the base’s ON images scored +20 and +3 points above the grid’s ON images. The judge gave the two runs’ identical OFF images readings one and two points apart. The final comparison uses a shared frozen OFF score for every held-out scene. [Native field measurements and all watched-image judgments](anima-iris-matched-training-and-preview-224.json)

## How often the trained Anima effect became clear

Studio’s existing judge rubric calls 0.75 clear and 1 unmistakable. The table counts held-out scenes where the OFF image scored below 0.75 and the ON image reached it. The last two columns compare half and full calibrated strength on the same scenes. These are the available native 448-update sweeps. Only the two sunlight runs form a matched architectural comparison here.

| Slider | Recipe | Selected strength | Gain over OFF | Became clear, ranking | Became clear, confirmation | Stronger at full strength | Mean half-to-full gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stained-glass irises | Caption grid, 1× | 1 | +2.12 | 0/8 | 0/16 | 14/24 | +1.04 |
| Stained-glass sunlight | Paired base | 1.65 | +64.96 | 3/8 | 9/16 | 24/24 | +50.54 |
| Stained-glass sunlight | Paired candidate, width 512 | 2.29 | +60.50 | 4/8 | 3/16 | 20/24 | +28.67 |
| Gravity reversal | Gmix | 0.875 | +57.12 | 2/8 | 7/16 | 22/24 | +35.21 |

The Iris grid’s small positive average gain produced zero clear transitions across 24 scenes. For sunlight, the paired base produced 12 clear transitions and the earlier paired candidate produced seven. [All OFF/ON judgments, missing-reading counts, dose changes and native receipts](anima-heldout-clear-effect-counts.json)

## Registered real Anima test on two effects

Prismatic motion echoes calls for thin cyan and magenta afterimages along moving outlines. Moonprint cyanotype calls for a full-scene Prussian-blue sun print with paper-white highlights. Each Studio trial compares the shipped paired base with the single-gain caption slider at two generator rates. A fourth policy selects one of those same fits using the training fields.

The primary reading is the effect gained over OFF on held-out scenes at the independently calibrated strength. Promotion requires a positive adjusted scene interval and positive confirmation differences at calibrated and nominal strength on both effects. At each effect, the challenger must produce a newly clear transition on at least one scene and match or exceed the base’s clear-transition count. Qualifying policies are ordered by average gain over the base, giving each effect equal weight. [Registration and exact native profiles](anima-two-slider-trial-registration.json)

## Generator learning rate on the grid-free slider (full study)

The single-gain arms used generator learning rates of 0.00075, 0.0015 and 0.003. Each native optimizer used 0.009 for the critic and 0.03 for the particle prior. The comparison holds the training fields, initialization, schedule and batch size fixed across the three rates.

| Split | Recipe | Mean held-out effect-transition score |
| --- | --- | ---: |
| 48 development updates | Single gain, 1× | 16.65 |
| 48 development updates | Single gain, 2× | 30.00 |
| 48 development updates | Single gain, 4× | 38.16 |
| 48 development updates | Caption with grid | 16.69 |
| 48 development updates | Paired product base | 38.76 |
| 448 development updates | Single gain, 1× | 43.47 |
| 448 development updates | Single gain, 2× | 51.75 |
| 448 development updates | Single gain, 4× | 51.20 |
| 448 development updates | Caption with grid | 43.59 |
| 448 development updates | Paired product base | 39.38 |
| 448 fresh-backbone updates | Single gain, 2× | 51.12 |
| 448 fresh-backbone updates | Single gain, 1× | 44.41 |
| 448 fresh-backbone updates | Caption with grid | 44.42 |
| 448 fresh-backbone updates | Paired product base | 40.05 |

No faster generator rate cleared the predeclared toy qualification. [Experiment code](https://github.com/HyperGAN/anima-particle-sliders/pull/127) · [Native receipts and qualification rules](anima-toy-grid-free-generator-rates-complete.json)

## Compare both generator rates on the single-gain slider on 5 fresh backbones

The 448-update fits shared the same scenes, frozen teacher fields, noise rule across the caption arms, stock optimizer schedule and batch size. Each backbone contributed three equally weighted effects to the primary score. Each rate factor applies only to the generator.

| Recipe | Constant | Caption-dependent strength | Localized | Mean effect-transition score |
| --- | ---: | ---: | ---: | ---: |
| Single gain, 1× | 59.34 | 51.75 | 22.14 | 44.41 |
| Single gain, 2× | 70.58 | 59.69 | 23.10 | 51.12 |
| Single gain, 4× | 72.94 | 60.08 | 20.11 | 51.04 |
| Learned grid, 1× | 59.25 | 51.85 | 22.15 | 44.42 |
| Paired product base | 53.15 | 46.60 | 20.42 | 40.05 |

The registered rule did not identify a unique winner on the five fresh backbones. [Experiment code](https://github.com/HyperGAN/anima-particle-sliders/pull/128) · [All native receipts and per-backbone scores](anima-toy-shape-rate-finalists.json)

## Compare both generator rates with and without the spatial grid on 5 fresh backbones

The 448-update fits shared the same scenes, frozen teacher fields, noise rule across the caption arms, stock optimizer schedule and batch size. Each backbone contributed three equally weighted effects to the primary score. Each rate factor applies only to the generator.

| Recipe | Constant | Caption-dependent strength | Localized | Mean effect-transition score |
| --- | ---: | ---: | ---: | ---: |
| Learned grid, 2× | 70.63 | 59.82 | 23.09 | 51.18 |
| Learned grid, 4× | 72.36 | 60.16 | 20.59 | 51.04 |
| Single gain, 2× | 70.58 | 59.69 | 23.10 | 51.12 |
| Single gain, 4× | 72.94 | 60.08 | 20.11 | 51.04 |
| Learned grid, 1× | 59.25 | 51.85 | 22.15 | 44.42 |
| Paired product base | 53.15 | 46.60 | 20.42 | 40.05 |

The registered rule did not identify a unique winner on the five fresh backbones. [Experiment code](https://github.com/HyperGAN/anima-particle-sliders/pull/129) · [All native receipts and per-backbone scores](anima-toy-shape-rate-factorial-fresh.json)

## Generator rate on nine independent toy backbones

After both original rates won at least two of five backbones, every new backbone received all three rates. Each row averages three effects at 448 updates. The primary score uses the dial calibrated on separate scenes. The unit-dial column reads the same held-out scenes at half and full nominal strength. The critic and particle rates remained fixed.

| Single-gain generator | Development mean | Independent mean | Independent at unit dial | Broad | Caption-dependent | Localized |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2× | 51.75 | 50.49 | 47.65 | 70.14 | 58.79 | 22.54 |
| 3× | 48.59 | 50.49 | 49.49 | 70.96 | 59.46 | 21.05 |
| 4× | 51.20 | 49.80 | 49.00 | 70.60 | 59.38 | 19.41 |

The registered comparison did not establish a consistent preference across all three rates. [All per-backbone scores and RAW receipts](anima-toy-nine-backbone-scalar-rates.json) · [Experiment source](https://github.com/HyperGAN/anima-particle-sliders/pull/132)

## Choosing generator rate from the training edit

Before any held-out results, the rule picked 2× when the edit occupied less than half as many effective positions as the frozen neutral response, and 4× otherwise. The same unmodified native trainer fit both candidate rates, so the assignment picks one exact RAW per task. No segmentation labels, held-out scores or model-specific tokens enter the choice.

| Rate policy | Broad | Caption-dependent | Localized | Nine-backbone mean | Same scenes at unit dial |
| --- | ---: | ---: | ---: | ---: | ---: |
| From training fields | 69.51 | 58.68 | 22.54 | 50.24 | 47.90 |
| 2× fixed | 70.14 | 58.79 | 22.54 | 50.49 | 47.65 |
| 3× fixed | 70.96 | 59.46 | 21.05 | 50.49 | 49.49 |
| 4× fixed | 70.60 | 59.38 | 19.41 | 49.80 | 49.00 |

On three conditional U-Net development backbones, fixed 2× scored 54.81, fixed 4× scored 57.10 and the training-field rule scored 57.28. This second-family analysis used existing endpoints. On the four archived real Studio training sets, the rule selected 2× for 4/4 sliders. Those observations measure the input choice.

The training-only rule did not establish the registered preference over every fixed rate. [Assignments frozen before the fits](https://github.com/HyperGAN/anima-particle-sliders/commit/ecfc5c7) · [All paired scores and verified native receipts](anima-toy-training-field-rate.json)

## What the dial adds between half and full strength

The replay measures how much of the teacher’s additional change each slider generates when its strength doubles from half to full. A projected change of 100% matches the teacher in the requested direction. Relative error also counts off-direction changes. Both original half/full scores replayed from each RAW at both dial settings across five held-out backbones, three effects and 128 scenes per backbone and effect.

| Dial | Effect | Base projected change | Single gain, 2× | Base scenes reaching half the teacher increment | Single gain, 2× |
| --- | --- | ---: | ---: | ---: | ---: |
| Calibrated | Broad | 64.5% | 85.1% | 81.1% | 99.4% |
| Calibrated | Caption-dependent | 64.0% | 75.7% | 69.1% | 89.1% |
| Calibrated | Localized | 35.7% | 41.4% | 13.8% | 21.6% |
| Calibrated | Overall | 54.7% | 67.4% | 54.6% | 70.0% |
| Nominal | Broad | 43.7% | 72.0% | 32.2% | 95.8% |
| Nominal | Caption-dependent | 45.5% | 70.1% | 34.7% | 80.9% |
| Nominal | Localized | 14.2% | 20.8% | 0.2% | 0.0% |
| Nominal | Overall | 34.5% | 54.3% | 22.3% | 58.9% |

At calibrated strength, mean scene-relative error in the added change was 1.130 for the base and 0.980 for the scalar. The localized task remained the weakest for both. These are descriptive measurements on the previously reported toy endpoints. Scene counts within a shared backbone do not constitute independent training replications. [Per-scene replay](anima-toy-half-to-full-confirmation.json) · [Replay source](https://github.com/HyperGAN/anima-particle-sliders/pull/137)

## Stained-glass Irises on both 448-update Studio checkpoints

The paired V2 base and the earlier caption generator with a learned grid used identical teachers, OFF images, and held-out scenes. Each fit selected its strength on separate calibration scenes. These measurements read the native RAW before packaging.

| Recipe | Selected strength | Half gain | Full gain | Ranking gain | Confirmation gain | Became clear from OFF | Stronger from half to full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shipped paired base | 1.91 | +4.21 | +33.54 | +33.88 | +33.38 | 0/24 | 21/24 |
| Earlier caption grid, 1× | 1 | +1.08 | +2.12 | -0.25 | +3.31 | 0/24 | 14/24 |

On the 16 training fields at unit strength the paired base recovered 31.3% of the teacher edit and the earlier grid recovered 22.6%. On the two watched preview scenes, the final unit-dial gains were +2.50 and +8.00 points, respectively. The table uses the separate full held-out panels.

Gains are percentage points on Studio’s question about jewel-colored panes and fine leading in the irises. The clear threshold is the judge’s existing 0.75 anchor. [Native measurements and dose details](anima-iris-full-effect-transition.json)

## Training the same slider recipes on two frozen backbone families

Each cell averages three independently trained backbones. All recipes used stock adversarial training at batch 2 for 448 updates. Both families used the same input scenes, effect definitions and metric. Training and evaluation used each family's own frozen response fields. The caption recipes measured their noise scale on those training fields. The paired base retained its fixed noise of 0.15.

| Backbone | Recipe | Trainable G parameters | Constant | Context-dependent | Localized | Mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Cosmos | Single-gain caption slider | 27,270 | 57.47 | 51.17 | 21.77 | 43.47 |
| Cosmos | Selected caption slider | 27,606 | 57.77 | 51.24 | 21.75 | 43.59 |
| Cosmos | Paired product base | 200,480 | 51.54 | 46.21 | 20.38 | 39.38 |
| U-Net | Single-gain caption slider | 27,270 | 73.05 | 60.38 | 23.09 | 52.17 |
| U-Net | Selected caption slider | 27,606 | 72.43 | 60.40 | 23.09 | 51.97 |
| U-Net | Paired product base | 759,424 | 67.81 | 56.47 | 22.32 | 48.87 |

These are development results on randomly initialized miniature backbones. [Experiment code](https://github.com/HyperGAN/anima-particle-sliders/pull/123) · [Matched native receipts](anima-toy-unet-training.json)

## Generator rate on a second frozen backbone

Each recipe trained from scratch on three mini-Cosmos and three conditional U-Net backbones, using 448 stock adversarial updates. The models saw the same neutral scenes and generated their own teacher fields. The scores give the broad, caption-dependent and localized effects equal weight.

| Recipe | Cosmos score | U-Net score | U-Net broad | U-Net caption-dependent | U-Net localized |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single gain, 1× | 43.47 | 52.17 | 73.05 | 60.38 | 23.09 |
| Single gain, 2× | 51.75 | 54.81 | 78.18 | 62.65 | 23.58 |
| Single gain, 4× | 51.20 | 57.10 | 82.62 | 65.62 | 23.07 |
| Learned grid, 1× | 43.59 | 51.97 | 72.43 | 60.40 | 23.09 |
| Paired product base | 39.38 | 48.87 | 67.81 | 56.47 | 22.32 |

The results measure training on two toy families. [Experiment source](https://github.com/HyperGAN/anima-particle-sliders/pull/130) · [Per-seed scores and checked native receipts](anima-toy-unet-generator-rate.json)

## What did the iris teachers actually show?

Studio selected 16 positive examples for the requested stained-glass pattern inside the iris. A follow-up visual inspection recorded external glasses, goggles, or lens-shaped pieces in **14 of 16 positive teachers**. One was ambiguous. One clearly showed colored panes within an anatomical iris. Both real training runs used these frozen teachers.

| Image set | Images | Visible eyewear | Uncertain eyewear |
| --- | ---: | ---: | ---: |
| Selected training positives | 16 | 14 | 1 |
| Matched training neutrals | 16 | 0 | 0 |
| Held-out OFF | 24 | 0 | 0 |
| Paired base at calibrated strength | 24 | 21 | 1 |
| Earlier spatial challenger at calibrated strength | 24 | 0 | 0 |

The paired base frequently reproduced a feature of the selected teachers. No held-out output clearly showed the intended within-iris effect in this inspection. The app’s own clear-effect count was also zero for both arms. Training on accurate iris teachers remains untested. One reader inspected shuffled images with hidden labels after noticing eyewear in four previously reviewed scenes. Small faces and occlusion limit the visibility of fine iris detail. [Image-level ratings and hashes](anima-iris-teacher-eyewear-inspection.json) · [Original matched result](https://github.com/HyperGAN/particle-sliders/pull/553)

## Can the caption slider train with a single scalar field gain?

All three recipes used identical scenes, training fields, batch size 2 and 448 adversarial updates. Removing the spatial head left every shared generator and critic parameter identically initialized. The two caption models used identical training-derived noise. The base used its native fixed noise.

| Split | Recipe | Constant | Caption-dependent strength | Localized | Mean |
| --- | --- | ---: | ---: | ---: | ---: |
| Development | Single field gain | 57.47 | 51.17 | 21.77 | 43.47 |
| Development | Learned grid | 57.77 | 51.24 | 21.75 | 43.59 |
| Development | Paired product base | 51.54 | 46.21 | 20.38 | 39.38 |
| Confirmation | Single field gain | 57.28 | 51.12 | 21.20 | 43.20 |
| Confirmation | Learned grid | 57.58 | 51.28 | 21.33 | 43.40 |
| Confirmation | Paired product base | 48.17 | 43.84 | 18.95 | 36.99 |

The scalar recipe did not meet the five-backbone qualification rule. [Experiment code](https://github.com/HyperGAN/anima-particle-sliders/pull/122) · [Native receipts and registered rules](anima-toy-scalar-field-gain.json)

## Does the single-gain caption model need spectral normalization during training?

Both quadratic critics begin with the same effective matrices. The stock critic keeps normalizing them during training. The comparison uses ordinary unconstrained trainable matrices after initialization. Both use the same caption generator, 2× generator rate, target-derived noise, stock optimizers and 448 updates.

| Backbones | Critic | Broad | Caption-dependent | Localized | Overall |
| --- | --- | ---: | ---: | ---: | ---: |
| 3 development | Normalized throughout | 71.23 | 60.68 | 23.33 | 51.75 |
| 3 development | Normalized at initialization only | 71.85 | 60.60 | 23.24 | 51.90 |
| 5 confirmation | Normalized throughout | 70.58 | 59.69 | 23.10 | 51.12 |
| 5 confirmation | Normalized at initialization only | 67.70 | 56.67 | 22.58 | 48.98 |

The experiment did not establish an advantage for removing the ongoing normalization. The plain critic did not meet the separate one-point tolerance across every backbone and effect. All five confirmation fits per effect were required for that tolerance check regardless of the development rank. [Native weights and per-backbone scores](anima-scalar-critic-initial-norm.json) · [Experiment source](https://github.com/HyperGAN/anima-particle-sliders/pull/135)

## Can redistributing the edit across caption positions improve the grid-free slider?

Both generators have one global output-field gain. The challenger adds 64 weights to vary the relative edit strength of four caption positions. The paired quadratic critic, native noise and 2× generator learning rate are shared. All common RAW generator and critic tensors were identical after the first update.

| Backbones | Single gain | Caption-bin gains | Calibrated difference | Nominal difference | Backbone wins for caption bins |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 development | 51.75 | 52.08 | +0.34 | +0.41 | 2/3 |

The registered comparison retained the single-gain toy contender. [Source receipts and effect-specific changes](anima-caption-bin-gain-comparison.json)

## Training a one-forward caption slider

The one-forward and two-forward scalar models shared every initial parameter and critic buffer, the same stock adversarial recipe, training fields, measured noise and batch size 2 for 448 updates. The single-forward model moves the learned gain into the caption edit. The full caption and paired projection recipes are controls.

| Split and recipe | Constant | Caption-dependent strength | Localized | Mean |
| --- | ---: | ---: | ---: | ---: |
| Development / One-forward scalar | 57.20 | 50.75 | 21.69 | 43.21 |
| Development / Two-forward scalar | 57.47 | 51.17 | 21.77 | 43.47 |
| Development / Full learned map | 57.77 | 51.24 | 21.75 | 43.59 |
| Development / Paired product base | 51.54 | 46.21 | 20.38 | 39.38 |
| Confirmation / One-forward scalar | 56.38 | 49.90 | 21.44 | 42.57 |
| Confirmation / Two-forward scalar | 57.20 | 50.58 | 21.48 | 43.09 |
| Confirmation / Full learned map | 57.34 | 50.59 | 21.62 | 43.18 |
| Confirmation / Paired product base | 48.89 | 43.66 | 19.54 | 37.36 |

The single-forward model did not meet the five-backbone toy qualification. [Experiment code](https://github.com/HyperGAN/anima-particle-sliders/pull/124) · [Matched fit receipts](anima-toy-single-forward-training.json)

## Giving the paired base the same generator learning rates

Both slider recipes trained with the same generator rate at each comparison, using the same fields and frozen backbone. Within the paired base, the generator learning rate was the only change. The shipped rate was 0.00075, the critic stayed at 0.009, and the particle prior stayed at 0.03.

| Backbones | Recipe and generator rate | Broad | Caption-dependent | Localized | Overall |
| --- | --- | ---: | ---: | ---: | ---: |
| 3 development | Paired base, 1× | 51.54 | 46.21 | 20.38 | 39.38 |
| 3 development | Paired base, 2× | 52.35 | 46.21 | 20.39 | 39.65 |
| 3 development | Single gain, 2× | 71.23 | 60.68 | 23.33 | 51.75 |
| 3 development | Paired base, 4× | 50.26 | 45.75 | 20.35 | 38.79 |
| 3 development | Single gain, 4× | 74.14 | 60.38 | 19.08 | 51.20 |
| 5 confirmation | Paired base, 1× | 53.15 | 46.60 | 20.42 | 40.05 |
| 5 confirmation | Paired base, 2× | 53.06 | 46.99 | 20.21 | 40.09 |
| 5 confirmation | Single gain, 2× | 70.58 | 59.69 | 23.10 | 51.12 |

The single-gain caption recipe met the four-of-five confirmation rule at 2×. [Scores and RAW receipts](anima-toy-incumbent-rate-control.json)

## Gravity reversal on real Anima with gmix and the earlier wide paired critic

The requested effect is loose objects and droplets lifting upward in a suspended stream. Both recipes completed 448 native updates with shared teachers, OFF images and 24 held-out scenes. The paired recipe in this comparison uses the earlier width-512 critic. The current paired base is a third Studio fit.

| Recipe | Calibrated strength | Gain from OFF | Ranking gain | Confirmation gain | Became clear | Stronger from half to full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gmix | 0.875 | +57.12 | +55.75 | +57.81 | 9/24 | 22/24 |
| paired width 512 | 1.125 | +54.29 | +49.75 | +56.56 | 10/24 | 19/24 |

The calibrated difference (wide paired minus gmix) was -2.83 points, with a stratified paired scene interval of [-12.21, +5.67]. In four scenes chosen independently of these scores, both recipes produced visibly airborne objects in several full-strength images. One seated reading scene showed little levitation, and some stronger settings also removed the room or changed the table. A single still can leave the direction of movement ambiguous. [Paired evidence, dose curves and visual notes](anima-real-gravity-gmix-and-wide-paired.json)

## Does a separate gain for each output channel improve the grid-free slider?

Both generators have one global output-field gain. The challenger learns a separate relative gain for each native output channel. Each gain applies uniformly across all sites and frames. The paired quadratic critic, native noise and 2× generator learning rate are shared. All common RAW generator and critic tensors were identical after the first update.

| Backbones | Single gain | Output channel gains | Calibrated difference | Nominal difference | Backbone wins for channel gains |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 development | 51.75 | 51.77 | +0.02 | -0.20 | 2/3 |

The registered comparison retained the single-gain toy contender. [Source receipts and effect-specific changes](anima-output-channel-gain-comparison.json)

## Does the grid-free quadratic critic need ongoing normalization on a conditional U-Net?

The single-gain caption model used the fixed 2× generator rate in all runs. The two critics start with the same effective matrices. One applies spectral normalization during training, the other learns ordinary matrices after initialization.

| Backbones | Normalized throughout | At initialization only | Difference |
| --- | ---: | ---: | ---: |
| 3 development | 54.81 | 54.18 | -0.63 |
| 5 confirmation | 53.11 | 51.19 | -1.92 |

The unconstrained critic missed the predeclared one-point tolerance across all five held-out backbone means and all three effect means. This is a measure of toy effect transitions. The frozen U-Nets use synthetic training pairs. [Receipt and subgroup scores](anima-unet-critic-normalization.json) · [Reproduction source](https://github.com/HyperGAN/anima-particle-sliders/pull/138)

## How does doubling the update budget affect the paired base and the grid-free contender?

The training horizon, sampling stream and rates are held fixed. Every reported 896-update trajectory reproduced its original 448-update native RAW byte for byte. All architecture comparisons are at equal update budgets.

| Backbones | Recipe | Calibrated at 448 | Calibrated at 896 | Change | Nominal at 448 | Nominal at 896 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 3 development | Shipped paired base | 39.38 | 39.60 | +0.22 | 32.45 | 34.53 |
| 3 development | Paired base, 2× rate | 39.65 | 39.60 | -0.06 | 35.23 | 35.63 |
| 3 development | Single-gain caption, 2× rate | 51.75 | 52.04 | +0.30 | 49.38 | 51.16 |

The registered development rule retained the original budget for the comparison. The two registered Studio slider studies use 448 updates. [Native RAW pairs and endpoint scores](anima-matched-448-896-updates.json)

## Gravity reversal across three real Anima recipes

All three demo Studio jobs reached 448 native updates on identical teachers and training rows. The table gives effect-score increases from the shared OFF images on eight ranking and sixteen confirmation scenes.

| Recipe | Selected dial | Gain | Ranking | Confirmation | Nominal gain | Newly clear | Stronger from half to full | Half-to-full gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shipped paired base | 1.594 | +67.92 | +72.88 | +65.44 | +59.92 | 15/24 | 18/24 | +25.33 |
| Original pooled Gmix | 0.875 | +57.12 | +55.75 | +57.81 | +58.58 | 9/24 | 22/24 | +35.21 |
| Paired width 512 | 1.125 | +54.29 | +49.75 | +56.56 | +54.46 | 10/24 | 19/24 | +37.38 |

These paired scene intervals use 20,000 resamples within the ranking and confirmation panels with an adjustment for the three pairwise comparisons.

| First minus second | Calibrated difference | Interval | Half-to-full difference | Interval |
| --- | ---: | --- | ---: | --- |
| Shipped paired base minus Original pooled Gmix | +10.79 | +1.88 to +20.50 | -9.87 | -26.67 to +6.83 |
| Shipped paired base minus Paired width 512 | +13.63 | +2.96 to +26.12 | -12.04 | -32.62 to +9.29 |
| Original pooled Gmix minus Paired width 512 | +2.83 | -5.67 to +12.21 | -2.17 | -19.12 to +12.67 |

On four further scenes selected independently of scores, all three recipes showed suspended objects at full strength. The blinded reading first saw a clear suspended stream at half strength in the coffee scene for Shipped paired base. A still image leaves the direction of motion ambiguous. [Native receipts, blind image observations and paired readings](anima-gravity-three-recipes.json)

## Does the grid-free slider still lead when only the training seed changes?

The frozen backbone, targets, calibration scenes and held-out scenes are identical within each family. The new fits vary the random seed for initialization, sampling and engine noise. The architecture comparison uses the calibrated mean across three effects at 448 updates.

| Frozen backbone | Fit seed | Shipped base | Single gain, 2× | Difference | Difference at nominal strength |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cosmos | 87107 (original) | 38.46 | 50.51 | +12.05 | +15.60 |
| Cosmos | 1 | 38.84 | 50.22 | +11.39 | +14.04 |
| Cosmos | 17 | 39.23 | 49.85 | +10.63 | +12.56 |
| U-Net | 91129 (original) | 47.88 | 55.26 | +7.38 | +15.94 |
| U-Net | 1 | 48.39 | 55.24 | +6.86 | +12.88 |
| U-Net | 17 | 48.01 | 54.33 | +6.32 | +14.79 |

Each family contributes one fixed backbone. The experiment tests training-seed sensitivity on those two models. [All effect scores, matched input hashes and native RAW receipts](anima-fixed-teachers-training-seeds.json)

## Five unseen conditional U-Nets

Each frozen network received the shipped paired projection base and the grid-free caption generator at 2× and 4×. Every recipe used 448 updates, three effect families and independent calibration and test scenes.

| Recipe | Broad | Caption-dependent | Localized | Calibrated overall | Unit dial |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shipped paired base | 63.20 | 52.51 | 21.27 | 45.66 | 38.21 |
| Single gain, 2× | 76.08 | 60.12 | 23.15 | 53.11 | 52.35 |
| Single gain, 4× | 83.10 | 64.79 | 23.52 | 57.14 | 56.65 |

Single gain, 4× beat both comparators on the registered four-of-five rule. [All paired differences and native receipts](anima-five-fresh-unet-scalar-rates.json) · [Experiment source](https://github.com/HyperGAN/anima-particle-sliders/pull/136)

## Does halving the physical training noise help the grid-free U-Net slider?

The two recipes share a normalized quadratic critic and a 2× generator learning rate. The lower-noise arm uses half the RMS of its training teacher edits. The learned field gain is uniform across space.

| Backbones | Stock score | Half-noise score | Difference | Nominal difference | Wins | Broad change | Caption-dependent change | Localized change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 development | 54.81 | 54.99 | +0.18 | -0.18 | 2/3 | +0.03 | +0.28 | +0.23 |
| 5 confirmation | 53.11 | 53.22 | +0.10 | -0.13 | 4/5 | -0.11 | +0.34 | +0.08 |

The half-noise arm missed the registered U-Net confirmation criteria. [Per-backbone scores, native field scales and RAW receipts](anima-unet-half-teacher-noise.json)

## How much noise should the grid-free slider see during training?

The stock scalar generator trains with noise equal to the RMS of its training teacher edits. Two alternatives use half and double that noise. Every arm uses the same generator, 2× generator rate, normalized quadratic critic and 448 updates.

| Backbones | Noise relative to teacher edit RMS | Stock score | Alternative score | Calibrated change | Nominal change | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 3 development | 0.5× | 51.75 | 52.83 | +1.08 | +1.16 | 2/3 |
| 3 development | 2× | 51.75 | 43.36 | -8.38 | -9.54 | 0/3 |
| 9 confirmation | 0.5× | 50.49 | 51.09 | +0.60 | +0.90 | 9/9 |

Development at 0.5× changed the calibrated score by effect (constant +1.83, context +1.38, quadrant +0.03).
Development at 2× changed the calibrated score by effect (constant -13.47, context -9.70, quadrant -1.98).
Confirmation at 0.5× changed the calibrated score by effect (constant +1.05, context +0.63, quadrant +0.12).

The registered comparison retained noise equal to the training teacher edit RMS. [Individual scores and RAW receipts](anima-grid-free-training-noise.json)

## Shipped paired base against the grid-free sliders on the nine-backbone panel

Twenty-seven new base fits used the same teachers, starting frozen models, training schedule and evaluation scenes as the two previously published scalar rates. Each backbone contributes equally.

| Recipe | Broad | Caption-dependent | Localized | Calibrated overall | Nominal overall | Wins over base |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shipped paired base | 47.99 | 42.65 | 19.31 | 36.65 | 29.11 | Reference |
| Single gain, 2× | 70.14 | 58.79 | 22.54 | 50.49 | 47.65 | 9/9 |
| Single gain, 4× | 70.60 | 59.38 | 19.41 | 49.80 | 49.00 | 9/9 |

Support on this panel requires a positive mean and at least seven backbone wins. The original toy solution criterion still requires a score of 95. [Per-backbone differences and native receipts](anima-nine-shipped-comparators.json)

## Stained-glass sunlight across three real Anima recipes

All three demo Studio jobs reached 448 native updates on identical teachers and training rows. The table gives effect-score increases from the shared OFF images on eight ranking and sixteen confirmation scenes.

| Recipe | Selected dial | Gain | Ranking | Confirmation | Nominal gain | Newly clear | Stronger from half to full | Half-to-full gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shipped paired base | 1.648 | +64.96 | +63.62 | +65.62 | +31.00 | 12/24 | 24/24 | +50.54 |
| Original pooled Gmix | 0.875 | +38.62 | +41.50 | +37.19 | +51.42 | 1/24 | 24/24 | +33.71 |
| Paired width 512 | 2.293 | +60.50 | +63.88 | +58.81 | +22.17 | 7/24 | 20/24 | +28.67 |

These paired scene intervals use 20,000 resamples within the ranking and confirmation panels with an adjustment for the three pairwise comparisons.

| First minus second | Calibrated difference | Interval | Half-to-full difference | Interval |
| --- | ---: | --- | ---: | --- |
| Shipped paired base minus Original pooled Gmix | +26.33 | +17.17 to +36.50 | +16.83 | +4.71 to +29.67 |
| Shipped paired base minus Paired width 512 | +4.46 | -2.00 to +11.62 | +21.88 | +10.88 to +33.75 |
| Original pooled Gmix minus Paired width 512 | -21.88 | -33.04 to -10.71 | +5.04 | -12.42 to +23.42 |

On the two central portraits in the four-scene blind check, two recipes projected jewel-colored bands across the person and background. The third mainly drew colored outlines or flat shapes. In the other two scenes, a vivid stained-glass window could dominate the image, which made the projected light harder to distinguish from the glass itself. [Native receipts, blind image observations and paired readings](anima-sunlight-three-recipes.json)

## Was stained-glass light actually projected onto the scene?

Astra rated every remaining confirmation scene with the recipe hidden. The twelve scenes were distinct from all previous visual checks. Each of the 36 strips showed OFF, calibrated half and calibrated full. A clear call required pane-shaped colored light on the existing scene. A colored window or a white stripe alone was insufficient.

| Recipe | Reader clear at full | Studio judge clear at full | Strengthened from half to full | Weakened from half to full |
| --- | ---: | ---: | ---: | ---: |
| Shipped paired base | 11/12 | 7/12 | 11/12 | 0/12 |
| Earlier paired width 512 | 10/12 | 2/12 | 9/12 | 1/12 |
| Original Gmix | 1/12 | 1/12 | 9/12 | 0/12 |

At full calibrated strength the base tied the wider paired recipe on 11 of 12 literal-effect labels and scored higher on 1. Colored fringes around white bands were a common Gmix substitute. In one wider-critic result the background became a stained-glass rosette without projecting colored light onto the cardigan or face. The Studio judge used its 0.75 clear anchor. This additional reading came from a single AI reader after the earlier numerical results were available.

[All anonymous notes, dose labels, matched native readings and paired counts](anima-sunlight-unseen-visual-confirmation.json)

## Does the grid-free slider keep its advantage with sixteen teacher scenes?

The three completed Studio jobs checked here each had 16 selected teacher scenes and 320 native field rows. The toy supplies eight rows per scene. Its small training set contains 128 rows and preserves the exact first sixteen scene shards from the full set. Every fit receives 448 updates and uses the same original evaluation scenes.

| Backbones | Recipe | 64 teachers | 16 teachers | Change | 16 teachers, nominal dial | Wins over base at 16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 3 development | Shipped paired base | 39.38 | 39.23 | -0.15 | 33.12 | Reference |
| 3 development | Single gain, 2× | 51.75 | 52.06 | +0.31 | 48.40 | 3/3 |
| 3 development | Single gain, 4× | 51.20 | 51.06 | -0.14 | 49.89 | 3/3 |
| 5 confirmation | Shipped paired base | 40.05 | 40.03 | -0.02 | 34.05 | Reference |
| 5 confirmation | Single gain, 2× | 51.12 | 50.99 | -0.13 | 46.99 | 5/5 |
| 5 confirmation | Single gain, 4× | 51.04 | 51.05 | +0.00 | 49.48 | 5/5 |

A supported lead at sixteen teachers requires a positive mean and four of five matching backbone wins. [Native counts, matched teacher shard receipts and per-effect outcomes](anima-sixteen-teacher-scenes.json)

## Can the critic learn more from the places where the teacher changes the field?

The aligned critic gives half its score to a uniform average and half to sites in proportion to the observed teacher edit energy. The control moves those weights to different sites. All three use the same grid-free generator, ten-step Turbo schedule, sixteen training scenes and 448 stock adversarial updates. The weighting applies only during training.

| Backbones | Training critic | Overall | Nominal | Broad edit | Context-dependent edit | Localized edit |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 3 development | Uniform average | 51.52 | 47.46 | 72.12 | 60.19 | 22.24 |
| 3 development | Teacher edit energy | 51.83 | 49.61 | 72.48 | 60.40 | 22.61 |
| 3 development | Displaced weights | 51.04 | 46.87 | 71.24 | 59.61 | 22.27 |

The aligned critic missed the registered development criteria. The study ended after the three development backbones. [Criteria, initial parameter checks, per-seed results and RAW receipts](anima-training-reference-energy.json)

## Does the grid-free adapter need a different output gain at early and late denoising steps?

The adversarial adapter was frozen at 448 updates. The diagnostic fitted one constant gain or two time-interpolated gains to its original 320 training fields. Each option chose its user dial on separate calibration scenes. The unchanged adapter reproduced both its archived held-out and nominal scores.

| Intervention on the frozen RAW | Calibrated score | Nominal | Broad | Context-dependent | Localized |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original grid-free 2× | 51.52 | 47.46 | 72.12 | 60.19 | 22.24 |
| Fitted constant multiplier | 51.60 | 48.05 | 72.33 | 60.61 | 21.86 |
| Fitted timestep-dependent multiplier | 51.44 | 47.98 | 72.35 | 60.23 | 21.75 |

The timestep-dependent gain fell short of the registered one-point margin against both controls. These fitted readouts do not enter the adversarial leaderboard as trained models.

[Field statistics, fitted gain curves, native receipts and held-out scores](anima-frozen-time-gain-diagnostic.json)

## The grid-free finalists on the Studio ten-step sampling schedule

Each miniature model trained on 16 scenes and 320 response fields. Training and evaluation used the product Turbo scheduler. All 864 checkable adjacent latent transitions matched the saved Studio fields exactly across three real jobs. Each toy fit received 448 adversarial updates.

| Backbones | Recipe | Calibrated score | Nominal score | Broad edit | Context-dependent edit | Localized edit | Difference versus base | Backbone wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 development | Shipped paired base | 39.01 | 33.68 | 51.22 | 45.86 | 19.95 | — | — |
| 3 development | Grid-free, 2× G | 51.52 | 47.46 | 72.12 | 60.19 | 22.24 | +12.51 | 3/3 |
| 3 development | Grid-free, 4× G | 50.23 | 49.04 | 73.51 | 59.90 | 17.26 | +11.22 | 3/3 |
| 5 confirmation | Shipped paired base | 39.91 | 34.86 | 52.01 | 47.77 | 19.95 | — | — |
| 5 confirmation | Grid-free, 2× G | 49.44 | 44.77 | 67.63 | 58.61 | 22.09 | +9.53 | 5/5 |
| 5 confirmation | Grid-free, 4× G | 48.57 | 46.12 | 69.44 | 60.05 | 16.22 | +8.66 | 5/5 |

The score measures the requested OFF-to-half and OFF-to-full transition. A confirmed lead requires a positive difference and four wins on five matching, previously unseen backbones. The toy success threshold is 95. The real Prismatic and Moonprint slider trials make the product decision independently.

[Registration, native replay checks, run receipts and individual results](anima-studio-trajectory-toy.json)

## Local gain from the network’s own predicted edit

This diagnostic used the same frozen 2× slider for each of nine backbone–effect combinations. A local multiplier used the channel-averaged energy of the change between the neutral and edited predictions. Two parameters were fitted to the original sixteen training scenes. Each method’s dial was calibrated on separate scenes. The shifted control moved the same feature to different sites.

| Output multiplier | Calibrated score | Nominal score | Broad | Context-dependent | Localized |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original RAW | 51.52 | 47.46 | 72.12 | 60.19 | 22.24 |
| Fitted constant | 51.60 | 48.05 | 72.33 | 60.61 | 21.86 |
| Generated magnitude | 51.12 | 47.49 | 71.82 | 60.11 | 21.42 |
| Shifted magnitude | 51.37 | 47.84 | 72.22 | 60.31 | 21.59 |

The readout fell short of the registered threshold for testing an adversarially trained version.

[Registered criteria, training-field fits, RAW receipts and calibrated scores](anima-generated-magnitude-headroom.json)

## Visible gravity reversal across twelve additional confirmation scenes

A single AI reader rated all 36 anonymous OFF, half and full triplets on the twelve confirmation scenes outside the earlier spot checks. Clear required a stream of loose objects or droplets with a visible cue that they were lifting. Suspended objects with ambiguous direction were partial. This was a secondary reading after the Studio scores were published.

| Recipe | Reader clear at full | Studio judge clear at full | Reader strengthened from half to full | Reader newly clear from half to full |
| --- | ---: | ---: | ---: | ---: |
| Shipped paired base | 10/12 | 7/12 | 9/12 | 8/12 |
| Paired width 512 | 8/12 | 7/12 | 7/12 | 7/12 |
| Original pooled gmix | 6/12 | 5/12 | 9/12 | 5/12 |

The reader placed the paired base above the wider paired critic on three full-strength scenes, below it on one, and tied them on eight. Ground jets lifting tiles and ink plumes lifting blocks were recognizable. Beads between an overhead lamp and a workbench, or ink hanging directly below a brush, often left the direction uncertain. These images measure the visible cues in still illustrations.

[Locked per-image notes, matched native readings and panel hashes](anima-gravity-confirmation-visual-audit.json)

## Critic learning rate on the mask-free caption slider

The six development settings use the same native paired objective and model, RAW weights, sixteen teacher scenes, ten Turbo steps and 448 adversarial updates. The particle rate stays at 0.03. Native optimizer groups verify the independent generator and critic rates.

| Backbones | Generator rate | Critic rate | Calibrated score | Nominal | Broad | Context-dependent | Localized |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 development | 0.0015 | 0.009 | 51.52 | 47.46 | 72.12 | 60.19 | 22.24 |
| 3 development | 0.003 | 0.009 | 50.23 | 49.04 | 73.51 | 59.90 | 17.26 |
| 3 development | 0.0015 | 0.0045 | 50.41 | 45.74 | 70.54 | 58.69 | 22.01 |
| 3 development | 0.0015 | 0.018 | 52.28 | 48.83 | 73.27 | 61.38 | 22.20 |
| 3 development | 0.003 | 0.0045 | 51.21 | 49.46 | 75.48 | 61.55 | 16.59 |
| 3 development | 0.003 | 0.018 | 51.48 | 50.76 | 75.48 | 60.78 | 18.18 |

No change to the critic learning rate passed the registered development criteria. [Registered margins, paired model receipts and per-seed results](anima-scalar-critic-timescale.json)

## The selected teachers for Gravity reversal and Stained-glass sunlight

One AI reader inspected all 64 native images individually, with the training role and paired scene concealed. The reader used the same visible-effect rubrics as the later dial readings. The two slider outcomes were already known when this retrospective input check was designed.

| Studio effect | Clear positive teachers | Partial positive teachers | Clear neutral images | Pairs showing a stronger effect in the positive |
| --- | ---: | ---: | ---: | ---: |
| Gravity reversal | 12/16 | 4/16 | 0/16 | 16/16 |
| Stained-glass sunlight | 9/16 | 7/16 | 0/16 | 16/16 |

For Gravity, the four partial positives showed suspended objects with an ambiguous direction of travel. For Sunlight, several partial positives had colored glass or an ordinary pale beam with little jewel-colored projection on a receiving surface. Both teacher sets separated positive from neutral; the examples differed in how explicitly they taught the requested transition.

[Blinded source readings, matched teacher pairs and native image hashes](anima-gravity-sunlight-teacher-reading.json)

## Portability of the grid-free sliders at the Studio training exposure

Five frozen miniature Cosmos transformers and five conditional U-Nets received the same underlying scenes. Each supplied its own teacher fields. Each fit trained on 16 scenes and 320 field rows for 448 stock updates. Calibration and held-out measurements used the ten-step Turbo trajectory.

| Family | Recipe | Calibrated score | Nominal score | Broad | Context-dependent | Localized | Wins over paired base |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cosmos DiT | Shipped paired base | 39.91 | 34.86 | 52.01 | 47.77 | 19.95 | — |
| Cosmos DiT | Grid-free, 2× G | 49.44 | 44.77 | 67.63 | 58.61 | 22.09 | 5/5 |
| Cosmos DiT | Grid-free, 4× G | 48.57 | 46.12 | 69.44 | 60.05 | 16.22 | 5/5 |
| Conditional U-Net | Shipped paired base | 42.24 | 34.82 | 57.20 | 49.36 | 20.17 | — |
| Conditional U-Net | Grid-free, 2× G | 52.55 | 50.35 | 73.66 | 61.22 | 22.78 | 5/5 |
| Conditional U-Net | Grid-free, 4× G | 55.52 | 54.23 | 79.42 | 65.23 | 21.89 | 5/5 |

The rate comparison pairs the same neutral scenes and frozen model weights within each family.
The 4× rate scored -0.88 points relative to 2× on Cosmos and won on 3/5 backbones.
The 4× rate scored +2.96 points relative to 2× on U-Net and won on 4/5 backbones.

[Registered criteria, native RAW receipts and per-model measurements](anima-ten-step-backbone-portability.json)

## Choosing the scalar rate from sixteen training scenes

The existing rule chooses 2× when the edit occupies less than half the effective area of the neutral response and 4× otherwise. Its input was the 320 paired training fields for each task. The threshold was fixed in a prior trial. This additional comparison was proposed after the ten-step Cosmos results were available.

| Frozen model | Rate policy | Broad | Context-dependent | Localized | Mean | Unit dial |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Cosmos | Shipped paired base | 52.01 | 47.77 | 19.95 | 39.91 | 34.86 |
| Cosmos | Fixed 2× | 67.63 | 58.61 | 22.09 | 49.44 | 44.77 |
| Cosmos | Fixed 4× | 69.44 | 60.05 | 16.22 | 48.57 | 46.12 |
| Cosmos | Chosen from training | 69.44 | 60.05 | 22.09 | 50.52 | 46.24 |
| Conditional U-Net | Shipped paired base | 57.20 | 49.36 | 20.17 | 42.24 | 34.82 |
| Conditional U-Net | Fixed 2× | 73.66 | 61.22 | 22.78 | 52.55 | 50.35 |
| Conditional U-Net | Fixed 4× | 79.42 | 65.23 | 21.89 | 55.52 | 54.23 |
| Conditional U-Net | Chosen from training | 79.42 | 65.23 | 22.78 | 55.81 | 54.15 |

On Cosmos the training rule gained +1.08 points versus fixed 2× (3/5 backbone wins) and +1.96 versus fixed 4× (5/5). On Conditional U-Net the training rule gained +3.26 points versus fixed 2× (5/5 backbone wins) and +0.30 versus fixed 4× (5/5).

[Training-field assignments, selected RAWs and measured comparisons](anima-ten-step-training-field-rate.json)

## Two caption edit directions with one field gain

The new generator added 128 trainable values to the grid-free 2× recipe. A neutral caption could change the blend of two shared directions before the frozen network predicted the effect. A control used the same learned architecture but selected the second direction's mixture from an unrelated neutral caption. Each fit still used one scalar gain over the full output field and the same 448 adversarial updates on 16 teacher trajectories.

| Stage | Recipe | Calibrated score | Unit dial | Broad | Context-dependent | Localized |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Development | Original fixed 2× | 51.52 | 47.46 | 72.12 | 60.19 | 22.24 |
| Development | Original fixed 4× | 50.23 | 49.04 | 73.51 | 59.90 | 17.26 |
| Development | Two directions, own caption | 50.48 | 46.03 | 70.10 | 59.80 | 21.55 |
| Development | Two directions, unrelated caption | 51.38 | 47.14 | 71.65 | 60.46 | 22.05 |

The second direction fell short of the registered development threshold.

[Registered comparisons, native weight identities and per-model scores](anima-two-caption-directions.json)

## Stained-glass irises on real Anima

Studio fitted both arms for 448 stock updates on the same teachers and target fields. The frozen evaluation includes 8 ranking scenes and 16 confirmation scenes. Each arm selected its strength on separate search scenes. The table reports the change in the requested iris effect from OFF, in points.

| Strength | Base gain | Challenger gain | Challenger wins / measured pairs | Ranking difference | Confirmation difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 1.96 | 1.08 | 7/24 | -1.63 | -0.50 |
| 1.0 | 3.88 | 2.12 | 8/24 | -2.38 | -1.44 |
| Half of selected | 4.21 | 1.08 | 4/24 | -1.75 | -3.81 |
| Selected | 33.54 | 2.12 | 1/24 | -34.12 | -30.06 |

The base selected strength 1.906. The challenger selected 1.000. Its paired change at selected strength was -31.42 points on this slider. [Individual readings and run receipts](anima-real-response-noise-iris.json)
The base took 241.5 minutes from the initial to the final RAW checkpoint on GPU 1. Studio packaging status was completed.
The challenger took 76.9 minutes from the initial to the final RAW checkpoint on GPU 0. Studio packaging status was completed.

## Where the slider dial changes the effect

Each method uses the exact same adversarially trained 2× weights and two frozen model evaluations. The original dial scales the caption edit. The output dial scales the resulting velocity change. The split dial applies the square root of the strength in both places. The nominal full-strength trajectory was identical for all three. Each method selected its strength on separate calibration scenes.

| Panel | Dial placement | Calibrated score | Nominal score | Nominal halfway | Nominal full |
| --- | --- | ---: | ---: | ---: | ---: |
| Development, Cosmos | Caption | 51.52 | 47.46 | 47.02 | 47.68 |
| Development, Cosmos | Split | 51.43 | 47.31 | 46.57 | 47.68 |
| Development, Cosmos | Output | 51.23 | 47.06 | 45.84 | 47.68 |

The output dial fell short of the development threshold.

[Original RAW receipts, strength curves and half/full held-out scores](anima-grid-free-dial-placement.json)

## Reference subtraction in the grid-free quadratic critic

The strict paired critic scores a candidate with its clean neutral, scores its target with that same neutral and subtracts the two. Both passes use identical normalized weights. A crossed control removes the subtraction and another retains subtraction with the original teacher-edit context. All three variants use the same 2× generator and 448 stock ParticleGAN updates.

| Stage | Recipe | Calibrated score | Unit dial | Broad | Context-dependent | Localized |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Development | Original fixed 2× | 51.52 | 47.46 | 72.12 | 60.19 | 22.24 |
| Development | Original fixed 4× | 50.23 | 49.04 | 73.51 | 59.90 | 17.26 |
| Development | Teacher-edit context with subtraction | 51.19 | 47.79 | 71.39 | 59.97 | 22.22 |
| Development | Neutral context, direct score | 42.79 | 37.67 | 57.53 | 50.58 | 20.27 |
| Development | Neutral context with reference subtraction | 42.61 | 38.04 | 57.21 | 50.38 | 20.25 |

The shared neutral-conditioned pair score fell short of the registered development threshold.

[Registered comparisons, native weight identities and per-model scores](anima-relativistic-quadratic.json)

## Relative size of the two learned caption edits

The portable generator adds a directly learned caption displacement to the output of its constant-query particle branch. These fits changed the branch alpha from its original 8 to 2 or 32. Both terms participated in every trained slider. An initial direct-only pilot disconnected the particle bank and the stock trainer rejected it before the first update.

| Panel | Recipe | Calibrated score | Nominal score | Routed / direct norm |
| --- | --- | ---: | ---: | ---: |
| Development, Cosmos | Original 2×, alpha 8 | 51.52 | 47.46 | 3.93 |
| Development, Cosmos | Original 4×, alpha 8 | 50.23 | 49.04 | 4.58 |
| Development, Cosmos | 2×, alpha 2 | 47.59 | 41.48 | 1.82 |
| Development, Cosmos | 2×, alpha 32 | 50.79 | 49.63 | 8.81 |

Neither scale reached the development threshold.

[Registered scores, paired weights and measured component norms](anima-caption-routed-scale.json)

## The native Bad Intent catalog slider across three real Anima recipes

These jobs used the same sixteen selected teacher pairs, 320 field rows and 448 adversarial updates. In a blinded reading, the intended uncanny effect appeared clearly in 15 positive teachers and partly in one. All sixteen neutral partners read as ordinary portraits. The native catalog supplied three ranking and three confirmation scenes, all at the same image seed.

| Recipe | Calibrated gain | Ranking | Confirmation | Nominal gain | Judge newly clear | Reader newly clear | Reader stronger from half to full | Fit hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shipped paired base | +68.33 | +68.00 | +68.67 | +32.33 | 5/6 | 6/6 | 2/6 | 3.28 |
| Original pooled Gmix | +56.67 | +61.33 | +52.00 | +43.83 | 1/6 | 6/6 | 3/6 | 2.81 |
| Paired width 512 | +66.00 | +69.67 | +62.33 | +26.00 | 4/6 | 6/6 | 0/6 | 3.51 |

| First minus second | Calibrated gain difference | Adjusted scene interval | Half-to-full difference |
| --- | ---: | ---: | ---: |
| Shipped paired base minus Original pooled Gmix | +11.67 | +9.00 to +14.83 | -6.67 |
| Shipped paired base minus Paired width 512 | +2.33 | -6.00 to +12.00 | +8.67 |
| Original pooled Gmix minus Paired width 512 | -9.33 | -16.17 to -1.83 | +15.33 |

Each paired interval resamples the three scenes within each panel. With six prompts in total, this comparison offers limited evidence about new scenes or other training seeds. The visual ratings came from one AI reader who saw anonymous OFF, half and full triplets before opening the recipe key.

[Native receipts, all 18 matched triplets, per-dose ratings, and the blinded teacher audit](anima-bad-intent-three-recipes.json)

## Repeating the ten-step finalists with Studio's fit seed

Studio initializes every compared trainer with seed 1. The model-specific toy fits used each frozen model's own seed. Both settings below use the same models, sixteen teacher scenes, calibration scenes, held-out scenes and 448-update stock training budget. Each family contains five frozen networks. The seed changes adapter initialization, sampling and training noise together.

| Frozen model | Fit seed | Recipe | Calibrated score | Unit dial | Wins over paired base |
| --- | --- | --- | ---: | ---: | ---: |
| Cosmos | Per model | Shipped paired base | 39.91 | 34.86 | — |
| Cosmos | Per model | Grid-free 2× | 49.44 | 44.77 | 5/5 |
| Cosmos | Per model | Grid-free 4× | 48.57 | 46.12 | 5/5 |
| Cosmos | Studio seed 1 | Shipped paired base | 40.15 | 34.73 | — |
| Cosmos | Studio seed 1 | Grid-free 2× | 49.22 | 44.24 | 5/5 |
| Cosmos | Studio seed 1 | Grid-free 4× | 49.40 | 46.80 | 5/5 |
| Conditional U-Net | Per model | Shipped paired base | 42.24 | 34.82 | — |
| Conditional U-Net | Per model | Grid-free 2× | 52.55 | 50.35 | 5/5 |
| Conditional U-Net | Per model | Grid-free 4× | 55.52 | 54.23 | 5/5 |
| Conditional U-Net | Studio seed 1 | Shipped paired base | 42.12 | 34.98 | — |
| Conditional U-Net | Studio seed 1 | Grid-free 2× | 52.47 | 49.92 | 5/5 |
| Conditional U-Net | Studio seed 1 | Grid-free 4× | 55.15 | 53.42 | 5/5 |

Rates meeting the paired qualification under both seed settings in both model families were 2×, 4×.

[Matched native receipts, registered criteria and all per-backbone scores](anima-ten-step-studio-fit-seed.json)

## Learning which neutral caption tokens carry the effect

A shared key with 16 trainable values lets the generator scale each caption token’s edit from its own neutral content. The control computes the same weights using unrelated neutral captions. The original caption gate, particle branch, two frozen forwards and single output gain are shared. All methods train adversarially at the Studio fit seed on the same 16 teacher trajectories.

| Panel | Generator | New layout mean | New layouts at unit strength | Variable token | Original three effects |
| --- | --- | ---: | ---: | ---: | ---: |
| Development, Cosmos | Fixed 2× | 67.06 | 62.47 | 48.29 | 48.00 |
| Development, Cosmos | Fixed 4× | 64.51 | 61.87 | 36.94 | 49.85 |
| Development, Cosmos | Own-caption token weights | 66.59 | 60.80 | 49.86 | 47.53 |
| Development, Cosmos | Unrelated-caption token weights | 65.70 | 59.62 | 47.61 | 47.72 |

Own-caption token weights fell short of the registered development threshold.

[Fit receipts, neutral-only conditioner identities and held-out results](anima-content-dependent-token-weights.json)

## Prismatic motion echoes before held-out scoring

The registered training-field rule chose the 2× generator. Relative effective support was 0.209 across 320 paired velocity fields, with a fixed cutoff of 0.5. The selection used the training trajectories. Both rates remain scheduled for the native comparison. The shipped and 2× initial checkpoints point to the same base model and teacher inputs.

One AI reader graded every selected positive teacher and neutral image in random order before seeing the pairing or role.

| Teacher images | Clear requested effect | Partial | Absent | Unreadable |
| --- | ---: | ---: | ---: | ---: |
| Positive | 5 | 11 | 0 | 0 |
| Neutral | 0 | 0 | 16 | 0 |

The positive showed a stronger effect in 16/16 readable pairs. The attached record includes the rubric and one note per image. The visual review is an input-quality measurement; the native ranking and confirmation prompts are scored separately.

[Training-field choice, blind observations and native starting weights](anima-prismatic-motion-echoes-teacher-choice.json)

## Moving the teacher’s edit within the caption

The original broad-effect teacher changed the first token. These three additional experiments preserved each neutral caption and semantic edit magnitude. The edit moved to the last token, moved to a token chosen from its neutral content, or spread across all four tokens. All three effects covered the full image. Every fit used the same 16-scene exposure, 448 updates and Studio seed 1. The new mean gives each of the three layouts equal weight.

| Frozen model | Recipe | Original first token | Last token | Content-selected token | Spread over four | New mean | Nominal | Wins over base |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cosmos | Shipped paired base | 52.65 | 49.72 | 51.09 | 85.88 | 62.23 | 58.10 | — |
| Cosmos | Grid-free 2× | 67.01 | 69.98 | 49.65 | 84.50 | 68.04 | 64.30 | 5/5 |
| Cosmos | Grid-free 4× | 71.15 | 72.53 | 39.46 | 83.64 | 65.21 | 63.13 | 4/5 |
| U-Net | Shipped paired base | 57.42 | 54.22 | 56.89 | 69.27 | 60.13 | 50.64 | — |
| U-Net | Grid-free 2× | 73.64 | 74.38 | 66.69 | 82.71 | 74.60 | 72.65 | 5/5 |
| U-Net | Grid-free 4× | 79.36 | 80.34 | 66.73 | 84.88 | 77.32 | 75.82 | 5/5 |

Neither rate met the full two-family criterion on the new layouts.

[Registered criteria, exposure checks and per-backbone held-out scores](anima-caption-layout-transfer.json)

## Learning rates when the teacher cue moves between caption tokens

Five new model and data seeds in each of two backbone families received both teacher effects and all three trainers. Both effects put the same length semantic edit into exactly one caption token. One always edits the last token. The other selects the token from its neutral content. Every model used Studio’s seed 1 for training. Each of the 60 fits had 16 teacher trajectories and 448 adversarial updates.

| Family | Recipe | Fixed token | Moving token | Fixed at nominal | Moving at nominal |
| --- | --- | ---: | ---: | ---: | ---: |
| Cosmos | Shipped paired base | 46.09 | 48.98 | 35.85 | 39.83 |
| Cosmos | Grid-free 2× | 74.08 | 45.67 | 68.91 | 39.25 |
| Cosmos | Grid-free 4× | 76.26 | 40.82 | 73.08 | 37.50 |
| U-Net | Shipped paired base | 58.34 | 60.69 | 48.02 | 49.67 |
| U-Net | Grid-free 2× | 73.66 | 68.24 | 72.72 | 66.77 |
| U-Net | Grid-free 4× | 80.29 | 68.02 | 77.08 | 66.21 |

| Change in the 4× advantage when the cue moves | Calibrated difference | Negative on models | Nominal difference |
| --- | ---: | ---: | ---: |
| Cosmos | -7.03 | 5/5 | -5.92 |
| U-Net | -6.86 | 5/5 | -4.93 |

The registered interaction replicated in both model families.

[Native fit records, per-model interactions and comparisons to the shipped base](anima-independent-caption-location-rates.json)

## Can image-field coverage choose a rate when the wording moves?

The rule used the neutral and positive velocity fields from the 16 exposed training scenes to choose a rate. The synthetic effects cover the whole image and vary where the semantic edit enters the caption. Assignments were reconstructed without calibration or held-out inputs. Every selection was checked against the original model, input and teacher fingerprints.

| Models | Backbone | Teacher token | Chose 2× / 4× | Shipped base | Fixed 2× | Fixed 4× | Training-field choice |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original models | Cosmos | caption-last | 2 / 3 | 49.72 | 69.98 | 72.53 | 72.27 |
| Original models | Cosmos | caption-salient | 2 / 3 | 51.09 | 49.65 | 39.46 | 43.64 |
| Original models | Cosmos | caption-spread | 0 / 5 | 85.88 | 84.50 | 83.64 | 83.64 |
| Original models | U-Net | caption-last | 0 / 5 | 54.22 | 74.38 | 80.34 | 80.34 |
| Original models | U-Net | caption-salient | 0 / 5 | 56.89 | 66.69 | 66.73 | 66.73 |
| Original models | U-Net | caption-spread | 0 / 5 | 69.27 | 82.71 | 84.88 | 84.88 |
| Fresh models | Cosmos | caption-last | 0 / 5 | 46.09 | 74.08 | 76.26 | 76.26 |
| Fresh models | Cosmos | caption-salient | 0 / 5 | 48.98 | 45.67 | 40.82 | 40.82 |
| Fresh models | U-Net | caption-last | 0 / 5 | 58.34 | 73.66 | 80.29 | 80.29 |
| Fresh models | U-Net | caption-salient | 0 / 5 | 60.69 | 68.24 | 68.02 | 68.02 |

The fresh models use new weights and new training and held-out scenes. The original field rule and threshold were fixed before both caption-layout studies. The follow-up analysis was specified while they were underway.

[Training-only choices, selected RAWs and input fingerprints](anima-caption-layout-rate-policy.json)

## When the teacher changes the field directly

Here the positive teacher receives the same neutral caption. It either adds a fixed bias at every location in the first velocity channel or blends the second velocity channel into the first. On the training scenes each operator was scaled to match the original broad caption edit’s endpoint RMS within 2.5%. Every arm saw the same 16 positive and neutral trajectories, used the same 448-update budget and fit seed, and selected a strength on separate calibration scenes.

| Backbone | Teacher | Method | Held-out score | Nominal score | Gain over shipped | Paired model wins |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Cosmos | Broad caption edit | Shipped paired base | 52.65 | 46.01 | — | — |
| Cosmos | Broad caption edit | Grid-free 2× | 67.01 | 60.56 | +14.36 | 5/5 |
| Cosmos | Broad caption edit | Grid-free 4× | 71.15 | 66.02 | +18.50 | 5/5 |
| Cosmos | Velocity bias | Shipped paired base | 61.03 | 61.03 | — | — |
| Cosmos | Velocity bias | Grid-free 2× | 59.61 | 59.61 | -1.41 | 1/5 |
| Cosmos | Velocity bias | Grid-free 4× | 59.60 | 59.60 | -1.42 | 1/5 |
| Cosmos | Velocity channel mix | Shipped paired base | 15.37 | 6.35 | — | — |
| Cosmos | Velocity channel mix | Grid-free 2× | 10.86 | 9.60 | -4.50 | 0/5 |
| Cosmos | Velocity channel mix | Grid-free 4× | 21.79 | 19.30 | +6.42 | 4/5 |
| Conditional U-Net | Broad caption edit | Shipped paired base | 57.42 | 46.76 | — | — |
| Conditional U-Net | Broad caption edit | Grid-free 2× | 73.64 | 70.69 | +16.22 | 5/5 |
| Conditional U-Net | Broad caption edit | Grid-free 4× | 79.36 | 76.06 | +21.94 | 5/5 |
| Conditional U-Net | Velocity bias | Shipped paired base | 46.37 | 43.81 | — | — |
| Conditional U-Net | Velocity bias | Grid-free 2× | 44.15 | 40.53 | -2.21 | 1/5 |
| Conditional U-Net | Velocity bias | Grid-free 4× | 43.99 | 41.09 | -2.38 | 2/5 |
| Conditional U-Net | Velocity channel mix | Shipped paired base | 8.94 | 9.13 | — | — |
| Conditional U-Net | Velocity channel mix | Grid-free 2× | 9.44 | 8.63 | +0.50 | 4/5 |
| Conditional U-Net | Velocity channel mix | Grid-free 4× | 9.19 | 8.32 | +0.25 | 4/5 |

Neither rate beat the shipped base by the registered criterion on both direct-field effects in both network families.

[Teacher definitions, training magnitudes, native RAWs and individual measurements](anima-off-caption-field-teachers.json)

## Learning a shared correction to the neutral velocity

The 2× generator gained a zero-initialized affine map with 72 parameters on the frozen model’s eight output channels. One arm applies it at each location. A parameter-matched control applies the same kind of map to the scene-average velocity. Both add their correction at the requested dose. Every fit used 16 teacher trajectories and 448 stock updates.

| Generator | Broad | Context | Quadrant | Moving token | Earlier mean | Velocity bias | Velocity mix | Direct-field mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shipped base | 50.16 | 45.67 | 19.44 | 49.30 | 41.14 | 61.80 | 15.14 | 38.47 |
| Grid-free 2× | 65.03 | 57.10 | 21.88 | 48.29 | 48.07 | 60.97 | 9.47 | 35.22 |
| Grid-free 4× | 71.62 | 60.02 | 17.90 | 36.94 | 46.62 | 60.70 | 23.42 | 42.06 |
| Neutral field, per location | 62.73 | 48.99 | 15.22 | 37.48 | 41.11 | 90.08 | 86.22 | 88.15 |
| Neutral field, pooled | 57.35 | 45.31 | 17.08 | 39.11 | 39.71 | 85.23 | 8.88 | 47.06 |

The per-location arm changed the mean of the four pre-existing tasks by -6.97 points versus fixed 2×, with 0/3 paired model wins and -3.02 at nominal strength. The direct-field mean changed by +52.93. On velocity mixing the per-location arm differed from pooling by +77.34.

The candidate missed the registered development threshold.

The two direct-field operators fit within this affine map by construction. The advancement rule also required improvement on the earlier caption-generated effects.

[Registered thresholds, initial parameter checks, RAWs and every per-model result](anima-neutral-field-affine.json)

## Choosing the field correction from sixteen training scenes

An affine diagnostic predicted the target change from the neutral field on eight entire training scenes at a time. Each scene was evaluated using only coefficients fitted on the opposite fold. If the predictions explained more than half of the observed edit energy, the rule selected a fresh adversarial slider with the extra affine head. It otherwise selected the original 2× caption recipe. The diagnostic coefficients were discarded before training.

| Models | Backbone | Policy | Six-task mean | Four earlier caption tasks | Nominal |
| --- | --- | --- | ---: | ---: | ---: |
| Development | Cosmos | Shipped paired base | 40.25 | 41.14 | 34.08 |
| Development | Cosmos | Grid-free 2× | 43.79 | 48.07 | 40.07 |
| Development | Cosmos | Grid-free 4× | 45.10 | 46.62 | 42.91 |
| Development | Cosmos | Always add the field head | 56.79 | 41.11 | 55.80 |
| Development | Cosmos | Training-field choice | 61.25 | 47.79 | 57.63 |
| Independent | Cosmos | Shipped paired base | 42.92 | 45.50 | 39.10 |
| Independent | Cosmos | Grid-free 2× | 45.88 | 51.20 | 42.41 |
| Independent | Cosmos | Grid-free 4× | 44.46 | 47.36 | 42.39 |
| Independent | Cosmos | Always add the field head | 57.15 | 40.18 | 56.26 |
| Independent | Cosmos | Training-field choice | 63.58 | 49.83 | 60.97 |
| Independent | U-Net | Shipped paired base | 39.76 | 45.81 | 34.18 |
| Independent | U-Net | Grid-free 2× | 46.28 | 56.03 | 44.10 |
| Independent | U-Net | Grid-free 4× | 47.56 | 58.04 | 45.77 |
| Independent | U-Net | Always add the field head | 65.87 | 54.54 | 64.75 |
| Independent | U-Net | Training-field choice | 66.80 | 55.94 | 65.35 |

The rule missed the registered independent comparison against both fixed architectures.

The confirmation covers two additional Cosmos models and five U-Nets on the same six synthetic tasks. Two of the tasks were constructed using direct affine edits. A result on these task types does not establish how the rule handles mixed effects or a real product slider.

[Frozen choices, fold errors, exact selected weights and paired effect scores](anima-field-predictability.json)

## Prismatic motion echoes on real Anima

Prismatic motion echoes, thin cyan and magenta afterimages trailing the moving outlines of the subject. Studio used one slider fit per recipe, a shared teacher set and shared judged scenes. All gains are percentage points over each scene’s OFF image.

| Recipe | Selected strength | Half selected gain | Selected gain | Ranking gain | Confirmation gain | GPU | Fit wall time | Studio status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Paired base | 2.09 | +5.42 | +54.50 | +63.88 | +49.81 | 1 | 2.12 h | completed |
| Single gain, 2× | 0.727 | +0.12 | +20.33 | +26.50 | +17.25 | 0 | 0.40 h | completed |
| Single gain, 4× | 1 | +4.46 | +56.75 | +64.00 | +53.12 | 0 | 0.39 h | completed |

The native fit intervals for the base and Single gain, 2× overlapped for 24.3 minutes. Timing runs from the initial RAW to the 448-update RAW.

The native fit intervals for the base and Single gain, 4× overlapped for 23.4 minutes. Timing runs from the initial RAW to the 448-update RAW.

Studio chose each dial on four separate scenes. A structural failure on any one excluded that setting. The ranking screen then needed one working scene out of eight. Confirmation needed eight out of sixteen. These counts come from Studio’s native effect and quality checks.

| Recipe | Selected dial | Structural failures at dial 1 on search scenes | Working on ranking | Working on confirmation | Studio qualification |
| --- | ---: | ---: | ---: | ---: | --- |
| Paired base | 2.094 | 0/4 | 7/8 | 9/16 | unmeasured |
| Single gain, 2× | 0.727 | 1/4 | 2/8 | 2/16 | failed |
| Single gain, 4× | 1.000 | 0/4 | 2/8 | 4/16 | failed |

The judge defines a score of 0.75 as a clear visible effect. Each reading below uses the calibrated strength.

| Recipe | Became clear from OFF | Effect increased from half to full | Mean half-to-full gain |
| --- | ---: | ---: | ---: |
| Paired base | 10/24 | 20/24 | +49.08 |
| Single gain, 2× | 2/24 | 21/24 | +20.21 |
| Single gain, 4× | 13/24 | 24/24 | +52.29 |

The paired difference below compares how much additional effect the upper half of each dial produced. Positive values favor the first recipe.

| First recipe minus second | Calibrated difference | Adjusted paired interval | Nominal difference |
| --- | ---: | --- | ---: |
| Paired base minus Single gain, 2× | +28.88 | +14.21 to +43.12 | -45.50 |
| Paired base minus Single gain, 4× | -3.21 | -19.62 to +11.83 | -49.79 |
| Single gain, 2× minus Single gain, 4× | -32.08 | -48.08 to -14.67 | -4.29 |

The training-only rule selected 2× from 320/320 paired training fields (relative support 0.209). Its score comes from that same Studio fit.
Against Single gain, 4×, the selected rate’s calibrated gain difference was -36.42 points overall and -35.88 on confirmation.
Against Paired base, the selected rate’s calibrated gain difference was -34.17 points overall and -32.56 on confirmation.

Single gain, 4× led on this slider. Its margin remains sensitive to which held-out scenes are included. [Full paired measurements, scene sensitivity and native training receipts](anima-real-prismatic-scalar-rate-comparison.json)

## Prismatic motion echoes in the selected teachers and held-out images

A single AI reader scored all 32 teacher images in random order before learning their roles. Of 16 positive examples, 5 showed the requested effect clearly and 11 partly. The effect was absent in 16 of the 16 neutral examples. The positive received a higher grade in 16/16 pairs.

The same reader had already seen aggregate Studio scores for the two challengers. The 48 triplets were randomized, with each triplet’s recipe and individual judge scores hidden until the readings were locked. Each row uses the same sixteen prompts and native OFF images. The midpoint is half of the strength selected on separate search prompts.

| Studio recipe | Full clear | Newly clear from OFF | Stronger from half to full | Weaker from half to full | Unreadable at full | Studio newly clear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shipped paired base | 1/16 | 1/16 | 14/16 | 0/16 | 0/16 | 6/16 |
| Grid-free 2× | 0/16 | 0/16 | 8/16 | 0/16 | 0/16 | 1/16 |
| Grid-free 4× | 3/16 | 3/16 | 16/16 | 0/16 | 0/16 | 8/16 |

The columns distinguish a visible effect at the endpoint from an effect that gets stronger over the upper half of the dial. The full native ranking and confirmation panel scores retain their registered role in the two-slider decision.

[Blinded notes, image identities, paired comparisons and native weight receipts](anima-prismatic-motion-echoes-blind-effect-reading.json)

## Moonprint cyanotype before held-out scoring

The registered training-field rule chose the 2× generator. Relative effective support was 0.358 across 320 paired velocity fields, with a fixed cutoff of 0.5. The selection used the training trajectories. Both rates remain scheduled for the native comparison. The shipped and 2× initial checkpoints point to the same base model and teacher inputs.

One AI reader graded every selected positive teacher and neutral image in random order before seeing the pairing or role.

| Teacher images | Clear requested effect | Partial | Absent | Unreadable |
| --- | ---: | ---: | ---: | ---: |
| Positive | 7 | 9 | 0 | 0 |
| Neutral | 0 | 0 | 16 | 0 |

The positive showed a stronger effect in 16/16 readable pairs. The attached record includes the rubric and one note per image. The visual review is an input-quality measurement; the native ranking and confirmation prompts are scored separately.

[Training-field choice, blind observations and native starting weights](anima-moonprint-cyanotype-teacher-choice.json)

## What partial demonstrations do to the portable slider ranking

In the real Prismatic input audit, 5 of 16 teachers clearly demonstrated the requested effect, and the remaining 11 showed only part of it. The toy preserved five full training examples across all four scene families. The remaining eleven conveyed either half the intended caption change or a change of the same size rotated to a cosine of 0.5 with the intended direction. These magnitudes are experimental choices. All calibration and held-out targets retained the full intended effect.

| Backbone | Effect | Training teachers | Shipped base | Grid-free 2× | Grid-free 4× | 4× minus 2× | Change in gap from all full | Models with positive change |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cosmos | constant | 16 full | 52.65 | 67.01 | 71.15 | +4.15 | — | — |
| Cosmos | constant | 5 full + 11 weak | 51.50 | 67.92 | 66.72 | -1.20 | -5.34 | 1/5 |
| Cosmos | constant | 5 full + 11 weak, rotated | 38.82 | 41.73 | 40.34 | -1.39 | -5.54 | 0/5 |
| Cosmos | quadrant | 16 full | 19.99 | 22.26 | 17.23 | -5.03 | — | — |
| Cosmos | quadrant | 5 full + 11 weak | 20.13 | 21.15 | 16.94 | -4.21 | +0.82 | 5/5 |
| Cosmos | quadrant | 5 full + 11 weak, rotated | 18.01 | 14.85 | 12.48 | -2.37 | +2.66 | 5/5 |
| U-Net | constant | 16 full | 57.42 | 73.64 | 79.36 | +5.72 | — | — |
| U-Net | constant | 5 full + 11 weak | 57.44 | 73.78 | 76.06 | +2.28 | -3.43 | 0/5 |
| U-Net | constant | 5 full + 11 weak, rotated | 50.15 | 62.21 | 59.69 | -2.52 | -8.24 | 0/5 |
| U-Net | quadrant | 16 full | 20.26 | 22.73 | 21.84 | -0.89 | — | — |
| U-Net | quadrant | 5 full + 11 weak | 20.25 | 22.51 | 21.40 | -1.11 | -0.22 | 1/5 |
| U-Net | quadrant | 5 full + 11 weak, rotated | 19.44 | 21.12 | 18.94 | -2.19 | -1.30 | 0/5 |

Neither mixture produced the registered shift toward 4× on the localized task across both families.
Neither mixture produced the registered reversal of the localized rate ranking across both families.

[Registered design, exact complete and altered shard identities, all RAWs, nominal and calibrated results](anima-partial-training-teachers.json)

## A slider target with both a caption edit and a direct field edit

Each simulated target combined an edit to the neutral caption with a direct change to the neutral velocity channels. The two components were first matched in RMS on sixteen neutral training trajectories. The direct edit then received 25% or 75% of the mixture weight. All model fitting and held-out scoring used the ten-step Studio exposure and 448 stock updates. The training-only rule deciding whether to fit the affine head was frozen in the previous study.

| Backbone | Recipe | 25% direct | 75% direct | Mean | Nominal |
| --- | --- | ---: | ---: | ---: | ---: |
| Cosmos | Shipped base | 47.85 | 17.65 | 32.75 | 24.91 |
| Cosmos | Grid-free 2× | 64.99 | 16.14 | 40.57 | 36.70 |
| Cosmos | Grid-free 4× | 65.82 | 24.62 | 45.22 | 42.02 |
| Cosmos | Always add field head | 70.73 | 83.06 | 76.89 | 75.79 |
| Cosmos | Training-field choice | 65.65 | 83.06 | 74.35 | 71.78 |
| U-Net | Shipped base | 60.08 | 20.32 | 40.20 | 34.42 |
| U-Net | Grid-free 2× | 69.30 | 24.45 | 46.88 | 43.72 |
| U-Net | Grid-free 4× | 72.36 | 21.08 | 46.72 | 43.24 |
| U-Net | Always add field head | 74.43 | 82.94 | 78.69 | 78.06 |
| U-Net | Training-field choice | 69.30 | 82.94 | 76.12 | 74.66 |

For Cosmos the rule chose the affine head on 1/5 models at 25% and 5/5 at 75%. For U-Net the rule chose the affine head on 0/5 models at 25% and 5/5 at 75%.

The frozen selector missed the registered cross-family criterion on these mixtures.

[Training-only decisions, component energy calibration, native fit identities and paired results](anima-mixed-caption-field-teachers.json)

## Predicting which kind of slider can produce an edit

Two small regressions used exactly the same 64 velocity targets from the sixteen Studio-style training scenes. One predicted the edit from how the frozen backbone responds to small changes in its caption. The other predicted it from the neutral output channels. Each fit on eight scenes and predicted the other eight. The better predictor selected a stock training recipe, and its regression weights were discarded.

| Frozen backbone | Recipe or choice | Broad caption | Moving caption cue | Direct shear | 25% shear | 75% shear | Overall | Nominal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cosmos | Shipped base | 52.43 | 51.53 | 20.89 | 54.47 | 26.17 | 41.10 | 36.21 |
| Cosmos | Grid-free 2× | 69.60 | 50.16 | 19.13 | 67.29 | 26.19 | 46.47 | 41.09 |
| Cosmos | Grid-free 4× | 68.59 | 41.28 | 25.71 | 64.95 | 28.36 | 45.78 | 42.10 |
| Cosmos | Affine head | 62.68 | 39.80 | 87.94 | 67.99 | 82.06 | 68.09 | 66.80 |
| Cosmos | Compare both predictions | 69.60 | 43.78 | 87.94 | 67.29 | 82.06 | 70.13 | 66.58 |
| Cosmos | Earlier 50% threshold | 66.90 | 50.16 | 87.94 | 68.48 | 82.06 | 71.11 | 66.99 |
| U-Net | Shipped base | 67.78 | 65.90 | 10.69 | 64.32 | 21.85 | 46.11 | 39.79 |
| U-Net | Grid-free 2× | 76.57 | 69.99 | 10.63 | 72.38 | 23.81 | 50.68 | 47.03 |
| U-Net | Grid-free 4× | 80.40 | 69.71 | 9.47 | 73.69 | 20.88 | 50.83 | 47.58 |
| U-Net | Affine head | 76.19 | 67.64 | 88.09 | 77.21 | 85.98 | 79.02 | 77.37 |
| U-Net | Compare both predictions | 76.57 | 69.99 | 88.09 | 72.38 | 85.98 | 78.60 | 76.51 |
| U-Net | Earlier 50% threshold | 76.57 | 69.99 | 88.09 | 75.37 | 85.98 | 79.20 | 77.65 |

The selector fell short of the registered comparison across the two families. Each family included three independently seeded models. All five tasks received equal weight.

[Frozen training decisions, per-model results and native fit receipts](anima-caption-field-prediction-choice.json)

## Do sliders that learn linear velocity edits also learn curved ones?

Both new teachers change velocity channel zero with the same rule at every position. One gradually saturates as channel one moves away from its mean. The other responds equally to deviations on either side of that mean. The centering and scale come from the sixteen neutral training trajectories. The target magnitude matches the original caption task on training scenes. These are synthetic velocity fields.

| Backbone | Recipe or training-only choice | Signed curve | Magnitude curve | Signed nominal | Magnitude nominal |
| --- | --- | ---: | ---: | ---: | ---: |
| Cosmos | Shipped base | 8.36 | 2.64 | 5.55 | 1.88 |
| Cosmos | Grid-free 2× | 10.14 | 3.05 | 8.11 | 2.64 |
| Cosmos | Grid-free 4× | 21.57 | 3.01 | 19.09 | 3.08 |
| Cosmos | Affine head | 61.22 | 3.27 | 61.22 | 3.01 |
| Cosmos | Compare predictions | 61.22 | 3.28 | 61.22 | 2.91 |
| Cosmos | Earlier 50% rule | 61.22 | 3.05 | 61.22 | 2.64 |
| U-Net | Shipped base | 3.36 | 2.20 | 2.46 | 1.78 |
| U-Net | Grid-free 2× | 4.95 | 2.57 | 3.98 | 2.24 |
| U-Net | Grid-free 4× | 5.49 | 2.42 | 4.27 | 2.37 |
| U-Net | Affine head | 57.20 | 3.53 | 57.20 | 3.33 |
| U-Net | Compare predictions | 57.20 | 2.63 | 57.20 | 2.22 |
| U-Net | Earlier 50% rule | 57.20 | 2.57 | 57.20 | 2.24 |

The affine head missed the registered generalization criterion on these curved edits. Each value averages five independently seeded frozen models. Every arm used 448 stock adversarial updates.

[Teacher moments, pilot reproduction, choices and native fits](anima-curved-velocity-fields.json)

## How much each of four search prompts influenced the choice of dial strength

Studio selected a dial on four search prompts before scoring the separate ranking and confirmation prompts. We removed each search prompt in turn and repeated the choice among the strengths the app actually rendered.

| Slider | Recipe | Tested strengths | Official dial | Choices after omitting one prompt | Same choice |
| --- | --- | ---: | ---: | --- | ---: |
| Prismatic motion echoes | Shipped paired base | 18 | 2.094 | 2.117, 2.000, 2.094, 2.000 | 1/4 |
| Prismatic motion echoes | Grid-free 2× | 16 | 0.727 | 0.727, 0.938, 0.656, 0.727 | 2/4 |
| Prismatic motion echoes | Grid-free 4× | 12 | 1.000 | 0.750, 1.000, 0.750, 1.000 | 2/4 |
| Moonprint cyanotype | Shipped paired base | 20 | 1.812 | 2.094, 1.812, 1.812, 2.000 | 2/4 |
| Moonprint cyanotype | Grid-free 2× | 16 | 0.562 | 0.531, 0.594, 0.562, 0.750 | 1/4 |
| Moonprint cyanotype | Grid-free 4× | 12 | 1.000 | 1.000, 1.000, 1.250, 1.000 | 3/4 |

The app chose later probes adaptively. A new three-prompt search could visit other strengths. The published slider rankings use the original four-prompt search and the original held-out results.

[Per-prompt choices and native fit identities](anima-search-prompt-influence.json)

## Moonprint cyanotype in the selected teachers and held-out images

A single AI reader scored all 32 teacher images in random order before learning their roles. Of 16 positive examples, 7 showed the requested effect clearly and 9 partly. The effect was absent in 16 of the 16 neutral examples. The positive received a higher grade in 16/16 pairs.

The same reader separately graded all 48 confirmation triplets with each triplet’s recipe and individual judge scores hidden until the readings were locked. Each row uses the same sixteen prompts and native OFF images. The midpoint is half of the strength selected on separate search prompts. The reviewer also kept all aggregate Moonprint held-out scores hidden until locking these readings.

| Studio recipe | Full clear | Newly clear from OFF | Stronger from half to full | Weaker from half to full | Unreadable at full | Studio newly clear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shipped paired base | 10/16 | 10/16 | 12/16 | 0/16 | 0/16 | 13/16 |
| Grid-free 2× | 0/16 | 0/16 | 6/16 | 0/16 | 0/16 | 0/16 |
| Grid-free 4× | 0/16 | 0/16 | 12/16 | 0/16 | 0/16 | 0/16 |

The columns distinguish a visible effect at the endpoint from an effect that gets stronger over the upper half of the dial. The full native ranking and confirmation panel scores retain their registered role in the two-slider decision.

[Blinded notes, image identities, paired comparisons and native weight receipts](anima-moonprint-cyanotype-blind-effect-reading.json)

## Moonprint cyanotype on real Anima

Moonprint cyanotype, a full-scene photographic sun print with deep Prussian-blue shadows, pale blue midtones and paper-white highlights across the subject and background. Studio used one slider fit per recipe, a shared teacher set and shared judged scenes. All gains are percentage points over each scene’s OFF image.

| Recipe | Selected strength | Half selected gain | Selected gain | Ranking gain | Confirmation gain | GPU | Fit wall time | Studio status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Paired base | 1.81 | +15.96 | +73.08 | +70.25 | +74.50 | 1 | 2.26 h | completed |
| Single gain, 2× | 0.562 | +1.12 | +9.62 | +13.88 | +7.50 | 0 | 0.42 h | completed |
| Single gain, 4× | 1 | +6.38 | +43.92 | +45.88 | +42.94 | 0 | 0.40 h | completed |

The native fit intervals for the base and Single gain, 2× overlapped for 25.1 minutes. Timing runs from the initial RAW to the 448-update RAW.

The native fit intervals for the base and Single gain, 4× overlapped for 24.2 minutes. Timing runs from the initial RAW to the 448-update RAW.

Studio chose each dial on four separate scenes. A structural failure on any one excluded that setting. The ranking screen then needed one working scene out of eight. Confirmation needed eight out of sixteen. These counts come from Studio’s native effect and quality checks.

| Recipe | Selected dial | Structural failures at dial 1 on search scenes | Working on ranking | Working on confirmation | Studio qualification |
| --- | ---: | ---: | ---: | ---: | --- |
| Paired base | 1.812 | 0/4 | 1/8 | 4/16 | failed |
| Single gain, 2× | 0.562 | 3/4 | 1/8 | 0/16 | unmeasured |
| Single gain, 4× | 1.000 | 0/4 | 1/8 | 1/16 | failed |

The judge defines a score of 0.75 as a clear visible effect. Each reading below uses the calibrated strength.

| Recipe | Became clear from OFF | Effect increased from half to full | Mean half-to-full gain |
| --- | ---: | ---: | ---: |
| Paired base | 18/24 | 24/24 | +57.12 |
| Single gain, 2× | 0/24 | 16/24 | +8.50 |
| Single gain, 4× | 0/24 | 24/24 | +37.54 |

The paired difference below compares how much additional effect the upper half of each dial produced. Positive values favor the first recipe.

| First recipe minus second | Calibrated difference | Adjusted paired interval | Nominal difference |
| --- | ---: | --- | ---: |
| Paired base minus Single gain, 2× | +48.62 | +33.29 to +61.17 | -12.96 |
| Paired base minus Single gain, 4× | +19.58 | +10.04 to +29.25 | -20.58 |
| Single gain, 2× minus Single gain, 4× | -29.04 | -40.08 to -16.29 | -7.63 |

The training-only rule selected 2× from 320/320 paired training fields (relative support 0.358). Its score comes from that same Studio fit.
Against Single gain, 4×, the selected rate’s calibrated gain difference was -34.29 points overall and -35.44 on confirmation.
Against Paired base, the selected rate’s calibrated gain difference was -63.46 points overall and -67.00 on confirmation.

The registered comparisons leave the real-slider winner unresolved. [Full paired measurements, scene sensitivity and native training receipts](anima-real-cyanotype-scalar-rate-comparison.json)

## Choosing a default across two real Anima sliders

Keep the shipped paired base as the default. Across these two effects, no challenger met the promotion criteria.

| Policy | Prismatic gain over base | Moonprint gain over base | Average difference | Passed both sliders |
| --- | ---: | ---: | ---: | --- |
| scalar-2x | -34.17 | -63.46 | -48.81 | No |
| scalar-4x | +2.25 | -29.17 | -13.46 | No |
| training fields | -34.17 | -63.46 | -48.81 | No |

At each slider’s calibrated strength, the following counts show whether turning the dial from halfway to full strengthened the requested effect.

| Slider | Studio recipe | Became clear from OFF | Strengthened from half to full | Weakened from half to full | Mean half-to-full change |
| --- | --- | ---: | ---: | ---: | ---: |
| Prismatic motion echoes | base | 10/24 | 20/24 | 1/24 | +49.08 |
| Prismatic motion echoes | scalar-2x | 2/24 | 21/24 | 3/24 | +20.21 |
| Prismatic motion echoes | scalar-4x | 13/24 | 24/24 | 0/24 | +52.29 |
| Moonprint cyanotype | base | 18/24 | 24/24 | 0/24 | +57.12 |
| Moonprint cyanotype | scalar-2x | 0/24 | 16/24 | 2/24 | +8.50 |
| Moonprint cyanotype | scalar-4x | 0/24 | 24/24 | 0/24 | +37.54 |

The table gives the two effects equal weight. Each comparison shares the exact OFF images, teacher fields and held-out scenes within a slider. A promotion also required clear visible effects on both sliders. [Full rule, coverage and paired measurements](anima-two-slider-default.json)

## Does the cycle28 paired critic still need spectral normalization for local edits?

Two randomly initialized native backbones learned synthetic edits at eight of sixteen sites. One teacher applies a signed saturating change at the top eight initial latent values. The other applies a centered magnitude change at the bottom eight. Every teacher step preserves the other sites exactly. The trained slider sees only the ordinary latent, timestep and caption.

The 0–100 score measures how closely half and full dial strengths produce the corresponding desired changes inside the target and how much of the edit spills outside. Full strength carries twice the weight of half strength. The primary comparison uses the nominal dial on 128 held-out scenes per seed. A separate 64-scene set selects the secondary calibrated dial.

| Backbone | Effect | SN | No SN | No SN − SN | Three paired differences | 95% paired interval | Pairs ≥ −1 | Above floor |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| Cosmos | Upper signed | 3.650 | 4.928 | +1.278 | +0.789, +1.419, +1.626 | [+0.195, +2.362] | 3/3 | Yes |
| Cosmos | Lower magnitude | 1.806 | 2.739 | +0.933 | +2.203, -0.019, +0.616 | [-1.909, +3.776] | 3/3 | Yes |
| U-Net | Upper signed | 3.238 | 3.672 | +0.433 | +0.753, +0.093, +0.454 | [-0.388, +1.255] | 3/3 | Yes |
| U-Net | Lower magnitude | 1.171 | 1.366 | +0.195 | +0.031, -0.010, +0.564 | [-0.601, +0.991] | 3/3 | Yes |

24 fits finished and 0 recorded a divergence. The predeclared numerical criterion requires a mean difference of at least −1 point and at least two of three pairs within that margin in each cell, with zero divergences. 4/4 cells met the numerical margin. 4/4 cleared the sensitivity floor of more than one nominal point for at least one arm. Each interval uses the three independently seeded frozen models as its units (paired t, two degrees of freedom).

The unnormalized critic met the registered three-seed criterion for these two toy effects on both backbones. Real-model effect transfer requires a separate comparison.

The earlier paired-response toy used 3,000 updates, 256 training sequences and a different estimand. There, removing spectral normalization raised held-out paired MSE from 0.1117 to 0.3670 and lowered pair ID from 0.9360 to 0.6204. Here the two native backbones trained for 448 updates and scored low in absolute terms on local effect transitions. Only Cosmos magnitude’s 95% interval included a loss larger than one point. The independent six-model confirmation met its registered margin. [Matched paired-MSE comparison](../FORMULATION_LEADERBOARD_PAIRED.md#matched-seeds) · [Independent six-seed results](#independent-confirmation-on-cosmos-magnitude-transitions)

| Backbone | Effect | Mean calibrated score (SN / no SN) | Full projected gain (SN / no SN) | Full spill (SN / no SN) |
| --- | --- | ---: | ---: | ---: |
| Cosmos | Upper signed | 6.796 / 8.746 | 0.051 / 0.065 | 0.119 / 0.134 |
| Cosmos | Lower magnitude | 4.068 / 5.004 | 0.010 / 0.026 | 0.065 / 0.099 |
| U-Net | Upper signed | 4.040 / 4.511 | 0.030 / 0.038 | 0.139 / 0.152 |
| U-Net | Lower magnitude | 1.740 / 2.474 | 0.003 / 0.006 | 0.061 / 0.061 |

The two arms started from the same effective weights at the first encoder evaluation. The stock arm continued spectral power iteration on each encoder call. Both arms used the same cycle28 generator, width-128 paired critic, common-noise game, 0.15 noise scale, 448 updates and RAW selection. The teacher curve uses 16 exposed neutral trajectories. Global teacher magnitude is matched against the training panel of 64. Fit seeds and sampling match within pairs.

[Full-precision scores, matched deltas, gain, spill, source pins and RAW checksums](anima-cycle28-local-spectral.json) · [Registered trainer](https://github.com/HyperGAN/anima-particle-sliders/tree/3f4888bdfd8f5d08d58236c7ae0cd548ccb013e7/research/paired-transfer)

## Native checkpoint verification for the two real grid-free comparisons

The checks read the generator's exported tensors, the training checkpoint's critic matrices and spectral-normalization buffers, the live optimizer rates and the teacher field magnitudes. They bind each measured image endpoint to the final RAW. Every timing below comes from committed native updates. Within-attempt time excludes the gaps between successive worker attempts.

| Effect | Recipe | GPU | Committed attempts | Fit wall minutes | Within-attempt minutes | Within-attempt overlap with base, minutes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Prismatic motion echoes | base | 1 | 1 | 127.0 | 127.0 | — |
| Prismatic motion echoes | scalar-2x | 0 | 1 | 24.3 | 24.3 | 24.3 |
| Prismatic motion echoes | scalar-4x | 0 | 1 | 23.4 | 23.4 | 23.4 |
| Moonprint cyanotype | base | 1 | 1 | 135.6 | 135.6 | — |
| Moonprint cyanotype | scalar-2x | 0 | 1 | 25.2 | 25.2 | 25.1 |
| Moonprint cyanotype | scalar-4x | 0 | 1 | 24.2 | 24.2 | 24.2 |

The generator count includes the particle bank. Counts come from unique named parameter shapes in the native initialization record. RAW size is the on-disk size of the generator export.

| Effect | Recipe | Generator parameters | Critic parameters | Initial RAW bytes |
| --- | --- | ---: | ---: | ---: |
| Prismatic motion echoes | base | 18,932,608 | 20,865 | 76,140,848 |
| Prismatic motion echoes | scalar-2x | 224,838 | 530 | 919,080 |
| Prismatic motion echoes | scalar-4x | 224,838 | 530 | 919,080 |
| Moonprint cyanotype | base | 18,932,608 | 20,865 | 76,140,848 |
| Moonprint cyanotype | scalar-2x | 224,838 | 530 | 919,080 |
| Moonprint cyanotype | scalar-4x | 224,838 | 530 | 919,080 |

Studio scored the native slider. The ordinary LoRA is a separate export fitted from it. Relative velocity MSE measures how closely that export reproduced the native edit on four distinct calibration scenes after fitting on twelve. Lower is closer. Six artifacts per job were downloaded in full as the demo owner and checked against the native package.

| Effect | Recipe | Native slider bytes | Ordinary LoRA bytes | Ordinary LoRA relative velocity MSE |
| --- | --- | ---: | ---: | ---: |
| Prismatic motion echoes | base | 76,140,848 | 27,609,176 | 0.322 |
| Prismatic motion echoes | scalar-2x | 919,080 | 5,526,168 | 0.700 |
| Prismatic motion echoes | scalar-4x | 919,080 | 5,526,160 | 0.528 |
| Moonprint cyanotype | base | 76,140,848 | 27,609,176 | 0.152 |
| Moonprint cyanotype | scalar-2x | 919,080 | 5,526,168 | 0.633 |
| Moonprint cyanotype | scalar-4x | 919,080 | 5,526,160 | 0.423 |

Each fit shared its GPU with other work. These wall times describe the campaign under that load.

The pinned core writes a legacy 0.16.0 version string in its training checkpoint. Its loaded ParticleGAN distribution, verified source files and selected release profile identify 0.16.2. The checks retain both fields alongside the optimizer and native weights.

[Actual tensor shapes, core identity, source hashes and attempt intervals](anima-real-grid-free-native-weights.json)

## Independent confirmation on Cosmos magnitude transitions

The original four-cell screen left one interval crossing the one-point margin. Six fresh Cosmos models and scene panels tested that cell alone, with a signed comparison between ordinary and spectrally normalized critic matrices. Each arm used 448 adversarial updates and its first effective encoder weights matched its partner. The primary score measures the nominal half/full dial transition on 128 held-out scenes per new seed.

| Fresh seed | Nominal SN | Nominal no SN | Difference | Calibrated SN | Calibrated no SN |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 731137 | 1.475 | 2.131 | +0.655 | 2.782 | 2.984 |
| 732211 | 1.796 | 3.207 | +1.411 | 3.663 | 3.789 |
| 733273 | 2.546 | 3.564 | +1.018 | 4.065 | 4.342 |
| 734329 | 1.383 | 1.829 | +0.447 | 3.070 | 3.475 |
| 735389 | 1.803 | 1.688 | -0.115 | 4.468 | 4.210 |
| 736447 | 0.971 | 1.497 | +0.526 | 2.108 | 2.701 |

The registered rule requires zero divergences, an above-floor mean (>1 point for at least one arm), four of six paired differences ≥−1, and a one-sided 95% lower bound above −1. Only these six new paired models enter that decision.

The mean nominal score was 1.662 with SN and 2.319 without SN on the 0–100 scale. The paired mean difference was +0.657 (two-sided 95% interval [+0.110, +1.204]). The one-sided 95% lower bound was +0.228, and 6/6 differences met the one-point margin. The registered outcome was **confirmed**.

| Secondary measure | SN | No SN |
| --- | ---: | ---: |
| Calibrated score | 3.359 | 3.583 |
| Half-strength projected gain | 0.017 | 0.031 |
| Full-strength projected gain | 0.010 | 0.016 |
| Half-strength spill | 0.097 | 0.122 |
| Full-strength spill | 0.062 | 0.092 |

The original paired-MSE benchmark favored SN (0.1117 versus 0.3670). The local-effect studies use a different target, score, training data and budget. The production default retains spectral normalization.

[Full-precision paired scores and RAW hashes](anima-cycle28-cosmos-magnitude-confirmation.json) · [Three-seed local-effect screen](#does-the-cycle28-paired-critic-still-need-spectral-normalization-for-local-edits) · [Original paired-MSE benchmark](../FORMULATION_LEADERBOARD_PAIRED.md#matched-seeds) · [Registered confirmation](https://github.com/HyperGAN/anima-particle-sliders/blob/8e4a54b/research/paired-transfer/confirm_local_spectral.py)

The original-harness check of first-effective spectral initialization completed six 3,000-step fits. On the paired-response benchmark, the ordinary critic changed mean MSE by +0.2310 and pair ID by -0.3132. [Original held-out pair-fidelity comparison](../FORMULATION_LEADERBOARD_PAIRED.md#can-first-effective-initialization-recover-paired-response-fidelity)

## Does an even generator feature recover magnitude-only edits?

The previous affine neutral-response head learned signed saturation and gained less than one calibrated point over the scalar caption head on unsigned magnitude. Here all three arms use the same caption adapter, stock adversarial trainer and site-local affine readout. The candidate adds a zero-initialized matrix that mixes an even feature of each neutral output channel. The control adds the same number of coefficients with identical absolute feature values at every site and makes the extra feature odd. Both readouts use only the native neutral response.

Each point is a half/full effect transition measured on 128 held-out scenes after a separate 64-scene panel chooses the dial. Each row averages three fresh frozen-model seeds after 448 stock updates per fit. The half/full transition has twice as much weight on full dose. Orthogonal scene integrity contributes up to ten percent. These all-region operators do not test localization.

| Backbone | Synthetic edit | Affine | Extra odd feature | Extra even feature | Even minus odd, paired 95% interval |
|---|---|---:|---:|---:|---:|
| Cosmos DiT | Unsigned magnitude | 2.77 | 6.42 | 28.72 | +22.30 [+7.47, +37.12] |
| Cosmos DiT | Signed saturation | 60.40 | 60.91 | 61.71 | +0.80 [-3.88, +5.48] |
| Cosmos DiT | Cross-channel product | 17.64 | 20.51 | 41.00 | +20.49 [-18.98, +59.95] |
| Conditional U-Net | Unsigned magnitude | 3.44 | 6.33 | 11.87 | +5.54 [-1.10, +12.17] |
| Conditional U-Net | Signed saturation | 57.02 | 54.28 | 56.92 | +2.64 [-0.66, +5.95] |
| Conditional U-Net | Cross-channel product | 11.10 | 11.64 | 15.20 | +3.56 [-8.99, +16.10] |

For the primary magnitude edit, the split below shows how closely the requested effect tracks half and full dose and how much orthogonal scene structure is preserved. Each quantity ranges from zero to one. A nominal score uses dial 1 throughout.

| Backbone | Head | Half transition | Full transition | Full integrity | Nominal score |
|---|---|---:|---:|---:|---:|
| Cosmos DiT | Affine | 0.036 | 0.024 | 0.930 | 2.35 |
| Cosmos DiT | Odd | 0.074 | 0.060 | 0.932 | 6.15 |
| Cosmos DiT | Even | 0.294 | 0.288 | 0.923 | 28.16 |
| Conditional U-Net | Affine | 0.044 | 0.030 | 0.916 | 3.03 |
| Conditional U-Net | Odd | 0.074 | 0.059 | 0.925 | 5.74 |
| Conditional U-Net | Even | 0.130 | 0.115 | 0.927 | 11.61 |

The even head **passed** the predeclared unsigned-magnitude test, which requires at least five mean points over both controls on each backbone and positive differences on every seed. It **passed** the signed retention threshold of at most two points below the affine mean on each backbone. It **missed** the same five-point gain criterion on the held-out cross-channel product. That third teacher multiplies responses from two channels and was frozen before the pilot. Each operator was independently fitted.

54 of 54 registered confirmatory fits returned a calibrated score and reproduced their frozen zero-gain trajectories exactly. With three independent model seeds the paired t intervals are descriptive, and even three same-direction differences yield a two-sided exact sign-test p of 0.25. The native Anima and other product defaults were outside this study. The results file includes nominal-dial scores, half/full effect and integrity, registered sources, and the native RAW digest for every completed fit. [Measurements and native receipts](anima-even-neutral-generator.json) · [Registered design](https://github.com/HyperGAN/anima-particle-sliders/blob/38a3e1c049dc5137a5209b360a96602ff4c9f92f/research/paired-transfer/EVEN_NEUTRAL_HEAD.md)


## Does the unsigned generator feature replicate with another fit seed?

Twelve fresh fits repeated the smooth-even and capacity-matched odd generator heads on the same three Cosmos and three U-Net model/scene panels. The optimizer seed changed from 1 to 2. Each arm selected its dial on 64 calibration scenes and measured the effect on 128 separate scenes. Each model family needed a mean gain of at least five points and a positive gain on all three paired panels.

| Backbone | Odd | Even | Even minus odd | 95% paired t interval | Paired gains on models 795079, 796151, 797267 | Prior seed-1 gain |
|---|---:|---:|---:|---:|---|---:|
| Cosmos | 6.78 | 28.74 | +21.96 | [+7.81, +36.12] | +22.31, +16.10, +27.48 | +22.30 |
| U-Net | 6.40 | 11.97 | +5.57 | [-1.21, +12.35] | +2.43, +7.38, +6.90 | +5.54 |

| Backbone and head | Nominal score | Half-dose transition | Full-dose transition | Half-dose scene integrity | Full-dose scene integrity |
|---|---:|---:|---:|---:|---:|
| Cosmos, even | 28.48 | 0.294 | 0.288 | 0.880 | 0.921 |
| Cosmos, odd | 6.29 | 0.079 | 0.063 | 0.860 | 0.903 |
| U-Net, even | 11.61 | 0.131 | 0.116 | 0.887 | 0.928 |
| U-Net, odd | 5.77 | 0.076 | 0.059 | 0.886 | 0.925 |

The independent fit seed met the threshold on both backbones. All 12 training runs completed, and all 12 zero-strength trajectories exactly reproduced their frozen models. The uncertainty intervals describe variation across the three paired model/scene panels. The signed and cross-channel comparisons were measured only in the preceding study.

[Exact measurements and RAW digests](anima-even-neutral-generator-fit2.json) · [Registration and frozen fit sources](https://github.com/HyperGAN/anima-particle-sliders/blob/9be92596941576b3b5e84a7a7478a67d2e5c83dc/research/paired-transfer/EVEN_NEUTRAL_FIT2.md)


## Do even native-velocity features transfer to the paired cycle28 generator?

Three arms used the released cycle28 projection generator and normalized width-128 paired critic on the same fresh model and scene panels. The stock generator had no additional readout. The two other arms added 136 trainable parameters each, combining an affine channel mixture with either a smooth even or an amplitude-matched odd feature of the frozen neutral velocity. Each added head requires a second frozen-model evaluation at active slider strength. Neither head uses a segmentation mask or target at inference.

Each of 36 adversarial fits used 448 updates, sigma 0.15 and 16 training scenes. Nominal half- and full-strength transitions on 128 separate scenes determined the primary result. The independent cross-channel teacher tested retention. Separate 64-scene calibration panels supplied the secondary calibrated-dial outcome.

| Backbone | Teacher | Released | Odd | Even | Even minus odd, paired 95% interval | Even minus released, paired 95% interval |
|---|---|---:|---:|---:|---|---|
| Cosmos | Magnitude | 1.57 | 3.28 | 6.24 | +2.97 [-0.15, +6.09] | +4.68 [+0.02, +9.33] |
| Cosmos | Cross-channel product | 4.59 | 10.57 | 11.89 | +1.32 [-3.63, +6.27] | +7.30 [+1.34, +13.26] |
| U-Net | Magnitude | 1.61 | 2.77 | 3.13 | +0.36 [-0.32, +1.04] | +1.52 [+0.11, +2.93] |
| U-Net | Cross-channel product | 2.70 | 3.33 | 3.27 | -0.05 [-0.55, +0.45] | +0.57 [-0.86, +2.00] |

| Backbone | Teacher | Head | Half-dose effect | Full-dose effect | Half-dose integrity | Full-dose integrity | Calibrated score |
|---|---|---|---:|---:|---:|---:|---:|
| Cosmos | Magnitude | Released | 0.024 | 0.011 | 0.956 | 0.982 | 3.32 |
| Cosmos | Magnitude | Odd | 0.043 | 0.028 | 0.866 | 0.908 | 3.52 |
| Cosmos | Magnitude | Even | 0.073 | 0.058 | 0.886 | 0.920 | 8.67 |
| Cosmos | Cross-channel product | Released | 0.054 | 0.043 | 0.885 | 0.930 | 4.65 |
| Cosmos | Cross-channel product | Odd | 0.117 | 0.103 | 0.782 | 0.828 | 10.95 |
| Cosmos | Cross-channel product | Even | 0.129 | 0.117 | 0.780 | 0.830 | 13.31 |
| U-Net | Magnitude | Released | 0.027 | 0.011 | 0.941 | 0.978 | 2.22 |
| U-Net | Magnitude | Odd | 0.038 | 0.023 | 0.921 | 0.960 | 3.02 |
| U-Net | Magnitude | Even | 0.042 | 0.026 | 0.924 | 0.962 | 3.78 |
| U-Net | Cross-channel product | Released | 0.040 | 0.021 | 0.863 | 0.900 | 2.72 |
| U-Net | Cross-channel product | Odd | 0.043 | 0.029 | 0.918 | 0.956 | 4.55 |
| U-Net | Cross-channel product | Even | 0.043 | 0.028 | 0.919 | 0.958 | 4.25 |

The registered primary test required a positive nominal gain on all three seeds and a five-point mean gain against each control on each backbone. Mean integrity could decrease by at most 0.02 at either dose. The cross-channel retention test allowed a two-point mean nominal loss against the released reference and the same 0.02 integrity decrease.

- Cosmos missed primary efficacy, missed the primary integrity guard, and missed cross-channel retention.
- U-Net missed primary efficacy, passed the primary integrity guard, and passed cross-channel retention.

The even head improved the nominal magnitude score on every matched model. Its mean advantage over the odd head stayed below five points on both backbones, and Cosmos lost scene integrity relative to the released generator. The large magnitude effect seen with the earlier scalar-caption generator and quadratic critic did not carry over at the required size. All 36 completed fits reproduced the held-out frozen trajectory exactly at zero strength. Three paired model/scene seeds and one fit seed were measured. The intervals summarize paired variation on this panel.

[Every held-out contrast, native RAW and initial-state digest](anima-cycle28-native-neutral-features.json) · [Preregistered transfer criteria](https://github.com/HyperGAN/anima-particle-sliders/blob/b623411/research/paired-transfer/CYCLE28_NATIVE_NEUTRAL.md) · [Earlier scalar-caption and quadratic-critic study](#does-an-even-generator-feature-recover-magnitude-only-edits)

## Matched adversarial training results

Compare arms within a cycle using the listed split and seeds. Diagnostic rows use supervised training. The solution criterion uses stock adversarial fits on five fresh seeds.

| Cycle | Split | Arm | Seeds | Constant | Context | Quadrant | Mean |
|---|---|---|---:|---:|---:|---:|---:|
| Upstream caption edit | screen | baseline-448 (stock adversarial) | 4 | 51.99 | 45.84 | 19.96 | 39.26 |
| Upstream caption edit | screen | pos-seq-448 (stock adversarial) | 4 | 52.05 | 45.49 | 19.93 | 39.16 |
| Upstream caption edit | screen | caption-input (stock adversarial) | 4 | 52.48 | 46.10 | 20.17 | 39.58 |
| Dual frozen field | screen | baseline-448 (stock adversarial) | 1 | 46.41 | 41.20 | 18.79 | 35.47 |
| Dual frozen field | screen | dual-spatial (stock adversarial) | 1 | 35.44 | 32.25 | 15.84 | 27.84 |
| Dual frozen field | screen | dual-global (stock adversarial) | 1 | 35.53 | 32.53 | 15.61 | 27.89 |
| Dual frozen field | screen | dual-oracle (supervised diagnostic) | 1 | 76.41 | 62.35 | 28.46 | 55.74 |
| Reference-conditioned critic | screen | dual-spatial (stock adversarial) | 1 | 33.65 | 31.84 | 15.97 | 27.15 |
| Reference-conditioned critic | screen | dual-bilinear (stock adversarial) | 1 | 33.02 | 31.30 | 15.84 | 26.72 |
| Reference-conditioned critic | screen | dual-bilinear-null (stock adversarial) | 1 | 33.37 | 31.38 | 15.88 | 26.88 |
| Shared displacement before rounding | screen | shared-disp-g (stock adversarial) | 1 | 46.85 | 41.88 | 18.61 | 35.78 |
| Shared displacement before rounding | screen | shared-disp-donor (stock adversarial) | 1 | 47.02 | 41.73 | 18.62 | 35.79 |
| Shared displacement before rounding | screen | dual-precast (stock adversarial) | 1 | 42.47 | 37.48 | 17.09 | 32.34 |
| Ordered caption spatial basis | diagnostic | token-basis-gate (supervised diagnostic) | 2 | 81.81 | 65.32 | 21.36 | 56.16 |
| Ordered caption spatial basis | diagnostic | token-basis-mean (supervised diagnostic) | 2 | 80.92 | 65.85 | 18.22 | 54.99 |
| Learned caption splits | diagnostic | leaf-route (supervised diagnostic) | 3 | — | — | 18.21 | 18.21 |
| Learned caption splits | diagnostic | leaf-route-null (supervised diagnostic) | 3 | — | — | 18.18 | 18.18 |
| Shared caption displacement and reference critic | screen | shared-bilinear (stock adversarial) | 3 | 40.17 | 36.38 | 16.91 | 31.15 |
| Shared caption displacement and reference critic | screen | shared-bilinear-null (stock adversarial) | 3 | 39.99 | 35.83 | 16.60 | 30.81 |
| Shared caption displacement and reference critic | screen | shared-disp-g (stock adversarial) | 3 | 39.02 | 35.24 | 16.29 | 30.18 |
| Shared caption displacement and reference critic | screen | shared-disp-oracle (supervised diagnostic) | 3 | 81.71 | 63.72 | 24.37 | 56.60 |
| Noise and aligned reference | screen | shared-bilinear-s03 (stock adversarial) | 2 | 56.59 | 50.86 | 21.07 | 42.84 |
| Noise and aligned reference | screen | shared-bilinear (stock adversarial) | 2 | 55.51 | 49.40 | 20.99 | 41.97 |
| Noise and aligned reference | screen | shared-bilinear-null-s03 (stock adversarial) | 2 | 55.72 | 50.56 | 21.09 | 42.46 |
| Noise and aligned reference | screen | baseline (stock adversarial) | 2 | 55.95 | 49.94 | 21.09 | 42.33 |
| Sparse neutral-caption probes | diagnostic | sparse-probe (supervised diagnostic) | 3 | — | — | 25.75 | 25.75 |
| Sparse neutral-caption probes | diagnostic | dense-probe (supervised diagnostic) | 3 | — | — | 39.67 | 39.67 |
| Sparse neutral-caption probes | diagnostic | shuffle-probe (supervised diagnostic) | 3 | — | — | 12.27 | 12.27 |
| Learned even and odd comparisons at low noise | screen | pair-quadratic (stock adversarial) | 2 | 56.05 | 50.02 | 21.67 | 42.58 |
| Learned even and odd comparisons at low noise | screen | pair-odd (stock adversarial) | 2 | 56.00 | 50.00 | 21.61 | 42.54 |
| Learned even and odd comparisons at low noise | screen | pair-quadratic-shuffled (stock adversarial) | 2 | 56.38 | 49.89 | 21.28 | 42.52 |
| Neutral-centered quadratic critic | screen | edit-quadratic (stock adversarial) | 1 | 42.91 | 38.08 | 17.88 | 32.96 |
| Neutral-centered quadratic critic | screen | absolute-quadratic (stock adversarial) | 1 | 44.69 | 39.75 | 18.31 | 34.25 |
| Neutral-centered quadratic critic | screen | permuted-quadratic (stock adversarial) | 1 | 42.00 | 37.37 | 17.85 | 32.41 |
| Neutral-centered quadratic critic | screen | shared-bilinear (stock adversarial) | 1 | 43.43 | 38.88 | 18.16 | 33.49 |
| Independent spatial and gain features with competing mask shares | screen | decoupled-simplex-mix (stock adversarial) | 2 | 58.72 | 52.59 | 36.09 | 49.14 |
| Independent spatial and gain features with competing mask shares | screen | shared-simplex-split (stock adversarial) | 2 | 59.15 | 53.67 | 32.50 | 48.44 |
| Independent spatial and gain features with competing mask shares | screen | decoupled-simplex-donor (stock adversarial) | 2 | 53.75 | 44.41 | 17.83 | 38.66 |
| Independent spatial and gain features with competing mask shares | screen | simplex-mix (stock adversarial) | 2 | 58.16 | 53.25 | 35.55 | 48.98 |
| Signed gate with aligned or permuted quadratic critic | screen | linear-edit-quadratic (stock adversarial) | 2 | 63.53 | 50.60 | 27.77 | 47.30 |
| Signed gate with aligned or permuted quadratic critic | screen | linear-permuted-quadratic (stock adversarial) | 2 | 46.70 | 40.35 | 5.41 | 30.82 |
| Signed gate with aligned or permuted quadratic critic | screen | factor-linear (stock adversarial) | 2 | 51.45 | 45.06 | 24.00 | 40.17 |
| Matched row-column conjunction at 1024 updates | screen | conjunction (stock adversarial) | 3 | — | — | 28.24 | 28.24 |
| Matched row-column conjunction at 1024 updates | screen | factor-linear (stock adversarial) | 3 | — | — | 25.69 | 25.69 |
| Matched row-column conjunction at 1024 updates | screen | conjunction-permuted (stock adversarial) | 3 | — | — | 19.43 | 19.43 |
| Uniform and competing spatial mask shares | screen | simplex-mix (stock adversarial) | 2 | — | — | 36.78 | 36.78 |
| Uniform and competing spatial mask shares | screen | simplex-uniform (stock adversarial) | 2 | — | — | 18.98 | 18.98 |
| Uniform and competing spatial mask shares | screen | factor-linear (stock adversarial) | 2 | — | — | 29.37 | 29.37 |
| Signed-caption location across 3000 updates | screen | factor-linear (stock adversarial) | 2 | 65.60 | 56.55 | 35.06 | 52.40 |
| Signed-caption location across 3000 updates | screen | factor-linear-donor (stock adversarial) | 2 | 55.37 | 51.22 | 17.39 | 41.33 |
| Signed-caption location across 3000 updates | screen | factor-sparse (stock adversarial) | 2 | 57.30 | 51.85 | 26.27 | 45.14 |
| Independent caption features for edit strength and location | screen | factor-split (stock adversarial) | 2 | 50.49 | 45.84 | 27.34 | 41.22 |
| Independent caption features for edit strength and location | screen | factor-linear (stock adversarial) | 2 | 63.29 | 52.53 | 31.81 | 49.21 |
| Independent caption features for edit strength and location | screen | factor-sparse (stock adversarial) | 2 | 47.32 | 45.05 | 21.43 | 37.93 |
| Independent caption features for edit strength and location | screen | factor-reverse (stock adversarial) | 2 | 62.88 | 52.74 | 28.11 | 47.91 |
| Independent caption features for edit strength and location | screen | factor-split-donor (stock adversarial) | 2 | 58.71 | 46.69 | 15.89 | 40.43 |
| Four frozen caption directions and learned spatial coefficients | screen | tangent-spatial (stock adversarial) | 2 | 42.43 | 39.08 | 17.39 | 32.96 |
| Four frozen caption directions and learned spatial coefficients | screen | tangent-tied (stock adversarial) | 2 | 42.35 | 39.11 | 17.39 | 32.95 |
| Four frozen caption directions and learned spatial coefficients | screen | shared-bilinear (stock adversarial) | 2 | 42.14 | 39.12 | 17.27 | 32.84 |
| Native response scale at matched physical noise | screen | units-baseline (stock adversarial) | 2 | 57.17 | 51.31 | 22.01 | 43.50 |
| Native response scale at matched physical noise | screen | units-normalized-high (stock adversarial) | 2 | 57.06 | 51.10 | 21.92 | 43.36 |
| Native response scale at matched physical noise | screen | units-noise-only (stock adversarial) | 2 | 58.91 | 51.81 | 22.71 | 44.48 |
| Native response scale at matched physical noise | screen | units-normalized-low (stock adversarial) | 2 | 57.76 | 52.09 | 22.41 | 44.09 |
| Native response scale at matched physical noise | screen | units-shuffled-low (stock adversarial) | 2 | 57.01 | 51.46 | 22.11 | 43.53 |
| Batch size and generator learning rate | screen | budget-fast (stock adversarial) | 2 | 55.23 | 51.46 | 19.11 | 41.93 |
| Batch size and generator learning rate | screen | budget-donor (stock adversarial) | 2 | 52.37 | 47.45 | 19.18 | 39.67 |
| Batch size and generator learning rate | screen | budget-slow (stock adversarial) | 2 | 51.51 | 46.01 | 19.36 | 38.96 |
| Batch size and generator learning rate | screen | budget-small (stock adversarial) | 2 | 46.66 | 44.28 | 17.81 | 36.25 |
| Sparse neutral-caption gain and mask | screen | factor-sparse (stock adversarial) | 2 | 49.94 | 45.46 | 19.46 | 38.29 |
| Sparse neutral-caption gain and mask | screen | factor-dense (stock adversarial) | 2 | 54.20 | 45.42 | 23.48 | 41.03 |
| Sparse neutral-caption gain and mask | screen | factor-linear (stock adversarial) | 2 | 51.97 | 48.15 | 29.37 | 43.16 |
| Sparse neutral-caption gain and mask | screen | factor-donor (stock adversarial) | 2 | 46.07 | 42.64 | 18.32 | 35.68 |
| Generator learning rate | screen | step-control (stock adversarial) | 1 | 46.48 | — | — | 46.48 |
| Generator learning rate | screen | step-g4 (stock adversarial) | 1 | 47.46 | — | — | 47.46 |

Upstream caption edit. The solution criterion remains unmet.
Dual frozen field. The solution criterion remains unmet.
Reference-conditioned critic. The solution criterion remains unmet.
Shared displacement before rounding. The solution criterion remains unmet.
Ordered caption spatial basis. The solution criterion remains unmet.
Learned caption splits. The solution criterion remains unmet.
Shared caption displacement and reference critic. The solution criterion remains unmet.
Noise and aligned reference. The solution criterion remains unmet.
Sparse neutral-caption probes. The solution criterion remains unmet.
Learned even and odd comparisons at low noise. The solution criterion remains unmet.
Neutral-centered quadratic critic. The solution criterion remains unmet.
Independent spatial and gain features with competing mask shares. The solution criterion remains unmet.
Signed gate with aligned or permuted quadratic critic. The solution criterion remains unmet.
Matched row-column conjunction at 1024 updates. The solution criterion remains unmet.
Uniform and competing spatial mask shares. Both uniform controls initially failed the connectivity check before an optimizer update. The reruns removed inactive spatial parameters. Initial and corrected source hashes are in the records.
Uniform and competing spatial mask shares. The solution criterion remains unmet.
Signed-caption location across 3000 updates. The solution criterion remains unmet.
Independent caption features for edit strength and location. The solution criterion remains unmet.
Four frozen caption directions and learned spatial coefficients. The solution criterion remains unmet.
Native response scale at matched physical noise. The solution criterion remains unmet.
Batch size and generator learning rate. The solution criterion remains unmet.
Sparse neutral-caption gain and mask. The solution criterion remains unmet.
Generator learning rate. The solution criterion remains unmet.

[All versioned scores, seed receipts, model hashes and decision rules](anima-toy-located-results.json)
