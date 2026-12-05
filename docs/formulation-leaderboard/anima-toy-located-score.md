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
