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
