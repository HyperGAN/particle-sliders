# Effect transitions on Anima Turbo v1.1

The transfer question is how much the requested effect increases when the slider moves from OFF to ON on a held-out image. Stained-glass sunlight tests a localized lighting change. Gravity reversal tests the motion and arrangement of objects. Bad Intent tests an uncanny change in a portrait. Each effect has its own frozen teacher examples and evaluation scenes.

The paired reference is cycle28 with a width-128 spectrally normalized pair encoder and sigma 0.15. The shipped-geometry control uses rank 8, a 128 × 4 particle bank, a width-48 generator branch and a pooled eight-token gmix critic. A third, exploratory arm widens the paired critic to 512. Each effect uses one paired-reference fit for both comparisons. The Studio training profile uses 448 adversarial updates, batch 2, seed 1 and RAW weights. Within an effect, the audit checks the teacher set, target hash and generator and critic row order.

For each held-out scene, subtract its OFF judge rating from its ON rating and multiply by 100. Report the mean at dial 0.5, dial 1.0, half the selected strength and the full selected strength. Studio selects the strength on separate calibration scenes. Record any fallback strength. The app's composite ranking, confirmation and qualification remain available alongside the effect scores. An unavailable rating leaves the corresponding complete-panel aggregate unscored.

Compare the paired and gmix effects at both the same numeric dial and their individually selected strengths. Summarize the three phrases with equal weight and show the individual differences, including reversals between settings. All arms use a single training seed, so the comparison measures transfer across these scenes and effects.

## Measured Studio transitions

Scores are mean held-out ON minus OFF judge ratings in percentage points. Each row reports the RAW checkpoint actually evaluated. Fit times include contention from concurrent experiments.

| Slider | Arm | Dial 0.5 | Dial 1.0 | Half selected | Selected | Selected strength | Strength selection | Official held-out gain | Qualification | Fit minutes |
|---|---|---:|---:|---:|---:|---:|---|---:|---|---:|
| Stained glass | Paired W128 | 1.83 | 31.00 | 14.42 | 64.96 | 1.65 | searched | 64.96 | unmeasured | 80.1 |
| Stained glass | Paired W512 | 1.96 | 22.17 | 31.83 | 60.50 | 2.29 | searched | 60.50 | failed | 285.5 |

[Per-scene ratings, matched inputs, update schedules and weight hashes](anima-studio-dose-results.json)

### Paired differences on the same scenes

A positive difference favors paired W128. The scene counts show how often its OFF-to-ON increase was higher, tied or lower. An incomplete set of ratings leaves the effect mean unscored.

| Slider | Compared with | Dial | W128 difference (points) | Scenes scored | Higher / tied / lower |
|---|---|---|---:|---:|---:|
| Stained glass | Paired W512 | 1.0 | +8.83 | 24/24 | 19 / 1 / 4 |
| Stained glass | Paired W512 | Selected | +4.46 | 24/24 | 17 / 0 / 7 |

At dial 1.0, paired W128 minus Paired W512 averaged +8.83 points with equal weight per effect (1/3 effects scored). The mean excludes gravity reversal, bad intent because complete paired ratings are unavailable.

At individually selected strengths, paired W128 minus Paired W512 averaged +4.46 points with equal weight per effect (1/3 effects scored). The mean excludes gravity reversal, bad intent because complete paired ratings are unavailable.
