# Which judge should pick a slider?

25 December 2026 · [Leaderboard roadmap](leaderboards.md) · [Protocol](../../research/probes/judge_accuracy/PROTOCOL.md) · [Replay or start a blind comparison](../../research/probes/judge_accuracy/) · [Measurements](../../research/probes/judge_accuracy/results/)

**Keep Studio for Anima. Compare new judges separately for each generator revision. Give every judge the requested vibe. Test a prompt-specific rubric next, with a shared rule as the fallback.** We found a real improvement over literal prompt matching on a human editing benchmark. The same rules performed poorly when applied directly to Anima sliders. No production judge, slider, training run or Forge winner changed.

Three questions need separate scores.

| Decision | Reference | Result |
| --- | --- | --- |
| Which finished edit would someone keep? | Human preferences on general image edits | The preselected judge reached 57.6% agreement compared with 45.5% for literal matching. Most pairs compare two different generators. |
| Which slider output shows more of the effect? | One archived AI reader on Anima | Studio picked a top-rated edit in 53/56 scenes. A shared fit reached 55/56. The evidence for switching is weak. |
| Is the effect clear enough to pass? | The same Anima reader | A prompt-specific calibration reduced misses but could reject every clear example of a rare vibe. Keep the current cutoff pending human validation. |

## Human editing leaderboard

We used [EditReward-Bench](https://huggingface.co/datasets/TIGER-Lab/EditReward-Bench/tree/fb9aef9a4972d075e10f3dbedc9f967031da90c3). [Wu et al., appendix A.3](https://arxiv.org/abs/2509.26346) describe the human ratings. Our split measures agreement per request. The paper requires every pair in a request to be correct.

The search compared **171 distinct rules** on 286 development requests. Each step changed one feature family, the ridge penalty or the amount of adaptation. Five grouped folds determined which changes to keep. We [locked the choice and input digest](https://github.com/HyperGAN/particle-sliders/commit/24e73ec35de08ec2bfdab7224e59f07089ac2097) before opening the reserved results.

| Judge | Development agreement | Held-out agreement | Human favorite picked |
| --- | ---: | ---: | ---: |
| Request-specific | 56.9% | **61.2%** | **64/145** |
| Shared fit | 54.2% | 57.9% | 52/145 |
| Generator-specific | 53.7% | 57.7% | 53/145 |
| **Both, selected before testing** | **57.3%** | **57.6%** | **62/145** |
| Uniform random choice, expected | — | 50.0% | 51.5/145 |
| Literal SigLIP2 change | — | 45.5% | 44/145 |

**The locked improvement was 12.1 percentage points** over literal matching, with a paired 95% interval of +4.5 to +19.9. Top choices improved by 18. This passed the [screen for further testing](../../research/probes/judge_accuracy/PROTOCOL.md#search-and-scoring). The control fell below chance on these requests. Relative to the shared fit, both adaptations together changed agreement by **−0.2 points** (−6.0 to +5.6). The request-specific rule's **+3.3 points** over shared also has an interval spanning zero (−1.0 to +7.6). Its strong observed result merits a fresh test. We did not pick a new winner after seeing the holdout.

**What changed.** Every arm saw the literal instruction. The shared fit learned how to weigh image changes and text similarity. Generator adaptation allowed the slopes to vary across eight editor configurations, without an identity bonus. Request adaptation allowed category-specific slopes and features contrasting a visible target with a plausible mistake. The generator and request terms are additive. A completely separate fit for each exact prompt and model would need more data. We tuned a scoring rule over frozen encoders, without fine-tuning a vision model or calling a new VLM.

### Which generators did we test?

Only **11** ordered test pairs came from the same generator configuration. The selected judge got **5/11** right compared with **8/11** for the shared rule. Seven of those eleven involved Step1X v2n.

Each percentage below counts all ordered pairs involving the named editor, **including cross-editor pairs**. An editor appears once per pair. Cross-editor pairs appear on two rows, so the rows overlap. These are raw pair percentages. The main leaderboard weights requests equally.

| Editor in the pair | Pairs | Same editor on both sides | Literal | Shared | Generator | Request | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BAGEL | 120 | 0 | 41.7% | 50.0% | 49.2% | 55.0% | 49.2% |
| BAGEL Think | 98 | 0 | 50.0% | 52.0% | 53.1% | 52.0% | 50.0% |
| FLUX Kontext | 144 | 1 | 49.3% | 45.1% | 47.2% | 50.7% | 49.3% |
| OmniGen2 | 96 | 0 | 54.2% | 62.5% | 60.4% | 65.6% | 57.3% |
| Ovis-U1 | 155 | 1 | 42.6% | 60.0% | 60.0% | 63.2% | 60.0% |
| Qwen Edit | 160 | 2 | 45.0% | 52.5% | 53.1% | 55.0% | 55.6% |
| Step1X | 81 | 0 | 59.3% | 49.4% | 49.4% | 53.1% | 46.9% |
| Step1X v2n | 175 | 7 | 43.4% | 56.6% | 56.6% | 61.7% | 60.0% |

For a user requesting a particular style, the question is whether a judge can choose between settings of the **same** slider. That evidence is still sparse. Even the public request categories range from 47 local edits to just two lighting requests. [Model and request breakdowns](../../research/probes/judge_accuracy/results/editreward-results.json)

### Did it track both aspects of the edit?

| Secondary question | Literal | Frozen overall choice | Fit for this question | Ordered pairs |
| --- | ---: | ---: | ---: | ---: |
| Follows the instruction | 45.6% | 57.1% | 58.3% | 482 |
| Looks visually coherent | 47.1% | 58.2% | 58.6% | 480 |

**Counting.** Of 431 requests and 1,471 pairs, the holdout contained 145 requests, 452 alternatives and 523 pairs. We grouped requests connected by a shared source, output bytes or normalized instruction. The 520 strict overall preferences came from 142 informative requests. Three pairs tied. We averaged pair agreement within each informative request, then across requests. A predicted tie earns half. Top choice credits any highest-rated edit and includes the three flat requests. Each fit returned a score on all candidates. Reversing the scoring order changed 0/523 decisions per fit. This checks the scalar scorer only. A [visual reader can still be order-sensitive](synthesis/R2.md#reversed-image-pairs). Intervals use 10,000 paired resamples of linked groups.

## The Anima test

The archived audits have **one AI reference reader**. They cover [Stained-glass sunlight](../formulation-leaderboard/anima-sunlight-unseen-visual-confirmation.json), [Gravity reversal](../formulation-leaderboard/anima-gravity-confirmation-visual-audit.json), [Prismatic motion echoes](../formulation-leaderboard/anima-prismatic-motion-echoes-blind-effect-reading.json) and [Moonprint cyanotype](../formulation-leaderboard/anima-moonprint-cyanotype-blind-effect-reading.json). The reader was blind to recipe identity and saw OFF, half and full strength in order. The [eight older human Final Boss choices](https://github.com/HyperGAN/anima-particle-sliders/blob/31f8d4ac993908b3b15f7f8aea5d1243abf300ab/docs/final-boss-raw192/vibe12/finalist-review.md) had already influenced the earlier work. They could not supply a fresh human test.

We verified 56 original images and 336 edited images against the archived jobs. Each scene has three recipes at two strengths. The reader rated the effect absent, partial or clear. This yielded 504 strictly ordered pairs and 336 tied pairs, with 54 informative scenes. The score for a scene is the fraction of its ordered pairs ranked correctly.

| Method | Agreement | Top-rated edit | Where the rule was fit |
| --- | ---: | ---: | --- |
| Shared Anima rule | 98.31% | 55/56 | Other render seeds |
| Search selection in each fold | 97.98% | 54/56 | Other render seeds |
| Studio | 97.65% | 53/56 | Existing reader |
| Vibe-specific Anima rule | 97.60% | 54/56 | Other render seeds |
| Literal SigLIP2 change | 94.46% | 52/56 | Fixed encoder |
| Human instruction-following selection | 70.98% | 37/56 | Public editing requests only |
| Human overall selection | 57.41% | 28/56 | Public editing requests only |

The shared fit gained 0.66 points over Studio (−0.31 to +1.75). Across 16 held-out seeds, it improved on four, tied on ten and lost on two. When we held out an entire vibe, it picked 55/56 versus 53/56 for the vibe-specific rule. Here are the top-rated edits picked in each vibe when holding out render seeds for the Anima fits.

| Vibe | Studio | Anima shared | Anima per vibe | Human instruction fit | Human overall fit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stained-glass sunlight | 12/12 | 12/12 | 12/12 | 0/12 | 1/12 |
| Gravity reversal | 11/12 | 12/12 | 11/12 | 6/12 | 5/12 |
| Prismatic motion echoes | 14/16 | 15/16 | 15/16 | 16/16 | 8/16 |
| Moonprint cyanotype | 16/16 | 16/16 | 16/16 | 15/16 | 14/16 |

The human-trained instruction judge picked a top-rated edit in 16/16 Prismatic scenes and **0/12 Stained-glass sunlight scenes**. The label source, editing task and generator all changed together. This transfer check cannot attribute the loss to any one of them. [Native results](../../research/probes/judge_accuracy/results/native-results.json) · [Transfer results](../../research/probes/judge_accuracy/results/transfer-results.json)

### Does a more specific rubric fix sunlight?

The archived request continued after “Stained-glass sunlight” without a comma. Our frozen parser used the general lighting rule. After seeing the failure, we kept the full request and fitted weights fixed, and swapped in the existing short name’s description of projected light and its near miss, a colorful window without projection. We reused the same 12 scenes and 125 ordered pairs.

| Sunlight scoring rule | Agreement | Top-rated edit |
| --- | ---: | ---: |
| Studio | 98.5% | 12/12 |
| Literal SigLIP2 change | 95.5% | 12/12 |
| SigLIP2 change toward the specific positive description | 94.8% | 12/12 |
| SigLIP2 change toward the positive description minus the near miss | 47.4% | 7/12 |
| Human instruction fit with original wording | 12.0% | 0/12 |
| Same fit with the named contrast | 11.3% | 0/12 |

The more specific wording did not rescue the transferred judge. On this request, automatically subtracting similarity to a lookalike cost five top choices. Keep the full requested wording as a control and test lookalikes as a separate question. This [diagnostic](../../research/probes/judge_accuracy/results/wording-results.json) was prompted by the failure and needs independent confirmation.

### Ranking and passing need different tests

Only 65 of 336 edits were rated clear. We used the [Studio rubric’s 0.75 boundary](../formulation-leaderboard/anima-toy-located-score.md) on the absolute ON score. Getting the order right can coexist with a poor pass threshold. We separately fit cutoffs and probabilities on training seeds. Balanced accuracy equally weights recall of clear edits and correct rejection of the other 271.

| Clear-effect rule | Correct | Clear edits missed | False passes | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| Studio at 0.75 | 289/336 | 24 | 23 | 77.3% |
| Tuned shared cutoff | 276/336 | 4 | 56 | 86.6% |
| Tuned per-vibe cutoffs | 278/336 | 5 | 53 | 86.4% |
| Probability calibrated per vibe | 300/336 | 20 | 16 | 81.7% |
| Same calibration with fallback | 293/336 | 17 | 26 | 82.1% |

| Requested vibe | Clear / all | Studio misses / false passes | Per-vibe probability | With fallback |
| --- | ---: | ---: | ---: | ---: |
| Stained-glass sunlight | 23/72 | 13 / 0 | 5 / 3 | 5 / 3 |
| Gravity reversal | 28/72 | 10 / 8 | 10 / 11 | 10 / 8 |
| Prismatic motion echoes | 4/96 | 1 / 12 | **4 / 0** | 1 / 12 |
| Moonprint cyanotype | 10/96 | 0 / 3 | 1 / 2 | 1 / 3 |

The highest overall accuracy hid **zero recall on Prismatic**. After finding that failure, we tested a fallback. Use the local calibration only if at least five training scenes have a clear example and five have a negative example, with lower total error and no loss in balanced accuracy on inner folds. Otherwise use Studio. This changed the rule for 96 edits. The net gain was four correct decisions (accuracy change +1.19 points, −0.57 to +2.98). These follow-ups reused the same reference set. We chose a five-scene minimum for exploration. A release decision requires a new test.

## What to run next

1. **Fix the comparison.** Keep the exact generator revision, judge revision, source scene, seed and requested prompt. Compare two edits from that generator. Hide recipes, dose, scores and output names. Collect independent votes for requested effect, protected details, coherence and final choice. Use [the offline packet](../../research/probes/judge_accuracy/README.md#collect-same-model-votes) for the mechanics.
2. **State the evidence before seeing the outputs.** For Stained-glass sunlight look for projected colored light on existing surfaces. A stained-glass window alone is a plausible mistake. Close-up permits cropping. Fluffy permits fur changes while protecting framing. Keep the full user wording and let people judge it without seeing the machine's proposed answer.
3. **Compare like with like.** Within a generator and reader version, try shared weights, prompt-specific evidence and calibrated pass decisions. Keep the current rule for unsupported cases. Report false passes, missed clear effects and selection changes by prompt. Compare average cost per decision and count unreadable cases. This pilot used local CPU inference and cached readings. It did not measure fresh provider latency or cost.
4. **Reserve untouched cases.** Use the 168 archived comparisons for practice or development. Freeze a candidate before fresh human testing. Keep groups of related scenes together, and report new scenes and new vibes separately. For the next test, require at least +2 points of agreement against the incumbent, a positive lower paired bound and at most a 2-point loss in top choices. A specialized rule should also beat the shared fit on fresh cases in its intended group. Predeclare acceptable false-pass and missed-effect rates per vibe before testing.
