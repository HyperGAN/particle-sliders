# Particle Sliders leaderboard roadmap

Which change will make more requested sliders work on the first try? Rank a method on the decision it can change. Then test the combined winners as a complete recipe. Priority here means expected value of the next experiment. The rank of a method lives on its own board.

[Current evidence](#current-evidence) · [Ranked roadmap](#ranked-roadmap) · [How to promote a winner](#how-to-promote-a-winner) · [First experiments](#first-experiments)

## Current evidence

Snapshot on 25 December 2026. [Forge](../../research/leaderboards/index.json) records six core and eleven merge rows. Its [re-evaluation plan](../../research/evidence/resettlement-plan.json) flags all 17 as using older ParticleGAN versions than 0.20.0 / Unified v22. A version change calls for a new comparison. Keep the original results and the shipped defaults visible. The [public snapshot](https://huggingface.co/datasets/HyperGAN/particle-sliders-forge-evidence/blob/0cadcd68f86dd813d4ae5a7daece82e3fc1c4c17/data/leaderboard.json) from 19 December has just the six core rows.

| Evidence | What it establishes |
| --- | --- |
| [Formulation](../WINNER-JOINT2.md) and [core results](../../research/leaderboards/core_architecture-core.md) | Joint2 with the rank-16 shared network is the incumbent. Tail filtering with anchoring also has a synthetic identity-preservation result. |
| [Merging](../../packages/particle-slider-merging/LEADERBOARD.md) | Procedure v4.3, iteration 215, won the branch-retention and compression comparison. Live control of several effects requires a separate test. |
| [Isolation](https://github.com/HyperGAN/particle-sliders/blob/c97e33db56760a93c7108bd59496ead65643068f/README.md) | Boost + Keep framing leads the timed development panels with 8/12 wins on Fluffy and 6/12 on Stained Glass. Fixed-weight leaders depend on the concept. |
| [Anima working Boss](https://github.com/HyperGAN/anima-particle-sliders/blob/31f8d4ac993908b3b15f7f8aea5d1243abf300ab/docs/post-training/README.md) and [timing](https://github.com/HyperGAN/anima-particle-sliders/blob/31f8d4ac993908b3b15f7f8aea5d1243abf300ab/docs/scheduled-strength.md) | The 524-update continuation led its working-score table. No arm met the original promotion bar. Early timing won for the measured Candlelit profile. |
| [Qwen4](https://github.com/HyperGAN/qwen4-particle-slider/blob/main/docs/leaderboards/kvothe.md), [Inkling](https://github.com/HyperGAN/inkling-particle-slider/blob/main/docs/RESULTS.md) and [Theseus](https://github.com/HyperGAN/network-of-theseus-particle-sliders/blob/main/LEADERBOARD.md) | Respectively a single-seed effect comparison, a five-way rate tie and a single-seed module replacement test. Each has a different decision and denominator. |
| [Historical scoreboards](../history.md) and [ParticleGAN Forge](https://huggingface.co/spaces/HyperGAN/particlegan-leaderboard) | Historical slider experiments and upstream game research have separate scopes. |

## Ranked roadmap

**Existing** means a ranked comparison exists. **Partial** means there are individual studies, tests or product results. **Proposed** means a dedicated competition would add a decision we cannot currently make across the suite. These are suggested criteria for new comparisons. Retain each historical experiment's own metric.

| Priority | Board and status | Competing choices | How to win |
| ---: | --- | --- | --- |
| 1 | Working slider rate · Partial | Complete vibe-to-release workflows | Maximize the share of unseen requests that deliver the requested change at shipped 1× while passing integrity and preservation checks. Include training failures. |
| 2 | Dial quality · Partial | Calibration curves, dose and timing | Maximize the share of scenes with a useful range of distinct, correctly ordered settings. Count reversals above measured reader noise, dead zones and breakdowns. Require exact OFF. |
| 3 | [Judge accuracy](judge-accuracy.md) · Partial | Readers, prompt rubrics, calibration and decision rules | Choose the same edit as blinded humans most often on unseen cases. Record wrong winners, ties, abstentions, order changes and cost by generator and requested vibe. |
| 4 | Isolation · Existing | Fixed weights, timing, or both in separate divisions | Minimize unintended change at equal visible effect. Beat an ordinary strength sweep and preserve each protected attribute. Allow intended changes such as cropping for Close-up. |
| 5 | Live composition · Proposed | Simultaneous, independently controlled adapters | Maximize the weakest retained solo effect at rack sizes 2, 3, 5 and 10. Sweep one dial at a time and limit movement in every other concept. |
| 6 | [Teacher construction](teacher-construction.md) · Partial | Prompt generation, selection, diversity and replay | Maximize the resulting slider's held-out effect at equal collection and training cost. Check whether an unrelated cue alone wins. |
| 7 | [Target construction](teacher-generation.md) · Partial | Masks, residual filtering, blends and trajectories | Improve held-out effect under a fixed damage limit with the same source cache, initialization, model and update count. |
| 8 | Formulation · Existing | Adapter and critic architecture, routing, rank and placement | Compare paired-response fidelity and pair identification first. Confirm the gain on finished outputs across concepts under matched budgets and the [fixed game](../handoff/01-admissibility.md). |
| 9 | Generalization · Proposed | Recipes fit to identical examples | Maximize worst-group effect retained on unfamiliar subjects, settings, prompt forms and revisions. Require useful in-domain effect first. |
| 10 | Training efficiency · Partial | Rate search, stopping, batching and caching | Minimize total GPU seconds or cost per qualified slider, including rejected fits and search. Fix hardware and report timeouts. |
| 11 | Distillation · Partial | Portable LoRA and compact replacements | At a fixed size and latency budget, retain the teacher's effect, isolation and dial order. Verify native reload and OFF. |
| 12 | Merging · Existing | Compression, refit, precision and repair | Maximize the worst branch and per-concept retention under a size cap. Check rescaling, unseen inputs, precision and multi-source floors. |
| 13 | Diversity preservation · Proposed | Recipes that avoid one repeated solution | At matched effect, minimize repeated designs or outputs across distinct prompts. Require each result to follow its own scene or task. |
| 14 | Removal · Partial | Suppression, negative control and durable removal | Measure reduction of a trait already present at OFF. Preserve adjacent capabilities and retest after later training. Exact OFF is a separate invariant. |
| 15 | Inference efficiency · Proposed | Kernels, precision, caching and runtime formats | Minimize p95 latency or peak memory at equivalent effect, integrity and dial response on the same hardware. |
| 16 | Base-model suitability · Proposed | Generators within a modality | Maximize working slider rate on shared requests at fixed training spend. Show the base's OFF performance and supported operations. |
| 17 | Failure detection · Proposed | Rejection, recovery and early-stop policies | Catch the most broken runs at a fixed false-rejection ceiling on independently labeled cases. Report cost saved. |
| 18 | Training robustness · Proposed | Initialization, precision and recovery strategies | Maximize the fraction of attempts reaching the quality floor across seeds, interruptions and hardware. Report the lower tail. |

## How to promote a winner

1. **Declare the decision.** Freeze one primary measure, minimum meaningful improvement, integrity limits, evidence source, tuning budget and expected cases. Separate quality, fastest qualified and smallest qualified titles.
2. **Match the comparisons.** Use the same base revision, inputs, sampler, cases, seeds and compute allowance. Change only the factor under test. Freeze the judge before judging a slider. Freeze independent references before judging a judge.
3. **Reserve the test.** Keep all outputs from a scene together. Separate new scenes of familiar vibes from entirely new vibes. Hold out models when claiming transfer. A reused test becomes development evidence.
4. **Report the denominator.** Show attempts, failures, missing measurements, ties, abstentions, per-seed results and paired uncertainty. Unknown scores stay unknown. Missing required evidence can prevent promotion. A failed training attempt cannot count as a working slider.
5. **Confirm on the intended product.** Follow the [seed and evidence rules](../handoff/00-goal-loop-contract.md#judging-results). Use at least three native training seeds unless the product protocol specifies otherwise. Tests on saved outputs answer a judge question without repeating the training. Retain the incumbent if the evidence is inconclusive.
6. **Replay the stack.** Compare the proposed combined recipe with the incumbent and each winning change alone. Keep settings, implementation revision, hashes, raw measurements and replay instructions. Verify the exported slider at OFF and the published strength.

## First experiments

- **Working rate.** Start with ten requests each for texture, lighting, style, expression, identity, anatomy, framing, environment, physical effects and abstract mood. Give each request equal weight. Publish the six [application panels](recipes/) separately.
- **Dial quality.** On the ordinary 0.50, 0.75, 0.90, 1.00, 1.10, 1.25 and 1.50 settings, both mean effect readings rise throughout. Both readings fall together on at least one adjacent step in 9/12 [Fluffy](https://github.com/HyperGAN/particle-sliders/blob/c97e33db56760a93c7108bd59496ead65643068f/research/probes/keep_scene/isolation/benchmark/data/fur.json) and 3/12 [Glass](https://github.com/HyperGAN/particle-sliders/blob/c97e33db56760a93c7108bd59496ead65643068f/research/probes/keep_scene/isolation/benchmark/data/glass.json) scenes. This counts any decrease in both unrounded scores for the same key and seed. Use a blinded perceptual check to estimate how many are visible.
- **Judges.** The [order audit](synthesis/R2.md#reversed-image-pairs) found 13.9% of Anima design-repetition pairs crossed 0.5 on reversal. The [capability matrix](../../research/leaderboards/capability-matrix.md) lists ranking stability as diagnostic only. The [first judge comparison](judge-accuracy.md) tested shared, generator-specific and request-specific rules. Next, compare blinded human choices between edits from the same generator.
- **Teachers.** The [first study](teacher-construction.md) found that full reranking lost clear Anima examples. [Paired review](../../research/probes/teacher_hillclimb/generation/RELEASE_REPLAY.md#try-it-on-a-new-slider) changed eight of 80 archived choices. Two AI panels found 30 → 35 and 20 → 24 useful pairs. On a [separate SD-Turbo test](../../research/probes/teacher_hillclimb/generation/FIELD.md), clear, intact edits went from 46 to 45 of 192. Among 160 comparisons with changed lists, three blinded AI readers preferred review 69 times by majority, the original 16 times and neither 75 times. Keep review optional in [Anima 0.6.0](https://github.com/HyperGAN/anima-particle-sliders/releases/tag/v0.6.0) and [Illustrious XL 0.2.0](https://github.com/HyperGAN/illustrious-xl-particle-sliders/releases/tag/v0.2.0) until we measure [trained effects](teacher-generation.md) on fresh native requests.
- **Composition.** Start with concept pairs and a four-slider example such as Fluffy, Candlelit, Watercolor and Close-up. Change only Watercolor and measure the other three. Include ordinary simultaneous application and a matched merged file as controls.
