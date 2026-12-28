# Which teachers make a slider work on the first fit?

26 December 2026 · [Leaderboard roadmap](leaderboards.md) · [Protocol](../../research/probes/teacher_hillclimb/PROTOCOL.md) · [Run the experiment](../../research/probes/teacher_hillclimb/) · [Measurements](../../research/probes/teacher_hillclimb/results/)

**[Follow-up on collection and training](teacher-generation.md).** At 96 renders, changing which scenes to try and how to rank the edits took raw 1× success from 147 to 202 of 240 on two synthetic effects. The follow-up also tests lower prices and new images. The comparisons below use the earlier pools and strength calibration.

**[Try paired review](../../research/probes/teacher_hillclimb/generation/RELEASE_REPLAY.md#try-it-on-a-new-slider).** Vibe 0.5.0 now offers the limited change proposed here. The [SD-Turbo comparison](../../research/probes/teacher_hillclimb/generation/FIELD.md) found that readers often preferred the reviewed version even though the number of clear, intact edits barely changed.

**Keep the Anima defaults.** Protect the existing examples that clearly show the requested effect. Only swap in an alternative that clearly shows the effect and passes the integrity checks. Keep one pair per scene.

A teacher is a pair of images. The first shows the scene at OFF. The second shows how it should change at 1×. For stained-glass sunlight, a colorful window alone fails. We want colored panes of light falling across the existing scene.

- **The cheap search improved first-try success on the response toy.** At the same render cost, changing which 16 pairs trained the slider increased first-try success from 121 to 315 of 1,536 requests. The released ParticleGAN trainer reproduced the direction on a subset.
- **The winning score failed on saved Anima images.** It selected 22 clear teachers out of 80, down from 25. With perfect hindsight we could select at most 35. For two effects the original selection already reached that limit.
- **Selective replacement merits a native trial.** Seven changes raised useful teachers from 27 to 30 of 80 in a second, paired inspection. Training the released game on synthetic RGB edits, the same rule improved 19 to 38 successes out of 48. [Explore every trial](../../research/probes/teacher_hillclimb/results/explorer.html).

These are separate comparisons. We trained synthetic sliders and inspected archived Anima inputs. None of the numbers estimates a change in how often a finished Anima slider works for a user.

## What counts as working?

One request pays for a collection, **one fit** and one global strength. A slider must pass **at least 52 of 64** new scenes, including **at least 8 of 16 in each framing group**. Each scene needs 75–125% of the requested change and at most 15% unwanted change, measured relative to the full target. OFF must be exact. A failed or incomplete fit scores zero.

We know the exact requested edit in these toys. Project the change at 1× onto that edit to measure dose. The length of the remainder measures unintended change. A blue wash can look strong to a color reader while missing a cyanotype print. The remainder penalizes that mistake. Half strength is linear by construction.

The primary result uses 24 separate calibration scenes with known targets to set one strength in [0.65, 1.80]. An ordinary creator lacks that reference. We also report the raw 1.00 setting. Intervals are paired 95% bootstrap intervals from 10,000 resamples of requests within fixed families. They describe these tasks and these operators. The 64 scenes of a slider share a fit and count as one request.

**How cheap was the search?** Replaying the [189-rule development search](../../research/probes/teacher_hillclimb/results/timing.json), including 48,384 rule–request comparisons, took 22.4 CPU seconds. The 720 released vector-game fits took 30.9 CPU minutes summed across six processes. These are different workloads timed on the same shared machine. We use the fast version for search and the game to retest specific choices.

## Does the whole effect survive image training?

The response toy deliberately makes framing predictive. The second toy uses different shapes and two effects that must follow the image itself. One puts thin cyan and magenta trails behind a shape. The other maps the entire scene to cyanotype tones. A convincing blue background or a colored silhouette can fool a coarse score. The extra check can look for both offset outlines or compare color changes on the subject and background. These are favorable conditions for a targeted check.

The cheap pixel solver trained on clean pairs passed 256/256 requests per effect. It rejected zero, the wrong effect, half strength and a double dose in controls. A separate [clean-only search](../../research/probes/teacher_hillclimb/results/field-lock.json) gave the released game 128 full-batch updates. It receives the full 64 × 64 RGB differences. The two image learners share a hand-designed bank of 13 intensity, edge and neighborhood features. The task tests selection when the model can represent the requested edit.

### 48 fresh requests with the released game

**Selective replacement doubled the count from 19 to 38 of 48.** It won 19 paired requests, lost none and tied 29. The change was **+39.6 percentage points** (95% interval +27.1 to +52.1). At raw 1.00 it improved from 15 to 33. These are repeated training draws from two fixed image operators. The interval cannot tell us how many new concepts would improve.

| Trained learner | Sequential | Replacement | Full review | Exact teachers |
| --- | ---: | ---: | ---: | ---: |
| ParticleGAN, prismatic outlines / 24 | 5 | 19 | 20 | 24 |
| ParticleGAN, cyanotype tones / 24 | 14 | 19 | 19 | 24 |
| **ParticleGAN, both / 48** | **19** | **38** | **39** | **48** |
| ParticleGAN at raw 1.00 / 48 | 15 | 33 | 34 | 48 |
| Fast fit on the identical pairs / 48 | 25 | 44 | 44 | 48 |

The fast fit reproduced the size of the improvement while overestimating both absolute rates. Full review beat replacement on three requests and lost on two. The one-request difference has a wide interval (−6.3 to +10.4 points). The full-image test cannot separate the two review strategies. All 48 clean fits worked, including at raw strength. Zero of the 192 game fits passed for the wrong effect. Excess unwanted change fell from 1,657 to 532 of 3,072 test scenes with selective replacement.

Each method used the same 3,840 simulated renders across the 48 requests. The two reviewed methods also used 3,831 simulated image grades each. The exact teachers are a separate control. The 192 trained image fits took 48.5 CPU minutes in total. [Raw measurements](../../research/probes/teacher_hillclimb/results/field.csv) · [Paired results](../../research/probes/teacher_hillclimb/results/field.json)

![Two rows of gray drawings and their learned RGB edits. The upper row has cyan and magenta echoes. The lower row shows cyanotype tones.](../../research/probes/teacher_hillclimb/results/field.png)

From left to right, OFF, sequential, selective replacement, full review, learned from clean examples and the exact target. Each row shows the first test scene of the first request for that effect. Only the display clips RGB values.

**[Explore all 48 trials](../../research/probes/teacher_hillclimb/results/explorer.html)** using GitHub's Download raw file button, then open the HTML offline. Try prismatic request 2, where passing scenes go from 0 to 64 with replacement. Also try request 17, where replacement reaches 33 and full review reaches 64. Toggle Error ×4 to see the difference from the requested edit. The counts cover all 64 test scenes even while the viewer shows one.

## What happened on Anima?

We verified 279 neutral starts and 702 positive renders across five earlier collections. The [historical Studio rule](https://github.com/HyperGAN/anima-particle-sliders/blob/31f8d4ac993908b3b15f7f8aea5d1243abf300ab/research/vibe-regime/teacher_selection.py) picked the largest positive effect score that cleared its gates. Replaying the scores and adaptive floors recovered all 80 original pairs.

At the original effect floors **exactly 16 scenes per concept qualified**. There was room to choose another treatment of the same scene. Removing only the minimum positive score left 236 options in 141 scenes. We still required positive gain, OFF ≤0.35, passing structure on both images, quality ≥0.50 and match ≥0.50.

### Can a reader see the intended effect?

Three AI readings per image covered 236 positives and 141 distinct neutrals in shuffled order. The readers did not know the roles, choices or scores. A supplied the optional check. We [locked the choices](https://github.com/HyperGAN/particle-sliders/commit/db93a3ce8159da03e40f7919b0a7c0fc25fc3ea2) before combining the held-out grades. For a pair to pass, both B and C had to see a clearly successful positive and a readable OFF below clear.

The following counts use the broader pool. Each effect contributes 16 slots. Hindsight uses the held-out grades to find the best possible count under the one-per-scene constraint. Replacement was devised **after** seeing the other results.

| Requested effect | Original | Score winner | Winner with review | Selective replacement | Hindsight |
| --- | ---: | ---: | ---: | ---: | ---: |
| Moonprint cyanotype | 1 | 1 | 1 | 1 | 1 |
| Gravity reversal | 8 | 8 | 9 | 8 | 11 |
| Stained-glass irises | 2 | 4 | 4 | 3 | 4 |
| Prismatic motion echoes | 3 | 2 | 2 | 3 | 3 |
| Stained-glass sunlight | 11 | 7 | 8 | 15 | 16 |
| **Total out of 80** | **25** | **22** | **24** | **30** | **35** |

The score winner changed 23 pairs, adding four clear examples and losing seven. Full reviewed selection changed 27, adding six and losing seven. The simpler quality-adjusted gain ranked 23 clear, and a large weight on the extra reading ranked 27. At the original historical floors, the original, score winner, reviewed winner, replacement and hindsight counts were 25, 24, 25, 27 and 29 respectively. [Choices and held-out grades](../../research/probes/teacher_hillclimb/results/transfer.json)

B and C agreed on the exact grade for 328/377 images and disagreed on pass status for 16/236 options. B marked 21 iris images unreadable. C marked none. Unknowns counted as misses. Agreement between sessions of the same AI model can reflect shared mistakes.

### What did the seven replacements buy?

Within the same validity gates, rank clear pairs first, existing examples next and higher positive scores next. Break ties by proposal order. Keep one option per scene until 16 slots are filled. This retains every clear incumbent. Five of A's seven changes required relaxing the positive floor, including all four sunlight changes. The average stored sunlight match fell from 0.801 to 0.766. Its quality fell from 0.699 to 0.677.

This motivated a [separate paired inspection](https://github.com/HyperGAN/particle-sliders/commit/9303aa494caa69c0cbb30515f962b63d456ba3fc). Three new AI sessions saw all 87 distinct pairs, including the 73 unchanged pairs. They knew OFF and ON, with selection and previous grades hidden. Each vote required a readable OFF below clear, clear ON, the same scene and an intact image together. Require at least two such votes. The new inspection has a different baseline because seeing both images and using a majority changes the question.

| Paired check | Original / 80 | Revised / 80 |
| --- | ---: | ---: |
| Effect visible at ON and below clear at OFF | 34 | 38 |
| Scene preserved | 67 | 67 |
| Positive intact | 80 | 80 |
| **All conditions together** | **27** | **30** |
| All conditions, unanimous | 20 | 22 |

Four useful pairs entered and one left. Net gains were two in sunlight and one in gravity. One new sunlight positive showed the effect to all three readers but failed scene preservation for all three. The individual useful counts were 25→30, 25→28 and 32→34. Eighteen of 261 readings had an unknown. [Paired evidence](../../research/probes/teacher_hillclimb/results/paired.json)

**A cheaper way to make exactly these choices.** Inspect current examples first, starting with the highest positive score. Check ON first. Request an OFF grade only for a clear ON and reuse it within a scene. Skip candidates for scenes with a clear choice. Stop once 16 scenes are clear. Fill remaining slots from the original choices in score order. A replay needed **193 of 377 image grades** for A, 199 for B and 200 for C, always returning the same selection as full inspection. This measures readings under fixed labels. It does not include the separate evaluation audit or establish live latency. [Review cost](../../research/probes/teacher_hillclimb/results/economy.json)

All three [rotations](../../research/probes/teacher_hillclimb/results/replacement.json) of the selecting reader gave a positive change against the other two, 25→30, 25→31 and 23→29. They reuse the same images. The paired and individual protocols differed sharply on cyanotype, 9/16 versus 1/16 for the originals. The hindsight limit depends on the chosen reference. Check the rubric with people before interpreting it as a limit of the generator.

## The hill climb

### Choose from the same rendered images

The fast toy has a known requested response at four sites, plus protected channels. A candidate can make a partial edit, add a lookalike cue or damage something else. A small trained adapter must generalize to new scenes. We varied scene mix, localized versus global effects, score noise and the degree to which the reader rewards a lookalike. Two of the six conditions were absent from development.

The sequential baseline uses the shared [image admission policy](../../packages/particle-sliders-vibe/src/particle_sliders_vibe/teacher_admission.py). It takes qualifying examples in order and can lower its minimum after a batch without progress. All score rules can reuse the **same** scene attempts up to and including the final paid batch. Each scene costs one neutral and three positives. The 1,536 reserved requests cost 142,872 synthetic renders per method. Every method filled all requests in this comparison.

The [development search](../../research/probes/teacher_hillclimb/results/search.json) tried **189 distinct rules** on 256 requests. Each move changed one quantity. It maximized successful requests, breaking ties by passing scenes. With existing scores, 59 successes rose to 75, 78 and then 82. With an extra check the search reached 99. We [locked both rules](https://github.com/HyperGAN/particle-sliders/commit/99f1b95337b64791c075dad7fe96914a65cc1719) before testing.

| Select 16 examples | Working / 1,536 | Raw 1.00 | Passing scenes | Excess unwanted change |
| --- | ---: | ---: | ---: | ---: |
| Sequential | 121 (7.9%) | 94 | 40.1% | 53.4% |
| Random valid choice | 5 | 4 | 17.2% | 74.4% |
| Shuffled scores | 1 | 0 | 17.2% | 75.2% |
| Highest positive score | 147 | 83 | 36.7% | 58.0% |
| Gain × quality | 225 | 177 | 47.2% | 47.4% |
| **Winner with existing scores** | **315 (20.5%)** | **252** | **53.3%** | **41.2%** |
| Extra check given dominant weight | 227 | 162 | 52.7% | 41.3% |
| **Winner with an extra check** | **362 (23.6%)** | **284** | **58.5%** | **36.2%** |
| Exact teachers, feasibility control | 1,536 | 1,536 | 100% | 0% |

**With existing scores**, choose the strongest treatment per scene by `(ON − 0.5 × OFF) × quality + 0.5 × match`. Within each framing group, give the kth best scene a bonus of `0.10 / k`. Keep the 16 highest totals.

**With an extra visual check**, use `ON × quality + match + 0.25 × check` and a framing bonus of `0.50 / k`. The check is half the change in the ordinal effect grade, or zero if unreadable. Both rules enforce the hard gates first. Reviewing additional images costs extra even when rendering costs match.

The existing-score gain was **+12.6 percentage points** versus sequential (95% interval +10.9 to +14.5, 219 wins and 25 losses) and **+5.9** versus quality-adjusted gain (+4.3 to +7.5). It passed the [primary screen](../../research/probes/teacher_hillclimb/PROTOCOL.md#one-primary-measure). When readers systematically rewarded a misleading cue, every tested selection method failed all 256 requests even though clean teachers passed all 256. [Family results](../../research/probes/teacher_hillclimb/results/test.json)

### Check the result with the released game

The fast solver uses ridge regression. We trained the same small linear adapter with [ParticleGAN 0.20.0, Unified v22](../../packages/particle-sliders-core/CONDITIONAL-ENGINE-CONTRACT.md) for 96 updates on the first 24 reserved requests per family. The model received only its selected training pairs.

| Learner on the same 144 requests | Sequential | Gain × quality | Score winner | Reviewed winner | Exact teachers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast solver | 15 | 23 | 30 | 33 | 144 |
| ParticleGAN | 15 | 22 | 31 | 34 | 143 |
| ParticleGAN at raw 1.00 | 13 | 11 | 16 | 19 | 143 |

The score winner gained **11.1 points** over sequential (+6.3 to +16.7) with calibration. The added review gained 2.1 over the score winner (−2.8 to +6.9). The first difference transferred. This subset cannot reliably distinguish the latter two choices. [All 720 fits](../../research/probes/teacher_hillclimb/results/stock.json)

### Spend a fixed budget on more scenes

A second climb gave both sides 96 renders and the same final selection rule. The fixed plan renders all three positives for each of 24 scenes. The [chosen plans](https://github.com/HyperGAN/particle-sliders/commit/79c1ceb55632d9d8b090c8aff4f90c42ba26b3eb) cycle through framing groups. Move to the next scene as soon as a valid positive reaches 0.50 quality-adjusted gain. The reviewed plan also requires the extra reading to go from absent to clear. This second experiment used new seeds. Its gains cannot be added to the first.

| Working sliders | Existing scores, fixed → active | Extra review, fixed → active |
| --- | ---: | ---: |
| Fast solver, 1,536 new requests | 307 → 451 | 359 → 534 |
| Fast solver, same 144 as below | 29 → 45 | 34 → 52 |
| ParticleGAN, 144 | **38 → 35** | 38 → 50 |
| Prismatic outlines, 256 pixel requests | **153 → 134** | 240 → 241 |
| Cyanotype tones, 256 pixel requests | 251 → 247 | 255 → 256 |

On [the fast response task](../../research/probes/teacher_hillclimb/results/allocation.json) the gains were +9.4 and +11.4 points. The frame determines the correct response there, rewarding coverage. The same-seed [ParticleGAN comparison](../../research/probes/teacher_hillclimb/results/stock-allocation.json) gave −2.1 (−9.0 to +4.9) and +8.3 (+0.7 to +16.0). On [the pixel task](../../research/probes/teacher_hillclimb/results/pixels.json), where image content determines the edit, the score-only plan **lost 7.4 points** on outlines (−12.5 to −2.3).

At 75% of recorded Anima cost both sides could fill just three of five collections. Existing scores went from 16 to 17 clear pairs out of 80 slots. The extra check stayed at 18. Keeping the original scene order at full budget, early stopping saved 31/981 renders with existing scores and 15/981 with review. Both added one clear pair. These are [replays on available images](../../research/probes/teacher_hillclimb/results/replay.json). They cannot predict what an unrendered prompt would produce. **Keep generating alternatives** until the stop condition has stronger evidence.

### Test selective replacement on fresh requests

After the archived inspection we [froze another comparison](https://github.com/HyperGAN/particle-sliders/commit/7e3b2106377b75ab89aa057ab1634a0e68230d2d). We repeated the same-pool experiment on new random collections with the existing choices protected. The following counts all use one calibrated fit per complete request.

| New requests | Sequential | Selective replacement | Full rerank from scores | Full rerank with review |
| --- | ---: | ---: | ---: | ---: |
| Fast response toy / 1,536 | 123 | 265 | 314 | **375** |
| Released vector game / 144 of those | 14 | 29 | — | — |
| Fast prismatic outlines / 256 | 113 | 221 | 159 | **242** |
| Fast cyanotype tones / 256 | 199 | 229 | 205 | **242** |

Selective replacement improved the [fast response task](../../research/probes/teacher_hillclimb/results/confirm.json) by +9.2 points (+7.6 to +10.9) and the two pixel effects together by +27.0 (+23.2 to +30.7). Twelve incomplete prismatic collections counted as failures for both sequential and replacement. Full reviewed selection filled all twelve from the same renders and passed eleven. Full reviewed selection performed best on these fast toys. Selective replacement earned a native test because of the archived images.

On [the released vector game](../../research/probes/teacher_hillclimb/results/confirm-stock.json), 17 wins and two losses gave **+10.4 points** (+4.9 to +16.0). At the [untuned setting](https://github.com/HyperGAN/particle-sliders/commit/9a3244546aa418d4ca61a981fa313a75020ef293) the change was **+2.1 points** (−1.4 to +5.6). The fast toy at raw strength improved from 95 to 181 of 1,536, and the pixel tasks from 238 to 418 of 512.

## What should we try next?

Run **one native comparison on new requests**. Keep the incumbent, selective replacement at the historical floor, selective replacement at the relaxed floor and full reviewed reranking as separate arms. Give each access to the same rendered pool. Record render cost and the incremental number of visual grades. Rebuild the training targets for each selected pair. The archived alternatives lack the complete matched training inputs needed for this comparison.

Use the same base, held-out prompts, sampler, update budget, adapter and three or more paired training seeds. Count missing fits as failures. Freeze a deployable strength rule without access to the test references. Have blinded people judge the requested change, visible damage and preservation on finished outputs. Recheck OFF and 1× after export. The decision is whether more **new requests** pass on the first fit.

For concepts with little choice, check what people count as success before investing in a more elaborate ranking rule. For prismatic echoes, ask for visible trailing outlines on a moving subject and check that a colored edge alone cannot pass. For irises, test close views with visible eyes and reject eyewear as a substitute. Measure how often new scenes actually provide a clear pair before paying for training.
