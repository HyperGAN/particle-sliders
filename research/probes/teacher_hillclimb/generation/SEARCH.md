# How we chose the collection rule

[Results on the released trainer](../../../../docs/research/teacher-generation.md) · [Run these tests](README.md#search-on-cpu) · [Frozen plan](PROTOCOL.md)

**Start with a cheap fit whose target you know.** One request must
produce 16 pairs of a neutral scene and an edit. A single fit at
unadjusted 1× must then work on at least 52/64 new scenes and
at least eight of each group of 16. Each new scene needs 75–125%
of the desired change and at most 15% off-target change. An incomplete
collection counts as a failed request. Each neutral or edit costs one
render. Review time is separate.

A toy can tell us what a method needs to work. Here a synthetic proposal
can contain the right change, a convincing substitute and a change
elsewhere in the scene. We can tell an accurate cyanotype transformation
from a blue cast even if a crude reader cannot. For search we generate
[changes on drawings](../pixels.py) and reuse their pixel sums. This lets
us score a first fit without running a new training loop for every choice.

## How much can a prompt tell us?

There are six possible wordings. For a fraction of scenes in each
request, their order predicts edit quality. For the rest, the order is
random. We hide both the order and the fraction. One condition has
useful ordering on three quarters of the scenes. In another it carries
no information. In a third the best and worst prompts switch partway
through. In four of the five conditions we also draw patterns of
unavailable edits from the original archive. The
[simulator](simulate.py) holds the entire menu constant across policies.
The collector only sees the choices it paid for. This tests the value
of prompt feedback **given** different degrees of consistency. Real
images get a separate experiment.

## Which change won on the cheap problem?

A 96-render collection can buy 24 neutral scenes and three edits per
scene, or 32 neutrals and two edits per scene. Each plan can use 16 pairs.
A scene with three good edits still fills only one slot. That makes a new
scene especially useful when only a few scenes have a valid edit.

We ran each comparison on new draws. The two requested edits are
cyan and magenta motion echoes that follow a shape, and a cyanotype
mapping across the entire image. The learner sees 13 fixed features
including intensities, edges and neighboring pixels. They can express
both target functions exactly. The cheap solver works from sums of
pixel products and gets both clean controls right. The full trainer
receives 64 × 64 RGB change images on exactly the same selected pairs.

| Decision at 96 renders | Control → trial at 1× | Paired change in percentage points | Interpretation |
| --- | ---: | ---: | --- |
| [Adapt the wording](results/feedback-test.json) | 656 → 658 / 768 | +0.26 [−2.34, +2.87] | Little advantage over rotating prompts. On 256 requests where preferences reversed, 16 wins and 36 losses. |
| [Move retries to weaker scenes](results/retry-test.json) | 1,058 → 1,090 / 1,280 | +2.50 [+0.94, +4.06] | Helpful, below the five-point threshold. |
| [Buy more distinct scenes](results/breadth-test.json) | 1,044 → 1,109 / 1,280 | +5.08 [+2.97, +7.19] | 32 × 2 left no short collections. It recovered 71 successes from 90 short requests but lost six net on the others. |
| [Improve the rank on 32 × 2](results/agreement-test.json) | 1,099 → 1,253 / 1,280 | +12.03 [+10.31, +13.75] | All collections filled. The advantage came from which pairs trained the slider. |

The first row pools the three conditions with a persistent, helpful
wording. The others include two additional conditions with no stable
advantage or a reversal. These are different test sets. Adding the gains
would overstate what one recipe achieves. Intervals use 10,000 paired
resamples of whole requests within fixed conditions and effects.

### What the ranking learned

A vivid example can depict the wrong change. To check the edit itself,
estimate a small linear filter from each paid pair. Compare what it does
to what the other scenes' filters do on the same bank of neutral images.
Leave the candidate's entire scene out of the comparison so a second
edit of that scene cannot certify it. This measures whether the change
recurs across scenes. A recurring mistake can also pass.

The winning [rank](results/agreement.json)
weights a separate effect check and a close match heavily. Its score is
`ON × quality² + 4 × match + 2 × review − 2 × direction distance`.
The review is half the grade gain, zero for an unreadable image.
Give each framing group a diminishing bonus of 1, ½, ⅓ and so on.
Pick only hard-valid teachers, at most one per scene. The search dropped
the amplitude penalty. A separate ranking using only scores kept
quality to the first power. To isolate direction, remove only the last
term while leaving the square in place.

| Reading supplied to the rank | Original | Scores alone | Exact rule without direction | Full rule | Extra from direction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Targeted | 1,099 | 1,238 | 1,242 | 1,253 | +11 |
| Coarse, shared with ON | 789 | 835 | 843 | 1,121 | +278 |

All columns use the [same 1,280 requests](results/ablation.json).
The targeted check can use the regions where the requested edit belongs.
The coarse check thresholds the positive score again. Comparing edits
across scenes helped most when the two readings made the same mistakes.
Whether a simple RGB descriptor captures the desired concept is a
separate question. A global color change is much easier to describe
this way than floating objects or stained glass inside irises.

## How to recover a short collection

When the system needs 16 distinct teachers and a short collection always
fails, it can postpone optional renders without risking a request that
would already succeed. Give every candidate a stable noise seed and ID.
Assume a fixed schedule with a known validity check per paid candidate.
Keep the same ordered choices and training seed on complete requests.

1. Walk the normal schedule. Pay for each neutral, including rejections.
   Once a scene has one valid edit, reserve the cost of its remaining
   attempts. Continue counting those attempts against the budget.
2. Count the scenes that have a valid edit. A reserved attempt can only
   improve a scene that already has one. This count is therefore exactly
   what the full schedule would deliver.
3. At 16 or more, render all reservations and run the original selector
   in its original order. Below 16, try new scenes or extra edits of
   failed scenes until filled or out of opportunities. Restore any
   remaining reservations in order.

In the [implementation](rescue.py),
24 × 3 can borrow the eight extra starts from 32 × 2. The latter can try
the third edit on an unsuccessful scene among the first 24. The
guarantee concerns the set of **complete** baseline requests. If scoring
changes with batch order, a method trains on short caches, or stopping
the current batch changes future seeds, this argument no longer applies.

[On 1,024 new simulated requests](results/rescue-toy.json),
half with much heavier failures, 24 × 3 gained 69 complete collections
and **21 working sliders** (414 → 435). The wide plan with the better
rank gained 33 collections and **four working sliders** (505 → 509).
Every original full selection stayed identical. Even a guaranteed
improvement in fill can deliver little if the extra pairs teach the
wrong edit.

## When can we spend less?

Each test kept the same 32 starts. If the first edit was invalid, we
always paid for the second. Each row used fresh draws and the same
full-cost comparator on those draws. The screen requires at least 10%
savings, a paired lower bound above −2 points and no condition losing
more than five points. All numbers below count changes in working
sliders out of 2,560 paired requests per reading.

| Rule | Mean renders with a targeted check | Targeted change | Coarse change |
| --- | ---: | ---: | ---: |
| [Good grade, match ≥0.90](results/saving-test.json) | 88.41 | −2 | −41 |
| [Skip ten strong repeats](results/trim-test.json) | 86.00 | −28 | −45 |
| [Let the threshold vary](results/flex-test.json) | 83.69 | −2 | −215 |

The first method missed the savings target. No fixed cut passed the
development limits for both readers, so the middle row tests the
prespecified fallback. The last search was specific to a targeted
check. It passed 2,520 requests, down from 2,522 at full cost (99%
paired interval for the change −0.31 to +0.12 points). It saved 12.8%
of renders. It gave up 8.40 points when the grade merely repeated
the positive score. The shortcut requires the targeted check.

The [flexible rule](flex.py)
skips a second edit when a valid first edit gains two grades. With a
one-grade gain, require match ≥0.95. Reduce this floor by 0.03 per valid
first attempt beyond 22 in the batch. A two-grade gain still has to
clear the ordinary 0.50 match gate. The extra cost of a targeted check
matters in a live workflow. The experiment counts renders only.

## How can ten retries help?

Suppose each scene needs the same transformation. A dark halo that
appears on five of the positives might be an accident. A colored
outline that appears in the same place relative to the subject
across most scenes could be part of the requested edit. Estimate
the change separately, then ask what the estimates have in common.

1. Pay for 32 neutrals and one edit per scene. If fewer than 16
   scenes pass, try the second wording on failed scenes until 16
   qualify or the supply runs out. This is the **minimum** plan.
2. For the **ten-retry** plan, if the minimum needed fewer
   than ten second attempts, spend the difference. Retry the weakest valid edits first. Use
   failed scenes after that. The **full** plan buys both edits on
   every scene. All three plans re-rank the options actually paid for.
3. Fit a linear filter from the observed change in each of 16 chosen
   pairs. Take the median of each coefficient. On the bank of those
   16 neutral images, scale the resulting filter to the median
   response magnitude of the individual filters. Limit the multiplier
   to 0.5–1.5. Apply this common filter to each chosen neutral to
   obtain the target for the final fit.

The median is a strong assumption. If the effect should depend on
the scene in a way that these features cannot describe, this can
erase the desired change. Recurring mistakes can survive. The
estimated filter can itself be applied to a drawing. We also score
that option before any second fit.

### Where the price came from

On 320 development draws with two kinds of review, the
[60-way search](results/consensus.json)
chose the median without a further penalty for variable coefficients.
At 64.07 renders the ordinary direct fit passed **915** of 1,280
fresh requests under targeted review. Pooled least squares gave the
same count. The median improved that to **1,149**. With 96 renders
ordinary agreement reached **1,260** and the median **1,277**.
[Rotating the feature coordinates](results/consensus-test.json)
before taking the median cut the minimum plan to **1,078**, even
though the available images were identical. The coordinates matter.

That gap motivated a [48-rule search](results/middle.json)
on another 320 requests. The ten-retry plan and one twelve-retry
plan both gave 315 targeted and 304 coarse successes. Ten won on
passing scenes (39,744 vs 39,697). It also spent less. It was both
the best fixed count and the overall winner, so its results appear
twice in the
[test data](results/middle-test.json).
Each column below has 2,560 fresh draws, shared by all rows.

| Collection and training target | Mean renders | Targeted review | Coarse review |
| --- | ---: | ---: | ---: |
| Minimum, median | 64.09 | 2,297 | 2,173 |
| Random placement of the extra attempts, median | 74.02 | 2,464 | 2,334 |
| Ten retries, direct | 74.02 | 2,413 | 2,008 |
| **Ten retries, median** | **74.02** | **2,523** | **2,426** |
| Full, direct | 96 | 2,524 | 2,247 |
| Full, median | 96 | 2,551 | 2,503 |

At **22.9% lower render cost**, ten retries plus the median gave
21 wins and 22 losses against full direct under targeted review.
The difference was −0.04 points [−0.55, +0.47]. With coarse review
it won 224 and lost 45 (+6.99 points [5.78, 8.20]). At the same
price, prioritizing weak valid attempts beat random placement by
2.30 points and 3.59 points respectively. The most successful plan
still spent 96. Switching from **full median** to ten retries cost
28 and 77 successes. The comparison with full direct would hide
that tradeoff.

### What if 74 is a hard limit?

The ten-retry rule is a floor on second attempts. If 16 distinct
scenes still have not qualified, it can keep trying up to 96 renders.
In the [2,560 paired requests](results/middle-test.csv), 2,552 cost
exactly 74 and eight cost 75–84. Only three of the eight yielded a
working slider per reading.

The [collector](collect.py) now accepts a hard limit of 74. We
replayed every overrun and 20 ordinary readings. In each overrun the
first 74 calls were identical and fewer than 16 teachers qualified.
The capped plan must score zero there. All other selections stay
unchanged. This gives **2,520** targeted successes and **2,423**
coarse successes under the hard cap. This is an after-the-fact cost
check on the same fast test. The original comparison above includes
the extra renders and the three successes.

## How fast was the search?

The [matched timing](results/timing.json) covers 960 attempts on the
same CPU workload. The cheap fit used **46.99 CPU seconds**. Running
the released trainer on the same 16 example slots took **13,905.18
seconds**, about 296 times as long. Both include 20 process starts,
making proposals, selecting teachers and exporting the fit. Both keep
short collections. Neither includes scoring the exported parameters
on held-out drawings. These are sums of CPU time on a shared machine.
Elapsed time depends on contention and parallelism. The ratio does
not apply to rendering a new image with a diffusion model.

| Work with the cheap solver | CPU seconds |
| --- | ---: |
| [Search the ordinary rank](results/agreement.json) | 30.37 |
| [Search 60 ways to produce a shared target](results/consensus.json) | 9.46 |
| [Search 48 retry schedules](results/middle.json) | 36.61 |
| [Check the schedule on 2,560 draws for both readers](results/middle-test.json) | 100.65 |
| [Select a forecast from earlier training errors](results/uncertainty.json) | 42.56 |
| [Make 1,680 forecasts on new requests](results/predictions.csv) | 10.79 |

All six timings include their scoring or prediction work. The first
is a rerun. The others are the original commands. The forecast uses
already fitted examples from the earlier game trials. Their training
cost is separate.

## What happened when we trained on the cheaper selections?

Two rules saved at least 10% on their separate fast tests under
targeted review. We [tested them on the game](results/budget.json)
without changing how any of the 16 pairs were used for training.
The same 240 requests as the main ranking experiment each had
enough teachers under all three schedules.

| Schedule | Mean renders | Fast at 1× | Game at 1× | Game wins / losses against full |
| --- | ---: | ---: | ---: | ---: |
| Full, 32 × 2 | 96 | 234 | 202 | — |
| Skip ten repeats | 86 | 230 | 190 | 7 / 19 |
| Vary the threshold | 83.63 | 233 | 194 | 5 / 13 |

Skipping ten second attempts cost **5.00 points** [−8.75, −1.25]
and varying the threshold cost **3.33 points** [−6.67, 0].
Both fell short of the two-point margin. Their largest losses were
in the same condition. When prompt order carried no information, the
game produced 21 working outline sliders in 24 requests at full cost.
Skipping ten gave 14 and the variable threshold gave 16. The
[actual render counts](results/budget-cost.csv) for the latter ranged
from 68 to 95. Neither changed which scenes were eligible.

### Predicting a change is harder than predicting a tie

[The matched comparison](results/forecast.json)
asks if the paired 95% interval for the full effect minus the
fast estimate fits strictly between −5 and +5 percentage points.
The table includes every preselected contrast. A right call requires
predicting both that the game outcome changes and in which direction.
Calibrated outcomes do not enter.

| Change | Fast, points | Game, points | Interval for game minus fast | Right calls among changed outcomes |
| --- | ---: | ---: | ---: | ---: |
| New 32 × 2 rule vs original 24 × 3 | +17.50 | +22.92 | [+0.42, +10.42] | 29 / 57 |
| Buy 32 × 2 only | +4.58 | +4.17 | [−6.67, +5.83] | 17 / 48 |
| Rerank the 32 × 2 pool | +12.92 | +18.75 | [+0.42, +11.25] | 17 / 51 |
| Reassign retries on 24 starts | +1.67 | +2.08 | [−4.17, +5.42] | 8 / 29 |
| Add only direction, targeted check | +0.83 | +3.33 | [−1.25, +6.25] | 0 / 20 |
| Add only direction, coarse check | +21.67 | +20.83 | [−10.00, +7.50] | 11 / 27 |
| Skip ten repeats | −1.67 | −5.00 | [−7.50, +0.83] | 0 / 26 |
| Vary the threshold | −0.42 | −3.33 | [−6.25, +0.42] | 0 / 18 |

None cleared the accuracy requirement. For example, the toy called
a tie correctly on **218 of 240** draws in the targeted direction
test. It missed every actual change. A high overall agreement rate
can be misleading for hill climbing.

### Could earlier errors help?

We [revisited the same eight misses](results/backtest.json)
after seeing them. For each prompt condition, hide both edits and
all the game results for that condition. Choose among 15 models
on the remaining four conditions using only the first three
collection plans. A model adds one measured training error from
each of 24 earlier draws to the fast target estimate. Its prediction
is the fraction that would pass. A separate control uses past
frequencies for an edit and the fast pass or fail.

Every fold selected the model matching both the fitted edit and
the size of the training error, with no rescaling. The
[paired bootstrap](backtest.py) repeats that choice on every
resample. Three comparisons met the five-point tolerance with this
correction. Only the retry comparison did so with the frequency
estimate.

| Change | Corrected estimate | Game minus estimate, 95% interval |
| --- | ---: | ---: |
| New 32 × 2 rule vs original 24 × 3 | +27.27 | [−8.21, −0.57] |
| Buy 32 × 2 only | +5.59 | [−5.87, +2.97] |
| Rerank the 32 × 2 pool | +21.68 | [−7.10, +1.16] |
| Reassign retries on 24 starts | +2.76 | [−3.91, +2.66] |
| Add only direction, targeted check | +4.60 | [−4.76, +2.08] |
| Add only direction, coarse check | +28.82 | [−13.33, −2.57] |
| Skip ten repeats | −2.66 | [−6.16, +1.63] |
| Vary the threshold | −1.96 | [−4.48, +1.82] |

The correction overshot the combined gain of 22.92 points. A
forecast accurate within five points could still miss a loss
large enough to matter at the two-point savings threshold. The
[price experiment](results/uncertainty-test.json) has separate
draws and predictions recorded before those fits started.

### Did a smaller version of the same game do better?

For a [second proxy](packed.py) we compressed 4,096 feature
rows and their corresponding RGB changes to 16 rows per scene.
The linear predictions and target changes retain their dot products
within a scene. The axes of two different scenes may now represent
different things. Interactions across samples, noise and penalties
can also change. We used the released packed domain, the same
128 updates and the original full-resolution test drawings.

| Change | Compact gain | Full gain | Full minus compact, 95% interval | Right calls among changes |
| --- | ---: | ---: | ---: | ---: |
| New 32 × 2 vs original 24 × 3 | +10.83 | +22.92 | [+6.67, +17.50] | 16 / 57 |
| Buy 32 × 2 only | +4.17 | +4.17 | [−6.25, +5.83] | 10 / 48 |
| Rerank the 32 × 2 pool | +6.67 | +18.75 | [+6.25, +17.92] | 5 / 51 |
| Reassign retries on 24 starts | +1.25 | +2.08 | [−4.17, +5.83] | 4 / 29 |
| Add only direction, targeted | 0 | +3.33 | [0, +6.67] | 0 / 20 |
| Add only direction, coarse | +13.33 | +20.83 | [−1.67, +16.69] | 2 / 27 |

[All 1,680 comparisons](results/packed.json) used the same
teacher choices as their full-resolution counterparts. The compact
version passed all 240 clean controls and never passed for a wrong
effect. Still, only 174 of 240 pass decisions on the original
24 × 3 plan agreed with full training. On the new 32 × 2 plan,
203 of 240 agreed. Both missed the 95% requirement. In the second
row, even the **exact same average effect** hid different decisions
on individual draws.

[The matched 960 attempts](results/packed-time.json) took 8,432 CPU
seconds, below 13,905 but short of the twofold speed target. This
method cost about 179 times as much as the fast linear fit and
gave a less accurate estimate of the main effect.

## How many game fits do we need?

**Use earlier errors.** For each cheap fit, simulate 24 possible
game fits by adding errors observed in the earlier study. Match
them using the estimated edit and how closely it fits the training
images. Choose how to match on 720 earlier training attempts.
[Freeze the probabilities](results/predictions.csv)
before starting the fresh runs. A predicted 18 successes in those
24 simulations gives the new fit a 75% chance of working. A
separate baseline uses frequencies for the same effect and
cheap pass or fail.

The [forecast](results/uncertainty-test.json)
made better probability estimates for individual fits with targeted
review. Its Brier score, the average squared error for a binary
outcome, fell from 0.134 for hard yes/no predictions to 0.106. Simple
frequencies scored 0.122. With coarse review, simple frequencies
won (0.123 versus 0.180 using historical errors).

This forecast was a poor guide to the **choice**. At ten retries
with a median target it predicted a gain of 6.25 points over full
direct. The measured change was −1.25. The 95% interval for the
discrepancy was [−11.62, −3.54]. On outlines alone it expected
almost 80/80 to pass with ten retries, against 58 observed.
The earlier errors came from different teaching targets.

### Could we check half as many pairs?

For the 160-request comparison of ten retries against the full
direct fit, we [assigned 80 pairs](results/sample.csv)
to a smaller test before training. Run both fits for the 60 most
uncertain predictions. Take 20 random pairs from the other 100.
Correct the cheap estimate using each observed error once in the
first group and five times in the second. Each error contributes once
on average. If the forecast is poor, the correction can be noisy.
We ran all 160 to measure the error of this procedure.

| Method | Estimated change, points | Error on this draw | RMS error across possible samples |
| --- | ---: | ---: | ---: |
| Uniform sample | +3.75 | +5.00 | 2.51 |
| Eight from each of ten conditions | −2.50 | −1.25 | 2.51 |
| Uniform sample with correction | +0.99 | +2.24 | 2.26 |
| Prioritize uncertain pairs | −0.63 | +0.63 | 2.17 |
| Prioritize and correct | +0.05 | +1.30 | **1.76** |
| All 160 | −1.25 | 0 | 0 |

The [combined procedure](results/sample.json)
met the planned precision criterion. On this particular draw,
priority alone got closer. We used the [finite-population variance](sample.py)
of the measured errors to calculate the root mean squared error
over repeat samples of this **fixed panel**. Only 20 pairs were
random under the priority plan. The forecast predicted zero
change on all 20. Accounting for the unsampled forecasts then
moved the estimate by +0.68 points.

In a new search this could halve the paired training runs.
It still requires forecasting the entire panel and can miss an
individual condition's worst failures. It gives no uncertainty
estimate for a new effect or a different training recipe.

### When is it safe to stop?

**Twenty ties leave room for a surprise.** In the first panel, all
20 randomly checked pairs from the remaining 100 tied. Yet we could
only narrow the average change over the 160 requests to between
**−10.63 and +9.38 points**. The earlier estimate of typical error
used every result. This [check](stopping.py) uses only the results
available so far.

We [planned](results/stopping-plan.csv) two looks at the average,
first after buying half the paired fits and then after three
quarters. Stop if the interval lies within five points of the
corrected estimate. Otherwise finish all the fits. On the original
[160 requests](results/stopping-prices.json) the next 40 random pairs
also tied. By then the interval had narrowed to **[−2.50, +1.25]**
and the estimate was +0.01. The full value was −1.25. This is a
retrospective illustration. We set the second sample and the stopping
rule after seeing the price experiment and before training on
[320 strength requests](results/stopping-strength.json).

**How can an interval work without a model of the training error?**
Suppose the remaining pool of 100 contains exactly ten wins, two
losses and 88 ties. We can count all ways to draw the 20 without
replacement and compute the probability of each combination of
win, loss and tie counts. For this proposed population add up
probabilities no larger than that of the observed counts. Reject
it if this sum is at most one in 40. Repeat for every possible
population. The [implementation](stopping.py) uses integer counts,
including every tie in probability. Add the exact net wins in the
certainty group and take the smallest and largest average changes
left. Repeat with the larger sample if needed.

At each look the chance of rejecting the true population is at
most one in 40. Across the two looks it is at most one in 20,
even when the second look depends on the first. This gives at
least 95% coverage for the **fixed panel**, conditional on the
priority list and forecasts, under simple random sampling of the
remainder. The point estimate can be biased after stopping.
[Try the callback](README.md#when-to-stop-a-paired-comparison).

**A limitation of this particular interval** is that the first look
always continues. We checked [every possible first sample](test_stopping.py).
For all 231 triples on the smaller panel and all 861 on the larger,
at least two retained populations gave average changes over ten
points apart. No estimate can be within five points of both. The
earliest possible stop here is three quarters. That leaves a
quarter of the paired fits to save.

### Can we stop sooner when few pairs change?

**Count how many untested results could matter.** On a panel of
160 requests, even eight missed wins would alter the answer by
only five points. The same applies to any mix of eight wins and
losses. In a [second test](remaining.py), divide the observed net
wins by the **entire panel size**, treating the unchecked pairs as
ties. Stop once there is a sufficiently small risk of leaving
more than eight changes behind. On 320 requests the corresponding
limit is 16 changes.

First, buy paired fits for requests where the cheap predictions
suggest the trainers will disagree. Randomly order the remaining
requests and work through them. The more changes appear, the longer
the required audit. The only information the stopping rule needs
from this random sample is how many pairs changed.

The cheap forecasts set the priority list. If they give the two
plans chances p and q, estimate disagreement as p(1−q) + q(1−p).
Try reserving zero, one, two, three or four eighths of the budget
for the highest of these scores. Predict the average number of
fits needed for each priority list, pretending the outcomes are
independent. Choose the lowest. A poor independence assumption
could waste fits. It cannot make the error guarantee too optimistic.

| [Earlier price comparison](results/remaining-prices.json) | Priority pairs | Pairs used / 160 | Mean pairs needed | Estimate, points |
| --- | ---: | ---: | ---: | ---: |
| Random order only | 0 | 115 | 118.34 | 0 |
| Previous uncertainty order | 60 | 88 | 99.76 | −0.63 |
| Predict disagreement | 20 | 113 | 104.44 | −1.25 |
| Full panel | — | 160 | 160 | −1.25 |

Both ranked plans beat random order on expected cost. The previous
uncertainty list did better here than the new one. The latter
guessed it would need only 77 pairs on average. Its last two
untested changes happened to cancel on the recorded draw. These
figures reuse the 160 development requests. The separate
[320-request test](results/remaining-strength.json) uses the
[order fixed before training](results/remaining-plan.json).

**Why does the guarantee survive repeated checks?** Given M random
positions and K changes, all ways of placing the K changes among
the M positions are equally likely. Suppose the rule has now
seen x changes. Pick the earliest allowed stopping point at which
the risk of leaving more than the limit unseen is acceptable.
The calculation includes every way the audit could already have
stopped. Count the prefixes that first stop here by subtracting
the strings that already stopped from all prefixes with x changes.
Multiply by the number of ways to place the remaining changes in
the untested positions. The [implementation](remaining.py) repeats
this count over all possible K and requires the risk to be at most
5% for each one. The same counts give exact mean costs conditional
on K. We [checked them](test_remaining.py) independently by extending
surviving prefixes one step at a time and by brute force on small
panels.

The estimate can be biased towards a tie. The guarantee concerns
the chance of exceeding five points of absolute error under the
random draw, for **one prespecified comparison**. It does not apply
conditionally on stopping at a particular cost. All outcomes were
purchased to verify the predicted savings.
