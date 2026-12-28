# Which changes survived the next test?

[Recommendations](../../../../docs/research/teacher-generation.md) · [Cost and coverage](FEWER.md) · [Try the collector](README.md)

**Start more scenes and select pairs that preserve the subject.**
On two drawing tasks, changing how we spent 96 renders and selected
16 teaching pairs took first-try success from **147 to 202 of 240**
requests. The same collection with the old ranking got 157. A
second comparison on fresh draws improved **94 to 138 of 160**.

The first experiments tested collections by training
directly on the paid pairs. The [later comparison](FEWER.md#how-much-does-selection-add-with-the-same-teaching-method)
gives each ranking the better teaching method. We also
[cut the number of purchases](SPARSE.md)
and tried [forecasting much larger changes](FORECAST.md).
This chapter follows the earlier decisions and their
replications in order.

A fast linear fit ran **296 times faster** than the released
training game. Use it to compare many ideas on these tasks.
Check the finalists with the actual trainer, counting short
collections and failed runs. The toy overestimated the old plan and
understated how much the new one helped.

[Try the collector](README.md#try-the-three-prices-on-a-new-collection) · [Replay the results](README.md#recalculate-from-the-public-data) · [Search details](SEARCH.md) · [Print study](PRINTS.md) · [Anima audit](ANIMA.md)

## What counts as a working slider?

A request asks for either two colored trails following a drawn shape or a
cyanotype transformation across the image. Its 16 teachers must come
from distinct scenes. A teacher pairs an unedited scene with a proposed
change. The collector sees the examples it pays to render. The scorer
knows the exact answer.

- Train once. At **raw 1×** require 52 of 64 new drawings to pass,
  including at least eight of 16 in each framing group. A short
  collection counts as a failure. A scene needs 75–125% of the
  requested change and at most 15% unwanted change. We measure both
  relative to the length of the desired RGB change.
- Compare plans on the same requests, proposals, evaluation drawings
  and training seeds. The released game is ParticleGAN 0.20.0, Unified
  v22. It receives full 64 × 64 RGB changes and 128 updates per fit.
  The fast alternative solves regularized least squares on the same
  13 neutral-image features. Both can express the two intended edits.
- The [earlier study](../../../../docs/research/teacher-construction.md) used a separate calibration
  panel to set strength. A creator may lack the correct targets for
  that step. Here we report calibration separately. OFF must be exact.

Intervals are paired 95% bootstrap intervals from 10,000 resamples
within each combination of edit and proposal condition. The five
conditions vary how often prompts help and how often attempts fail.
These intervals measure variation across draws from a shared image
bank. There are two operators, regardless of the number of fits.
The [protocol](PROTOCOL.md)
records the sequence of decisions. Related comparisons share data.

## What mattered at the same cost?

A 96-render request can pay for three edits of each of 24 neutral
scenes, or two of each of 32. Multiple good edits of a scene still fill
only one slot. The simple way to get more complete collections is to
try more scenes. The harder question is what those examples teach.

| Collection and selection | Full sets | Fast at 1× | Game at 1× | Game with calibration |
| --- | ---: | ---: | ---: | ---: |
| Original 24 × 3 | 224 | 192 | 147 | 179 |
| Reassign retries on 24 starts | 230 | 196 | 152 | 181 |
| Original rank on 32 × 2 | 240 | 203 | 157 | 191 |
| Fallback on short 24 × 3 collections | 240 | 203 | 150 | 189 |
| New scores on 32 × 2 | 240 | 231 | 198 | 219 |
| New rank without the direction term | 240 | 232 | 194 | 220 |
| **New rank on 32 × 2** | **240** | **234** | **202** | **226** |
| Exact teachers as a control | 240 | 240 | 240 | 240 |

Each column counts requests out of 240. The
[original comparison](results/game.json)
required five percentage points gained, a positive lower bound and no
condition losing over five points. Buying more starts alone missed it.
There were 29 wins and 19 losses, +4.17 points [−1.67, +9.58]. Eight
wins came from the 16 requests with too few teachers in the original.
Among the other 224, there were 21 wins against 19 losses.

**Why did 83 still fail with complete collections?** Excess unwanted
change alone ruled out 82, including all 69 misses on the thin outlines.
Each exceeded the limit on at least 13 scenes. Those counts are
available in [raw_damage](results/game.csv).

**Choosing better examples made the larger difference.** On the
same 32 × 2 pools, the [new rank](results/ranking.json)
favored a close match, a separate check for the requested effect
and a change that recurred on other scenes. It improved all ten
conditions. There were 48 wins and three losses, **+18.75 points
[+13.75, +23.75]**. Working outline sliders rose from 51 to 87
out of 120, cyanotypes from 106 to 115. Scenes with excess change
fell from 4,885 to 2,225 out of 15,360.

The combined move from 24 × 3 to the new 32 × 2 rule gave 56 wins
and one loss, **+22.92 points [+17.92, +27.92]**. Of these wins,
45 came from requests that already had enough teachers. The
[fixed fallback](results/rescue-game.json)
saved three of the 16 short requests at 1×, all cyanotypes. The
cheap fit predicted 11. The fallback defers spare attempts and
reassigns them only for requests that would have failed.

**When is it worth comparing the edits across scenes?** With a
separate targeted check, the simpler scores got to 198. Removing
only the direction term from the new rule gave 194. The interval
for adding it back included zero (+3.33 points [0, +6.67]).
Under a coarse check that repeats the positive score, adding it back
took the game from **47 to 72 out of 120** (+20.83 points
[+14.17, +28.33]). These 120 requests are a subset of the original
240. [How the rank works](SEARCH.md#what-the-ranking-learned).

## How much does another render buy?

A wider menu and a better score still leave two problems. A faint
version of the requested effect may need another attempt. A clear
effect may come with an accidental change in the same image. We
tested whether we could address both for less than 96 renders.

1. **Minimum.** Buy 32 neutrals and one edit of each. If fewer than
   16 scenes qualify, retry failed scenes until 16 qualify or every
   second attempt is spent.
2. **Ten retries.** Start the same way. If fewer than ten second
   attempts were necessary, fill the rest of the batch by giving
   priority to the weakest valid edits, then to remaining failures.
   Submit the chosen batch in scene order.
3. **Full.** Buy both edits of all 32 neutrals.

Rerank paid options at each price and take the top 16 distinct scenes.
**Direct** training uses the actual change in each selected pair.
For the **median**, estimate one linear filter per pair. Take the
median of each coefficient and scale the result toward the median
magnitude. Apply the same filter to each selected neutral to create
its training target. These tasks have a single, shared answer across
scenes. This step can erase real variation on tasks that lack one.

The [fast search](SEARCH.md#where-the-price-came-from)
tried 60 ways to estimate a shared change and 48 ways to spend
retries. On its separate 2,560-request test, ten retries with
the median passed **2,523** times, one behind full direct. Full
median reached **2,551**. The ten-retry plan averaged **74.02**
renders. A [strict cap at 74](SEARCH.md#what-if-74-is-a-hard-limit)
would have cost another three successes.

### Testing those prices with the released trainer

The 160 new draws used the same ten combinations of task and
prompt condition, 16 per combination. The minimum and ten-retry
plans each had to save at least 20% against full direct. To count
as keeping its performance, the lower bound on their gain had to
exceed −2 points and no condition could lose over five points.
**One loss in 16 is already 6.25 points.** The second reading,
using only a coarse check, reran the first eight per condition.

**The original gain repeated.** On these fresh requests, the original
24 × 3 gave 94 successes. At the same 96-render price, agreement on
32 × 2 reached 138. There were **44 wins and zero losses**, a gain
of **27.50 percentage points [+21.25, +33.75]**. Working outline
sliders rose from 30 to 63 out of 80 and cyanotypes from 64 to 75.
The fast solver predicted 31 wins. Only 22 of those were wins on
the released game. All 160 fits on exact teachers passed.

**The minimum price went too far.** At 64.04 renders, using the
median instead of direct targets raised [the count](results/consensus-game.json)
from 78 to 108, with 33 wins and three losses. The gain was 18.75
points [+12.50, +25.00]. One condition lost a single request,
missing the worst-group requirement. Pooling ordinary regression
gave 79. The median beat pooling by 18.13 points [+11.88, +24.38].
Still, full direct won 32 and lost only two against the minimum
median. Twenty-six of the 30 net losses at the lower price
came from the outlines.

**Ten second attempts recovered most of the loss.** Moving from
minimum to [ten retries](results/middle-game.json)
with the median gained 28 working sliders, **108 to 136**.
Full direct got 138 and full median reached **146**. All the clean controls passed and
there were no wrong-effect passes at either strength.

![Working sliders by collection plan, with a paired comparison of the methods on the same requests.](results/budget.svg)

At **22.9% lower cost**, the ten-retry median won seven and
lost nine against full direct. The net loss of 1.25 points looks
small. The interval of [−5.63, +3.75] and a 12.5-point loss in
one condition both failed the cost test. Against the full median
it won five and lost 15, a difference of −6.25 points
[−11.88, −1.25].

At full price changing just the direct targets to the median gave
**13 wins and five losses**, +5.00 points [0, +10.00]. One
condition lost 12.5 points. This comparison also missed its
threshold. On the 80 with coarse feedback, the change was
**57 to 68**, +13.75 points [+5.00, +22.50] with no net loss
in any condition. Those requests overlap the primary comparison.

### Which part earned its keep at 74 renders?

**Both the choice of retries and the shared target helped.**
We used the same 160 requests in a [four-way comparison](results/factorial.json).
The 80 coarse repeats use a less informative score. Every option
cost exactly 74 renders on these requests. Each placement uses
the same 16 chosen pairs for both targets.

| Where to retry | What to teach | Fast / 160 | Game / 160 | Coarse fast / 80 | Coarse game / 80 |
| --- | --- | ---: | ---: | ---: | ---: |
| Random | Actual edits | 137 | 101 | 66 | 40 |
| Weakest valid first | Actual edits | 151 | 117 | 72 | 47 |
| Random | Median | 154 | 122 | 79 | 58 |
| **Weakest valid first** | **Median** | **159** | **136** | **79** | **61** |

Starting with the bottom row, removing one change at a time
shows how much each contributed to the final result.

- **Target.** The median beat the actual edits 21 times and lost
  twice. The net gain was 11.88 points [6.88, 17.50]. The fast
  learner predicted 5.00.
- **Retries.** Directing them to the weakest valid edits first
  beat a random order 16 times and lost twice. The net gain was
  8.75 points [3.75, 13.75]. The fast learner predicted 3.13.

Neither comparison lost ground in any condition. The wider
97.5% intervals for these two tests were [5.63, 18.13] and
[3.13, 15.00] respectively. Under random placement the median
helped by 13.13 points. With actual edits the chosen placement
helped by 10.00. We could not pin down an interaction between
the two changes (−1.25 points [−7.50, +5.00]). Comparing the
bottom row with the top directly, we saw **36 wins and one
loss**, +21.88 points [15.63, 28.13].

**Inspect a win or a loss.** Download the
[self-contained comparison](results/budget.html)
using GitHub's download button and open the file in a browser.
Choose two plans, select a request where they disagree and switch
between test drawings and the examples used to teach the edit.
The page runs offline. The [live collector](README.md#try-the-three-prices-on-a-new-collection)
implements the three schedules with a callback for each purchase.

## What changes inside a teaching pair?

A pair can have a good subject match and still teach the wrong change.
In the first row below, the paid image adds color **inside** the shape.
We want two thin trails **outside** it.

![Gray drawings, the paid edits, the proposed shared targets, the desired edits and their magnified errors on the outline and print tasks.](results/teachers.png)

These are the largest adjustments by RGB distance on the first
ten-retry request for each effect. The last two columns amplify
absolute errors fourfold. Across [all 2,560 selected examples](README.md#recalculate-from-the-public-data)
under targeted review, the median reduced relative RGB error on
**2,087** and increased it on **473**. Median error fell from
16.6% to 8.2% of the magnitude of the desired change. This
describes the teaching images. The held-out tests score the resulting
sliders on different drawings.

**Does the toy even need a second fit?** The shared filter maps
the features of a new drawing straight to an RGB change. At the
minimum price this [filter by itself](results/consensus-game-cost.csv)
passed **148** requests. After training on the very targets it
produced, two more passed but 42 were lost. Of the 52 misses after
training, 51 had too much unwanted change on at least 13 drawings.
A second fit can introduce enough error to erase a good target's
advantage. The ranking and the filter use no answers for the test
scenes. The toy gives them a feature space that can represent the
exact solution.

### Did the release change this result?

[ParticleGAN 0.20.1](results/release.json)
gave **the same exported coefficients for all 2,052 completed
fits** as 0.20.0. The same 28 short collections failed and all
2,080 pass decisions matched. We repeated both the 240-request
ranking comparison and the 160-request price comparison with the
same teachers and seeds. This checks the release change in this
CPU setup. It supplies no additional independent observations.

## Can better targets rescue the lost outlines?

At ten retries, **22 of the 24 misses** came from the colored
outlines. All 1,439 failed scenes exceeded the limit on unwanted
change. The shared filter on its own passed 159 requests, so it
was worth asking how our *training targets* differed on the
requests where the game was struggling.

For the 58 working outline requests the targets averaged 99% of
the requested change. For the 22 that failed it was about 86%.
The targets for some failed fits were on the faint side of the
permitted range. The training process might have trouble with a
small signal. We used those observations to choose one change.

Keep every render, every chosen pair and the direction of the
shared change fixed. For each of the 16 estimates, measure how much
it changes the selected neutral drawings. Use the 75th percentile
of these lengths in place of the median. Keep the dial at 1×.
This changes what the slider learns, before it sees any test scene.
We [froze this rule](PROTOCOL.md#can-we-change-the-strength-of-the-target-before-training)
for both effects on a third panel of **320 new requests** with
ParticleGAN 0.20.1.

**At 74 renders per request, the stronger targets recovered
32 outlines and lost five cyanotypes on net.** Across the 320
first fits there were 48 wins and 21 losses. That puts the
overall change at **+8.44 points** [95% interval +3.75 to +13.13].

| [Teaching plan](results/amplitude.json) | Mean renders | Outlines / 160 | Cyanotypes / 160 | Both tasks / 320 |
| --- | ---: | ---: | ---: | ---: |
| Exact change | — | 160 | 160 | 320 |
| Full direct | 96 | 114 | 157 | 271 |
| Full median | 96 | 130 | 160 | 290 |
| Full upper quartile | 96 | 140 | 151 | 291 |
| Minimum upper quartile | 64.03 | 118 | 109 | 227 |
| Ten retries, median | 74 | 107 | 154 | 261 |
| Ten retries, upper quartile | 74 | 139 | 149 | 288 |

![Each row shows 32 matched requests. With no extra mask the stronger outline targets lost four, while the four other outline rows gained seven to eleven each.](results/strength.svg)

**One condition rules out a general recommendation.** On outlines
without an extra mask, stronger targets went from 30 to 26 successes.
That 12.5-point drop exceeded the allowed five. The first test
therefore failed even though the average improved. All clean
controls passed and there were no wrong-effect passes.

Against full direct the stronger ten-retry plan gained 5.31 points
[+0.94, +9.69] with one 18.75-point loss within a condition.
Against full median it lost 0.63 points [−4.69, +3.44]. The latter
interval extends below the acceptable two-point loss. At full
price alone raising the target gained just one success, with 26
wins and 25 losses. On the 80 requests with the less informative
check, stronger ten-retry targets went from 58 to 66 working fits.

**What happens on screen?** We recomputed the scores from all
4,096 pixels per test drawing and [checked the displayed
images](results/pixels-amplitude.json)
after clipping and rounding to eight bits. All continuous
results matched. Of 2,560 game attempts across the two checks,
20 gained and three lost a pass after rounding. The ten-retry
comparison went from **261 → 288** to **262 → 293**.
No fit passed for the opposite effect in either reading.

## Does the change survive a different kind of image?

**The collection gain held up better than the strength gain.**
Tightening the limit on unwanted change from 15% to 10% kept
the initial collection gain above 24 points. It turned the
strength gain from +8.44 points into a **12.19-point loss**.

Then we applied the same mathematical edits to new shapes
from 64 grayscale photographs. These were unseen when we
chose the methods. The original collection gain held at 18.75
points. The stronger targets lost 10.94 points. Even when
training on exact answers, only 148 of the 320 new fits
worked on the photographic shapes. Training on drawings was
a limitation even with perfect teachers.

**Teaching on more varied inputs helped one edit at the expense
of the other.** We applied each estimated filter to 16 gray
textures and trained on those instead. The upper-quartile game
rose from **48 to 156** on the second set of photographic shapes.
All 156 were cyanotypes. Even with exact targets every one of the
160 outline fits failed. The [geometry study](GEOMETRY.md)
shows how the shortcut missed this failure and what happened
when we skipped the optimization.

**Change the examples with the estimate.** In the
[next study](RECOVERY.md), the estimated filter itself
determined which gray textures to use. We also changed
the units of both the inputs and targets before training.
The trainer kept its original settings. Using these two
changes together, first-try joint successes rose from
**142 to 295 of 320** with the same purchases. [Repeating
the comparison](RECOVERY.md#can-we-stop-when-16-examples-qualify)
on new draws at a lower price gave **157 to 305 of 320**.
Of 148 gains on the repeat, 146 were outlines. Both methods
already did well on prints.

On a separate test asking where to place a change,
the first gain was 5 to 155 of 160. The repeat gained
139 but also made one new wrong edit. The estimate
put color in the wrong place and the improved teaching
reproduced the mistake. The [placement test](FORECAST.md#how-much-does-it-cost-to-find-two-locations)
checks the price of resolving this kind of ambiguity.

These results give two different ways to spend less.
We can buy [fewer pairs than we teach on](FEWER.md).
We can also [ask fewer questions about the same pairs](SPARSE.md#which-collections-need-a-second-opinion).
Both require a fresh check of the trained results.

## Does the cheaper problem show the full effect?

The [fast solver](results/timing.json)
took 47 CPU seconds for the 960 original attempts, compared with
13,905 for the game. That **296× speedup** includes making the
requests and exporting the parameters. Real diffusion renders and
the separate scoring pass are outside both times. Searching 48
retry schedules on 320 development requests took 37 CPU seconds.

The right test for search is the **change** in the fraction of
working sliders. On each paired request, a win is +1, a loss −1
and a tie zero. Compare those changes for the game and the toy.
For a close prediction, require the whole 95% interval on their
average difference to fit between −5 and +5 percentage points.

The [fast solver](results/forecast.json)
predicted +17.50 points for the combined move to 32 × 2 with the
new rank. The game gained +22.92. The discrepancy was +5.42 points
[+0.42, +10.42]. Of 57 requests that actually changed, the fast
solver predicted the right direction on 29. It correctly predicted
168 ties. In the comparison that removed only the direction term,
it missed all 20 changes. Success rates close to 100% on the toy
left little room to predict further improvement.

Two further shortcuts highlight the risk.

- [Compress each drawing](SEARCH.md#did-a-smaller-version-of-the-same-game-do-better)
  from 4,096 rows to 16 coordinates. This keeps the training
  products within a scene, but can change cross-scene distances
  and how noise affects training. The same game ran 1.65 times
  faster and passed 240/240 clean controls. It predicted a gain of
  **10.83 points** instead of 22.92.
- [Simulate training errors](SEARCH.md#how-many-game-fits-do-we-need)
  from earlier fits. On the 160 fresh requests the probability
  forecasts were better for *individual* fits. The forecast for
  the ten-retry median was **+6.25 points** over full direct. The
  game measured **−1.25**.

**Checking some real fits worked better.** On the 160, we committed
to the 60 most uncertain pairs and 20 chosen at random from the
other 100. Correct the cheap prediction by each sampled error,
counting each random one five times. The result was **+0.05
points**. On this fixed panel we can calculate the typical error
over all possible samples. The root mean squared error was
**1.76 points**, compared with **2.51** for a uniform sample
of the same size. This could halve the paired training runs
for estimating an average. It could miss a loss in an individual
condition. We trained all pairs to verify it.

### Did the next forecast work?

We also froze [a different prediction](results/strength-forecast.csv).
Find earlier examples of the same task with changes of similar
strength. Use their 24 training errors to simulate the new fits.
These errors came from 480 previous median-target fits on 160
requests. Matched this way, the cheap forecast expected **30 more**
working fits out of 320, split between a gain of 34.6 outlines and
a loss of 4.6 cyanotypes. The raw cheap solver expected **one more**.
Both predictions were recorded before the new training runs.

**Here the forecast worked.** Matching past training errors by
strength predicted +9.38 points. Training found +8.44. The paired
interval for game minus prediction was **[−4.40, +2.50]** points.
It fit inside our five-point tolerance. The
[matched prediction](results/strength-forecast.json)
also called the split between tasks correctly.

| Effect | Predicted gain in points | Game gain in points | Wins / losses |
| --- | ---: | ---: | ---: |
| Outlines | +21.61 | +20.00 | 46 / 14 |
| Cyanotypes | −2.86 | −3.13 | 2 / 7 |

The uncorrected fit predicted +0.31 points. Using all earlier
ten-retry errors for an effect, regardless of strength, predicted
−0.44. Their mean squared probability errors were 0.131 and 0.108
per fit, compared with 0.053 for matching. The matched probabilities
were still optimistic about the absolute success of both arms
by about four to five points. Generating the plan and the forecasts
took [29 CPU seconds](results/strength-time.json).
That assumes the 480 old game fits already exist.

### How many real pairs did the check need?

We still trained every pair. We replayed three ways of buying
only some of those fits, using the orders saved in advance.

- **Buy half.** The 120 most uncertain pairs plus 40 random
  others gave +6.99 points after correction. The root mean
  squared error over samples was **1.39 points**, compared with
  2.56 for simple random sampling or 1.82 after also correcting
  that sample. This average error gives no guarantee for one draw.
- **Check at two fixed sizes.** The first [interval](results/stopping-strength.json)
  spanned −3.13 to +14.06. At 240 pairs it was **+5.63 to +10.94**
  around an estimate of +8.51. We could have stopped there, saving
  80 pairs.
- **Bound the number of changed outcomes still unseen.** Start
  with 80 pairs predicted most likely to differ, then check the
  rest in random order. This [rule](results/remaining-strength.json)
  stopped at **207 pairs** and gave +10.00 points. It would use
  195 on average over new random orders of this panel. The same
  rule prioritized by uncertainty needed 226 here and 208 on
  average. With no priority list it needed 271 and averaged 270.

The last two rules control the risk of missing this **fixed
panel's average** by over five points at 5% for one comparison.
Neither certifies the worst group. [How to run the checks](README.md#when-to-stop-a-paired-comparison)
and [why they work](SEARCH.md#can-we-stop-sooner-when-few-pairs-change).

### Are the last 22 renders worth buying?

In the earlier 160 requests, going from ten retries to full price
with the median gained 15 successes and lost five. The cheap solver
predicted only ties. We tried predicting the value of continuing
to 96 using **only the teachers already bought** and the old
training results. No test drawings or higher-price examples from
a new request enter the prediction.

For each of the 320 new requests, measure the size of its estimated
change on its 16 chosen neutrals. Find the 24 earlier requests
of that effect with the closest sizes. Average their net wins from
buying the remaining renders. With enough budget for 40 upgrades,
the [frozen plan](results/upgrade-plan.csv)
spent them all on outlines. Its forecast was 14.25 additional
successes for those 40 and only 5.54 for the remaining 280.
At **76.75 renders** per request, this would still save 20.05%
relative to spending 96 every time.

**The 40 upgrades bought 18 more successes.** The policy took
the ten-retry median from 261 to **279**. Upgrading 40 random
requests would add 3.63 on average. Choosing 40 at random just
among the outlines would add 5.75. On this panel fewer than one
in a million such outline subsets would match the gain. Picking
where to spend the renders [passed the purchase test](results/upgrade.json).

The forecast understated the value of upgrading everyone.
It predicted a gain of 6.18 points and the game gave 9.06
(33 wins and four losses). The interval for the prediction
error [−6.24, +0.39] missed the five-point test. The squared
error per request improved to 0.089 from 0.105 for an average
by effect and 0.116 for predicting ties.

**Full median still got 290.** Reassigning 40 slots in each
resample put the difference versus full median between −6.56
and −0.63 points. At this price we could also get 288 with the
stronger ten-retry rule, without predicting any upgrades. Both
alternatives missed the requirements for replacing full median.
We paid for both versions on every request to test this policy.

## Did the drawings predict what would happen on photographs?

Only part of the story. We rendered the same subject at the same
noise seed with and without instructions for one of three prints
on [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo).

- The new collection rule went from 37 to 38 useful teaching pairs
  out of 96, short of the five-pair threshold. A new prompt menu
  filled all six collections. Its useful count stayed at 38.
- A visible print can come with different objects or a different
  camera angle. Learning the whole RGB difference between those
  pictures produced **zero** passing game fits across the 19
  collection plans. We constrained this slider to an affine color
  change in the final decoder layer.
- Matching just the palette produced some usable fits. In one
  check, shifting palettes to the next scene even improved
  fidelity. That suggested teaching the color of the print
  independently of the particular subject.

A fixed sepia target lets us try that idea directly.
[Correcting the palette](PRINTS.md#does-the-correction-help-if-we-can-only-afford-24)
improved trained passes on both display banks from 28
to 37 of 48 new collections at 24 renders each. Applying
the corrected filter directly passed 40. We had seen
the advantage at 24 when looking through the old
collections. The earlier test at 32 failed. This changes
the decoded image.

We also tried [learning edits before decoding](FIELD.md).
A new panel counted 33 useful pairs in the same 96 slots
where the earlier one found 38. The released Vibe review
increased the new panel's count to 44. In six comparisons
on the same 32 subjects, clear intact edits went from 46
to 45. Improving the examples left open the harder problem
of teaching the edit.

## Where would I spend the next Anima render?

Look at the best available pair first. On the five archived
[Anima requests](ANIMA.md),
one reader checking OFF and ON together improved **30 to 35
useful teachers out of 80 slots** by the votes of three other
readers. Checking the images separately gave 34. Four of the five
net gains came from stained-glass sunlight. The synthetic ranking
rule gave 33. These are teacher counts. The archive cannot tell
us whether these choices improve a finished Anima slider.

- **If there are good alternatives**, check strong challengers
  first. Replaying three other readers in that order saved 138 of
  544 inspections (25.4%) and preserved the exact choices. This
  assumes a reader would give the same answers in a shorter session.
- **If the requested change is missing**, try a different way of
  asking for it. A separate inspection of all 702 archived pairs,
  including rejected candidates, found at most three useful
  stained-glass iris examples from distinct scenes. A perfect
  ranking would still have 13 empty slots.

The second inspection gave different counts even on the shared
candidates. Readers are AI sessions from the same model family.
The [full audit](ANIMA.md#where-do-we-lose-useful-examples)
keeps the two readings separate.

**When a hard budget matters**, choose whether the requests
can pool renders. In the [replay of the five menus](ANIMA.md#can-we-afford-the-extra-starts),
allowing up to three edits per subject before moving on filled
all five sets of 16 in **99.996%** of combinations under a shared
521-render cap. One try before moving on filled 59.5%. Splitting
521 into five fixed caps reversed the order on completed sets,
1,462 vs 1,287 of 2,560 in favor of one try first. Both policies
still supplied few useful examples. Those percentages are exact
for independent draws from these archived costs. They cannot
predict the cost on a new prompt.

That is the practical limit of the archive. The
[recommendations](../../../../docs/research/teacher-generation.md)
distinguish changing the prompts, choosing among pairs that
already exist and changing how the trainer sees them. Each
can fail even if the other two work.
