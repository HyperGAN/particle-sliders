# Can we buy 12 pairs and teach on 16?

[Main results](../../../../docs/research/teacher-generation.md) · [Run the collector](README.md#buy-12-pairs-and-teach-on-16) · [Reproduce the tests](README.md#repeat-the-12-pair-test) · [Decision rules](PROTOCOL.md#how-many-purchased-examples-does-an-estimated-filter-need)

**Yes, on the two controlled edits.** The 12-pair policy
trained on 16 demonstrations worked on **971 of 1,000**
requests. Starting from 16 paid pairs gave 969. The
paired difference was +0.2 percentage points with a
95% interval from −1.1 to +1.5. The smaller purchase
cleared the quality requirements while using **25.2%
fewer renders**. Both methods asked at most four targeted
questions, and neither produced a wrong effect.

These are simulated purchases. The trainer is ParticleGAN
0.20.1 with Unified v22. The two targets can be expressed
exactly in the available features. We count the first fit
at raw 1× on new drawings and shapes from grayscale photos.
[Compare the prices](results/costs.html) offline or
[try an even smaller purchase](SPARSE.md).

## Why these counts can differ

After seeing an edit across different subjects, we can
estimate a common filter. Once we have the filter we can
apply it to as many new training images as we need. The
question is how many *observed* pairs are needed to estimate
that filter well enough. In this experiment the filter is
linear, defined on 13 features of a grayscale image. The
targets in this test can be expressed exactly that way.

1. Open one subject at a time. Pay for the neutral image
   and the edit. Stop when the required number of subjects
   have eligible edits. If 32 subjects fail to supply enough,
   buy retries up to the 96-render cap.
2. Group the eligible edits and ask about the desired feature
   on up to four examples. Choose which group to use. Stop
   asking questions as soon as no answer could change the
   choice. Ordinary quality, intensity and subject checks
   still apply to all candidates.
3. Take up to six strong examples in the chosen group.
   Estimate each coefficient by its median. For the new
   12-pair rule, shrink it towards zero if the examples
   disagree. For instance, a median absolute deviation half
   as large as the median cuts that coefficient by a quarter.
   A deviation at least as large sets it to zero.
4. Adjust the resulting filter towards the 75th percentile
   of filter lengths across **all** eligible pairs. Limit
   that adjustment to a factor between 0.5 and 1.5, then
   ask for 95% of the result.
5. Choose [16 training images](RECOVERY.md) for that
   particular filter. Train for 128 updates. Count a short
   purchase as a failure.

The 16-pair reference follows the same steps with no shrinkage.
The 96-render alternative uses the earlier full review with
95% strength. The exact control supplies the true filter.
It measures whether the game can learn the change under ideal
conditions. None of these runs is a trained Anima slider.

## Why 12?

We [compared 3,465 policies](results/few-search.csv) on
320 old requests, **1,108,800** comparisons in 82.18 CPU
seconds. The same search now scores groups of filters at
once. In a timed replay this took 46.45 CPU seconds versus
88.73 for the original arithmetic. The tables matched byte
for byte. Every count had 693 choices of direction, length,
shrinkage and strength. The fast score used the estimated
filter directly and also predicted how often it would pass
after adding a training error from one of two earlier fits.
The table gives the [best rule at each count](results/few-search.json).
The last two scores are predictions out of 320. Grades and
shortages are totals.

| Pairs | Mean renders | Grades | Short | Direct | Two errors | Qualified? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 11.21 | 854 | 0 | 269 | 265 | No |
| 6 | 17.07 | 863 | 0 | 302 | 289.5 | No |
| 8 | 22.48 | 835 | 0 | 297 | 297.5 | No |
| 10 | 28.06 | 811 | 0 | 309 | 305 | No |
| 12 | 33.64 | 804 | 0 | 315 | 312 | Yes |
| 16 | 44.61 | 776 | 1 | 315 | 309.5 | Ref |

Both predictions had to stay within 1.5 points below the
16-pair reference overall, with no cell more than five
points below. Only 12 qualified. We chose it before running
the new test. The development score is a way to pick one
contender. It does not establish that the smaller counts
would fail in training.

## What did the new purchases cost?

The [new requests](results/few-plan.csv) cross two edits
and five conditions, 100 draws each. We used the first fit
at 1× on each draw. Drawings and a third bank of 64 scenes
made from generated images each require 52 successes and
at least eight per group of 16. Success in a scene means
strength within ±25% and error in other directions at most
15% of the intended change. We score the raw changes first.

Each comparison uses the same seed for both arms. Each
method pays for its own whole collection, including any
unused or failed edits. The table shows the mean simulated
price and totals for eligible pairs, targeted grades and
shortages. The maximum grade count applies to one request.

| Policy | Renders/request | Pairs | Grades | Max grades | Short |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 | 33.572 | 12000 | 2481 | 4 | 0 |
| 16 | 44.857 | 15995 | 2436 | 4 | 3 |
| 96 renders | 96.000 | 15995 | 46918 | 64 | 3 |

The [pixel replay](results/few-callbacks.json)
matched the choices on all 3,000 purchases. That includes
the original targeted grades on the 96-render plan, which
arrive alongside the image. We [replayed the other 2,000](results/shrink-callbacks.json)
in the shrinkage test too. The largest coefficient difference
across both checks was below 5.3 × 10⁻¹³.

Moving from 16 pairs to 12 cut simulated renders **25.2%**.
It cost 45 more targeted grades across the 1,000 requests.
We made no assumption about the exchange rate between
reviewing an image and generating a new one.

## Did the cheaper policy hold up?

Our primary [price test](results/few.json) compares 12
against 16. We require at least 20% fewer renders, at
most four targeted grades per request and zero wrong
effects in either arm. Exact controls must get at least
99 joint passes in every cell and no wrong effects.

For the two banks separately and together, we require
the 95% lower bound on the difference to exceed −2 points
and no cell to lose more than five points. The tables show
the lowest bound and worst cell across those three tests,
in percentage points. Wins and losses count changes in
joint success. Intervals resample paired requests within
each of the ten cells and keep the banks fixed. The
comparisons with 96 renders use the same rules.

Game scores use the fitted filter. Direct scores use the
estimated filter without training. Worst cell in the
count table is out of 100. Other counts are out of 1,000.

| Output | Policy | Drawings | Photos | Both | Wrong | Worst cell |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Game | Exact | 999 | 1000 | 999 | 0 | 99 |
| Game | 12 | 979 | 972 | 971 | 0 | 95 |
| Game | 16 | 977 | 972 | 969 | 0 | 93 |
| Game | 96 renders | 967 | 966 | 962 | 0 | 92 |
| Direct | Exact | 1000 | 1000 | 1000 | 0 | 100 |
| Direct | 12 | 985 | 974 | 974 | 0 | 95 |
| Direct | 16 | 987 | 982 | 982 | 0 | 95 |
| Direct | 96 renders | 996 | 996 | 996 | 0 | 98 |

| Output | Change | Won | Lost | Joint gain [95% interval] | Lowest bound | Worst cell | Saved? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Game | 16 vs 96 renders | 31 | 24 | +0.70 [−0.70, +2.20] | −0.70 | −3.00 | Yes |
| Game | 12 vs 96 renders | 34 | 25 | +0.90 [−0.60, +2.40] | −0.80 | −4.00 | Yes |
| Game | 12 vs 16 | 24 | 22 | +0.20 [−1.10, +1.50] | −1.20 | −3.00 | Yes |
| Direct | 16 vs 96 renders | 1 | 15 | −1.40 [−2.20, −0.70] | −2.20 | −5.00 | No |
| Direct | 12 vs 96 renders | 4 | 26 | −2.20 [−3.20, −1.20] | −3.20 | −5.00 | No |
| Direct | 12 vs 16 | 10 | 18 | −0.80 [−1.80, +0.20] | −1.80 | −4.00 | Yes |

**After training, all three savings comparisons passed.**
Against the 16-pair rule, twelve won 18 and lost 13 on
prismatic trails, won six and lost nine on cyanotypes.
No cell lost more than three joint successes out of 100.
The exact control missed one drawing-bank case across
all 1,000 requests.

The net difference of two is small. The saving comes
from **11,285 fewer renders**, with no need to reduce
the number of training examples. If generation and
targeted review are the only two costs, twelve is cheaper
than sixteen when a judgment costs less than about 251
renders. In both cases routine checks still apply.

The two cheaper approaches also cleared the preservation
test against 96 renders with full targeted review. Twelve
cut the render count by 65.0% and removed 44,437 targeted
judgments. The comparison changes several parts of the recipe.

**If you can use the map directly**, full review gave
996 joint successes. Against that result the cheaper
policies missed the required bounds. Twelve still
preserved the quality of sixteen. The same budget
decision can change when the filter must be trained.

## Is it the smaller count or the shrinkage?

The primary comparison changed both. We [added two arms](results/shrink-plan.csv)
before training. We also fit the 12-pair estimate without
shrinkage and the 16-pair estimate with shrinkage. At each
price the two methods had to use the same purchases, grades
and direction examples. They can pick different teaching
images because the resulting filters differ.

[These comparisons](results/shrink.json) keep one change
fixed at a time. Shrink at 12 and Shrink at 16 each compare
with plain at the same price. The interaction measures how
much the 12 minus 16 difference changes when both policies
use shrinkage.

| Output | Policy | Drawings | Photos | Both | Wrong | Worst cell |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Game | 12 plain | 970 | 955 | 953 | 0 | 90 |
| Game | 12 shrunk | 979 | 972 | 971 | 0 | 95 |
| Game | 16 plain | 977 | 972 | 969 | 0 | 93 |
| Game | 16 shrunk | 984 | 981 | 980 | 0 | 94 |
| Direct | 12 plain | 985 | 972 | 972 | 0 | 95 |
| Direct | 12 shrunk | 985 | 974 | 974 | 0 | 95 |
| Direct | 16 plain | 987 | 982 | 982 | 0 | 95 |
| Direct | 16 shrunk | 987 | 986 | 986 | 0 | 96 |

| Output | Change | Won | Lost | Joint gain [95% interval] | Lowest bound | Worst cell | Saved? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Game | 12 vs 16 plain | 18 | 34 | −1.60 [−3.00, −0.20] | −3.10 | −6.00 | No |
| Game | 12 vs 16 shrunk | 13 | 22 | −0.90 [−2.00, +0.20] | −2.00 | −4.00 | No |
| Game | Shrink at 16 | 17 | 6 | +1.10 [+0.20, +2.10] | 0 | −1.00 | – |
| Game | Shrink at 12 | 24 | 6 | +1.80 [+0.80, +2.90] | +0.20 | −2.00 | – |
| Direct | 12 vs 16 plain | 8 | 18 | −1.00 [−2.00, 0] | −2.00 | −4.00 | No |
| Direct | 12 vs 16 shrunk | 8 | 20 | −1.20 [−2.30, −0.20] | −2.30 | −5.00 | No |
| Direct | Shrink at 16 | 4 | 0 | +0.40 [+0.10, +0.80] | 0 | 0 | – |
| Direct | Shrink at 12 | 5 | 3 | +0.20 [−0.30, +0.80] | −0.30 | −2.00 | – |

| Output | Interaction [95% interval] |
| --- | ---: |
| Game | +0.70 [−0.70, +2.00] |
| Direct | −0.20 [−0.80, +0.40] |

**Keep the shrinkage when comparing these two prices.**
At 12 it added 18 joint passes. At 16 it added 11.
The difference between those gains could go either way.
The direct effects were smaller at both prices.

**The saving depends on the comparison.** With plain
estimates at both prices, twelve lost 16 joint passes
and the worst cell lost six. With shrinkage on both
sides it lost nine. Its lower bound landed right on
−2.00 points, where we had required a value strictly
above −2. An [additional check](results/precision.json)
summing the entire bootstrap distribution gives −2.10
for the joint lower bound. The decision is unchanged.
The earlier price result supports the whole change
from plain 16 to shrunk 12. It cannot tell us that
twelve preserves a stronger sixteen.

The best count here was **980 of 1,000** at sixteen
with shrinkage. The [next comparison](SPARSE.md)
includes a new check against that stronger reference.

## Can the fast test replace this comparison?

We [recorded predictions](results/few-plan.csv) before
training. Direct uses the estimate. Two errors averages
two predictions with an error from a historical fit, scaled
by the same strength adjustment as the estimate. A prediction
gets credit only if the full 95% interval for game minus
forecast lies strictly within ±5 points.

| Model | Change | Forecast | Game | Miss [95% interval] | Inside ±5? |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 16 vs 96 renders | −1.40 | +0.70 | +2.10 [+0.60, +3.60] | Yes |
| Direct | 12 vs 96 renders | −2.20 | +0.90 | +3.10 [+1.60, +4.60] | Yes |
| Direct | 12 vs 16 | −0.80 | +0.20 | +1.00 [−0.40, +2.40] | Yes |
| Two errors | 16 vs 96 renders | −3.00 | +0.70 | +3.70 [+2.15, +5.30] | No |
| Two errors | 12 vs 96 renders | −2.40 | +0.90 | +3.30 [+1.85, +4.75] | Yes |
| Two errors | 12 vs 16 | +0.60 | +0.20 | −0.40 [−1.70, +0.90] | Yes |

Both forecasts passed for twelve vs sixteen. They
predicted −0.8 and +0.6 points, respectively, against
the observed +0.2. A fast check can screen this change
at a five-point tolerance. It cannot decide the tighter
two-point preservation rule. The effect by itself is too
small to be sure which method has a higher success rate.

The direct forecast also stayed inside the five-point
tolerance against full review, even though it got the
sign wrong for **both** savings. The two-error estimate
missed that tolerance on sixteen vs full review.

## Can we try a different strength without retraining?

For 10 new draws in each cell we multiplied the 12-pair
filter by 0.8 and 1.1 relative to its chosen strength.
We tried each change both **before fitting** and **after
fitting**. The numbers below count agreements out of 100.
All four decisions have to agree on every draw for us to
accept a shortcut. The last column is a one-sided 95%
upper bound on the disagreement rate, treating draws as
independent.

| Factor | Complete | Drawings agree | Photos agree | Joint agrees | Wrong agrees | All four agree | Upper bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8× | 100 | 100 | 100 | 100 | 100 | 100 | 2.95% |
| 1.1× | 100 | 100 | 100 | 100 | 100 | 100 | 2.95% |

All 200 checks agreed. The largest absolute difference
in a coefficient was below 0.000019. Both strength
changes kept the same training fields. The agreement
test is meaningful here because changing strength often
changed the outcome. On these 100 requests the original
fit worked 97 times. Reducing it to 0.8× worked 51 times.
Raising it to 1.1× worked 93 times. For this sweep I
would fit once and check both additional settings
directly. The comparison says little about a new edit
or a scaling that changes which fields we train on.

## What changes after 8-bit rounding?

We [repeated the price test](results/few-display.json)
after clipping and rounding the neutral image, the desired
output and the prediction to displayed RGB. Bank thresholds
and price requirements are unchanged. These results cover
the original four arms. The raw results remain primary.

| Output | Policy | Drawings | Photos | Both | Wrong | Worst cell |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Game | Exact | 999 | 1000 | 999 | 0 | 99 |
| Game | 12 | 979 | 972 | 971 | 0 | 95 |
| Game | 16 | 977 | 972 | 969 | 0 | 93 |
| Game | 96 renders | 970 | 969 | 966 | 0 | 92 |
| Direct | Exact | 1000 | 1000 | 1000 | 0 | 100 |
| Direct | 12 | 985 | 974 | 974 | 0 | 95 |
| Direct | 16 | 987 | 982 | 982 | 0 | 95 |
| Direct | 96 renders | 996 | 996 | 996 | 0 | 98 |

| Output | Change | Won | Lost | Joint gain [95% interval] | Lowest bound | Worst cell | Saved? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Game | 16 vs 96 renders | 26 | 23 | +0.30 [−1.00, +1.70] | −1.00 | −5.00 | Yes |
| Game | 12 vs 96 renders | 31 | 26 | +0.50 [−0.90, +2.00] | −1.10 | −4.00 | Yes |
| Game | 12 vs 16 | 24 | 22 | +0.20 [−1.10, +1.50] | −1.20 | −3.00 | Yes |
| Direct | 16 vs 96 renders | 1 | 15 | −1.40 [−2.20, −0.70] | −2.20 | −5.00 | No |
| Direct | 12 vs 96 renders | 4 | 26 | −2.20 [−3.20, −1.20] | −3.20 | −5.00 | No |
| Direct | 12 vs 16 | 10 | 18 | −0.80 [−1.80, +0.20] | −1.80 | −4.00 | Yes |

Rounding kept the same decisions on all six savings
tests. The joint count for the fully reviewed game rose
from 962 to 966. For twelve and sixteen it stayed at
971 and 969. The same strength shortcut agreed on all
[200 displayed comparisons](results/few-scaled-display.csv)
as well. These checks compare against a specified image. They
do not measure visual appeal.

| Factor | Complete | Drawings agree | Photos agree | Joint agrees | Wrong agrees | All four agree | Upper bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8× | 100 | 100 | 100 | 100 | 100 | 100 | 2.95% |
| 1.1× | 100 | 100 | 100 | 100 | 100 | 100 | 2.95% |

## Does the whole change add up?

Suppose we can afford 96 renders and one training run. We
could repeat the original collection, change which pairs to
buy, rank them differently or change how we explain the
edit to the game. Results on different requests cannot be
added up to answer that. We ran the
[original methods](results/combined-plan.csv) on **exactly
the same 1,000 requests** as the finalists. These are 4,000
additional attempts including an exact control. We kept
the price, seeds, two test banks and 0.20.1 trainer the
same, including 128 updates. The cheaper rows retain
their true prices.

- **Original** buys three edits for each of 24 subjects
  and ranks the eligible pairs using the original rule.
- **Wider** spreads the same budget over 32 subjects,
  two edits apiece. **Agreement** changes the ranking of
  that very same pool. The game learns directly from the
  16 selected pairs in all three methods.
- **Full** uses that 32-subject pool, estimates one
  filter, applies 95% strength and teaches on 16 adaptive
  fields. Its exact control uses the true filter on
  adaptive fields. The original exact control uses
  correct edits on the original drawings.

[Counts](results/combined.json) are out of 1,000. Fast
predicts passes on both the drawings and first photo
bank. The trained fit has to pass both drawings and
the third photo bank. Wrong counts a pass for the other
effect on either bank. We also report the numbers of
wrong effects on each bank in the data.

| Method | Renders | Short | Fast | Drawings | Photos | Both | Worst / 100 | Wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original exact | — | 0 | 1000 | 1000 | 566 | 566 | 38 | 0 |
| Original | 96 | 59 | 673 | 600 | 180 | 179 | 7 | 0 |
| Wider | 96 | 3 | 705 | 632 | 215 | 209 | 5 | 0 |
| Agreement | 96 | 3 | 954 | 836 | 349 | 349 | 20 | 0 |
| Adaptive exact | — | 0 | 1000 | 999 | 1000 | 999 | 99 | 0 |
| Full | 96 | 3 | 996 | 967 | 966 | 962 | 92 | 0 |
| 16 pairs | 44.857 | 3 | 982 | 977 | 972 | 969 | 93 | 0 |
| 12 pairs | 33.572 | 0 | 974 | 979 | 972 | 971 | 95 | 0 |

The next table counts requests that changed status on the
joint test. Gains and paired 95% intervals are in percentage
points. Worst is the smallest change across the ten groups,
considering drawings, photo shapes and both together. Credit
requires the [prespecified controls, price and quality
checks](PROTOCOL.md#do-the-improvements-still-add-up-on-the-same-1000-requests).

| Change | Wins | Losses | Gain [95% interval] | Worst | Credit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original → Full | 787 | 4 | +78.30 [+75.70, +80.80] | 0 | No |
| Original → 12 pairs | 795 | 3 | +79.20 [+76.70, +81.60] | +1.00 | No |
| Agreement → Full | 623 | 10 | +61.30 [+58.30, +64.30] | −2.00 | No |
| Original → Agreement | 266 | 96 | +17.00 [+13.50, +20.60] | +1.00 | No |
| Original → Wider | 141 | 111 | +3.00 [0, +6.10] | −12.00 | No |
| Wider → Agreement | 250 | 110 | +14.00 [+10.40, +17.50] | −7.00 | No |

### Did the improvement just fill empty slots?

Each cell gives the number of requests with that pattern
of completed collections, with wins / losses in parentheses.
A short collection always scores zero. This breakdown is
descriptive. The primary comparison keeps all 1,000 requests.

| Change | Both filled | Only new | Only old | Neither |
| --- | ---: | ---: | ---: | ---: |
| Original → Full | 941 (732 / 4) | 56 (55 / 0) | 0 (0 / 0) | 3 |
| Original → 12 pairs | 941 (740 / 3) | 59 (55 / 0) | 0 (0 / 0) | 0 |
| Agreement → Full | 997 (623 / 10) | 0 (0 / 0) | 0 (0 / 0) | 3 |
| Original → Agreement | 941 (254 / 96) | 56 (12 / 0) | 0 (0 / 0) | 3 |
| Original → Wider | 941 (130 / 111) | 56 (11 / 0) | 0 (0 / 0) | 3 |
| Wider → Agreement | 997 (250 / 110) | 0 (0 / 0) | 0 (0 / 0) | 3 |

**Most gains came on collections both policies could
fill.** Of the net gain of 783 at equal price, 728 came
from the 941 complete pairs of collections. Among the
56 newly complete cases, 55 worked. On drawings alone,
where both exact controls passed, the gain was **36.7
points** [33.9, 39.4]. There were 380 wins and 13 losses.

Why no credit for **+78.3**? With perfect teachers the
original setup passed every drawing test yet only
**566 of 1,000** photo tests. On the photo shapes it
passed 202 of 500 cyanotype requests and 364 of 500
outline requests. The adaptive setup with perfect
teachers passed every photo test and missed one drawing
test. The original setup fails the control for photos
and therefore for joint success. We report the measured
difference between complete procedures. Changing which
examples we buy cannot by itself explain that difference.

The cheaper policy used 65.0% fewer renders than Original.
It changes selection, estimation and teaching as well as
the price. The earlier comparison with sixteen pairs
keeps the adaptive teaching method fixed.

### Did the cheap test predict the total gain?

We used ridge on the original pairs and direct application
of each improved filter. The forecasts use the first bank
of photo shapes. The game uses the third. Error is game
minus forecast in points. The entire paired 95% interval
must lie inside ±5 points.

| Change | Forecast | Game | Error [95% interval] | Within five? |
| --- | ---: | ---: | ---: | ---: |
| Original → Full | +32.30 | +78.30 | +46.00 [+42.80, +49.10] | No |
| Original → 12 pairs | +30.10 | +79.20 | +49.10 [+45.90, +52.20] | No |
| Agreement → Full | +4.20 | +61.30 | +57.10 [+54.00, +60.20] | No |
| Original → Agreement | +28.10 | +17.00 | −11.10 [−15.30, −6.90] | No |
| Original → Wider | +3.20 | +3.00 | −0.20 [−4.10, +3.70] | Yes |
| Wider → Agreement | +24.90 | +14.00 | −10.90 [−15.00, −6.80] | No |

The cheap test gave the right sign on all six changes.
Only the three-point gain from starting more subjects
met the accuracy test. The largest miss, 57.1 points,
came when switching from training on the ranked examples
to teaching one estimate. The cheap score already gave
the ranked examples 954 of 1,000. Even a perfect new
policy could add only 4.6 points on that score.

## Could we have forecast the change from earlier training?

A simple way to correct the cheap estimate is to ask
how far off it was last time. Suppose the toy predicts
80 passes in 100, but the game only gives 70. Subtract
ten points from the next fast forecast for that method.
Apply the same rule to both sides of a comparison, then
subtract. This predicts a change in rates. It gives no
advice on which individual fits to skip.

We [replayed 1,680 past attempts](results/correction-history.csv)
on their matching drawings and the first photo bank.
We had 400 each for Original and Agreement, 240 for
Wider and 320 each for Full and the earlier four-grade
method. We used that last error for both 12 and 16,
so it cancels when comparing those two. Reading and
checking existing fits took **11.80 CPU seconds**, then
**0.45 seconds** to [forecast the changes](results/correction-forecast.json)
from the two new plans. That excludes the original
training and computing the cheap estimates.

We also tried using just the first four draws per group
from the initial experiment for each method. This cost
200 prior attempts. A different check simply repeats the
old game rates. If those are already accurate, running
a search on the cheap estimates might add little.

On the primary comparison, Full versus Original, the game
gained **+78.30 points**. The first interval treats
the old results as fixed. The second resamples each old
experiment and the new requests. Both keep results paired
within the ten groups. Error is game minus prediction.
We require both intervals inside ±5 points.

| Estimate | Predicted | Error | New draws | Old and new | Within five? |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast | +32.30 | +46.00 | [+42.90, +49.10] | [+42.90, +49.10] | No |
| History only | +79.12 | −0.82 | [−3.52, +1.77] | [−5.59, +4.11] | No |
| Corrected · 200 | +77.30 | +1.00 | [−2.10, +4.10] | [−14.40, +16.60] | No |
| Corrected · 1,680 | +79.49 | −1.19 | [−4.29, +1.91] | [−7.01, +4.71] | No |

These are the results after correction with the entire
[history](results/correction.json). The last column checks
whether the estimated change was closer to the game than
**both** the uncorrected fast result and carrying over the
old rate difference. All changes are in percentage points.

| Change | Game | Predicted | Error [95% interval] | Within five? | Closer? |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original → Full | +78.30 | +79.49 | −1.19 [−7.01, +4.71] | No | No |
| Original → 12 pairs | +79.20 | +77.91 | +1.29 [−4.50, +7.10] | No | No |
| Agreement → Full | +61.30 | +54.89 | +6.41 [+0.41, +12.64] | No | No |
| Original → Agreement | +17.00 | +24.60 | −7.60 [−15.65, +0.10] | No | No |
| Original → Wider | +3.00 | +1.53 | +1.47 [−6.60, +9.65] | No | No |
| Wider → Agreement | +14.00 | +23.07 | −9.07 [−17.45, −0.65] | No | No |
| Full → 12 pairs | +0.90 | −1.58 | +2.48 [−0.40, +5.36] | No | No |
| 16 pairs → 12 pairs | +0.20 | −0.80 | +1.00 [−0.30, +2.40] | Yes | No |
| Full → 16 pairs | +0.70 | −0.78 | +1.48 [−1.39, +4.33] | Yes | No |

For the primary change, using **history alone** gave
the closest prediction. Correcting the fast forecast
using all 1,680 prior attempts got within 1.19 points,
but the uncertainty in that history left the interval
too wide. Under the fixed-history calculation all three
history methods cleared the threshold.

Across all nine changes, the full correction passed both
interval checks twice, history alone three times and the
fast forecast alone four times. On **none** of the nine
was the full correction closer than both alternatives.
The two fast intervals for Original to Full differ at
the last decimal because these reports use separate
bootstrap draws. The decision is the same.

## How much does selection add with the same teaching method?

A game that struggles with **perfect** pairs can make a
new selection method look much better than it is. We saw
that risk in the historical records. On the first photo
bank even the true outline on the original teaching
drawings yielded only 151 of 200 working fits. The true
cyanotype yielded 75 of 200. Before any training on the
1,000 new requests we [planned another comparison](PROTOCOL.md#does-selection-help-when-every-method-teaches-on-adaptive-images).

For Original, Wider and Agreement, keep each method's own
16 selected pairs in their original order. Combine them
with the **same cheap ridge fit**, then teach that map
on 16 fields chosen by the same adaptive rule.
All three use exactly the filter that made the earlier
fast predictions. We [recovered all 2,935 estimates](results/retaught-rgb.json)
from their original RGB pixels to within 2 × 10⁻¹³ and
kept all 65 shortfalls. The other rows reuse the previous
fits on these exact requests. This adds 3,000 attempts.

Every request costs 96 renders. Original used 52,873
targeted grades in total. Wider and Agreement used the
same pool and the same 46,918 grades. Since the teaching
fields adapt to the estimate, they can change when a
different set of pairs is chosen. On the 941 requests
that Original and Agreement could both fill, the ordered
fields matched 22 times. Their scales never matched.

Now the primary comparison is **Agreement versus Original**.
It isolates the change in what we buy and which pairs we
keep. Wider separates those two decisions. The comparison
with Full asks how much more we get by changing how we
estimate the filter. All use adaptive demonstrations, so
they share the same exact control. [Try it on 16 pairs](README.md#keep-the-teaching-method-fixed-across-rankings)
or [inspect the results](results/retaught.json).

All three original plans still cost 96 renders. Counts
are out of 1,000. Direct applies the same new filter at 1×
and asks it to pass on both sets. Worst is the game's lowest
joint count in any group of 100. The last column records a
wrong effect on either bank for the direct and trained filters.

| Selection | Short | Direct | Drawings | Photos | Both | Worst | Wrong D / G |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact | 0 | 1000 | 999 | 1000 | 999 | 99 | 0 / 0 |
| Original | 59 | 672 | 632 | 579 | 551 | 20 | 0 / 0 |
| Wider | 3 | 703 | 667 | 606 | 580 | 25 | 0 / 0 |
| Agreement | 3 | 951 | 939 | 914 | 912 | 80 | 0 / 0 |
| Full | 3 | 996 | 967 | 966 | 962 | 92 | 0 / 0 |
| 16 pairs | 3 | 982 | 977 | 972 | 969 | 93 | 0 / 0 |
| 12 pairs | 0 | 974 | 979 | 972 | 971 | 95 | 0 / 0 |

The comparison is in percentage points on joint success.
Wins, losses and the 95% intervals refer to the game. Worst
includes each bank separately and both together across all
ten groups. Credit uses every request, including shortfalls.

| Change | Direct | Wins | Losses | Game [95% interval] | Worst | Credit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original → Agreement | +27.90 | 371 | 10 | +36.10 [+33.30, +39.00] | 0 | Yes |
| Original → Wider | +3.10 | 116 | 87 | +2.90 [+0.20, +5.80] | −8.00 | No |
| Wider → Agreement | +24.80 | 337 | 5 | +33.20 [+30.60, +35.80] | 0 | Yes |
| Original → Full | +32.40 | 418 | 7 | +41.10 [+38.50, +43.80] | −1.00 | Yes |
| Agreement → Full | +4.50 | 75 | 25 | +5.00 [+3.10, +6.90] | −4.00 | Yes |
| Original → 12 pairs | +30.20 | 430 | 10 | +42.00 [+39.40, +44.60] | −3.00 | Yes |

**Selection alone made a large difference.** With the same
estimator and teaching method, Agreement won 371 and lost
ten against Original. In the 941 requests both could fill,
it won 325 and lost ten. It passed 46 of 56 newly filled
collections. That accounts for all 361 extra passes.

Most of that gain came from ranking. Spreading the budget
over eight more subjects, with the original rank, gave just
three net passes on the 941 shared complete collections.
The other 26 gains came from avoiding shortfalls. One
condition lost eight points. On the wider pool, changing
only the [ranking rule](SEARCH.md) gave **332** extra
passes without changing which collections filled. This
combines the new weights with the test of agreement across
subjects. It does not isolate the direction term.

Full adds 50 net passes over Agreement. It also changes
how the estimate is made and how strong to make it.
Twelve pairs reached 971 with about a third of the render
cost of Original. Buying all 96 renders to get more choices
was unnecessary for these two edits.

### Could the cheap test show the full gain this time?

The cheap estimate sees only the first photo bank. The
game sees the third for scoring. The error is the game
gain minus the forecast in points. The interval must lie
inside ±5 points. Called counts changes that the cheap
test predicted in the right direction. The last two
columns repeat the error test after adding the two
historical training errors per effect.

| Change | Game | Fast | Error [95% interval] | Pass? | Called | Pilot error [95% interval] | Pass? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original → Agreement | +36.10 | +28.10 | +8.00 [+5.70, +10.30] | No | 266 / 381 | +0.70 [−1.30, +2.70] | Yes |
| Original → Wider | +2.90 | +3.20 | −0.30 [−2.90, +2.40] | Yes | 114 / 203 | +0.20 [−2.15, +2.55] | Yes |
| Wider → Agreement | +33.20 | +24.90 | +8.30 [+6.00, +10.60] | No | 223 / 342 | +0.50 [−1.45, +2.45] | Yes |
| Original → Full | +41.10 | +32.30 | +8.80 [+6.70, +11.00] | No | 308 / 425 | −2.20 [−4.15, −0.25] | Yes |
| Agreement → Full | +5.00 | +4.20 | +0.80 [−0.70, +2.30] | Yes | 40 / 100 | −2.90 [−4.35, −1.45] | Yes |
| Original → 12 pairs | +42.00 | +30.10 | +11.90 [+9.80, +14.20] | No | 311 / 440 | +1.10 [−0.85, +3.15] | Yes |

**The average was close because two errors canceled.**
The primary prediction with two training errors rose from
28.1 to **35.4 points** against 36.1 measured. All six
corrected intervals fit in the ±5 point window. Only two
of the direct intervals did. These comparisons overlap,
and the [earlier test](#did-the-cheap-test-predict-the-total-gain)
with different training images gave a different answer.

Breaking down the primary comparison after seeing the total
shows a risk for anyone tuning a single edit. For **outline
trails**, the toy predicted +50.4 points against +57.6
measured. For **cyanotype**, it predicted +20.4 against
+14.6. Game minus prediction was **+7.2 [4.2, 10.3]** and
**−5.8 [−8.3, −3.2]** points respectively. Neither interval
fit inside ±5. These are paired resamples of requests,
holding fixed the same two seeds used to develop the
teaching method. The toy and the game shared the drawing
bank. We also [varied the calibration seeds](FORECAST.md#did-the-choice-of-seeds-matter).

For individual requests the corrected method called
**314 of the 381** changes in the right direction. It
predicted the right status on only 844 of 1,000 Original
fits and 925 Agreement fits. The direct test got 876 and
954 right and called 266 changes. Neither passed the joint
requirement of 95% agreement on each method and 80% correct
directions on changed requests in **any** comparison.
We counted a split between the two predictions as a failure
when naming a winner, and as half a pass in the forecast
of the average.

## Which comparison should guide the next purchase?

- If you have already bought the examples, **rerank the
  same pool first**. Keep a separate check for the requested
  effect. Agreement across subjects can reward a consistent
  mistake.
- When planning a new collection, **budget the purchases
  and the training examples separately**. The 12-pair rule
  held up against the original 16-pair reference. It missed
  our strict requirement against the improved 16-pair rule.
- Use the quick score to narrow the search. Check the
  finalists with the actual trainer against the best
  affordable alternative. The [next experiment](SPARSE.md)
  prices eight pairs and strengthens the reference again.

![Purchases and first attempts on the same 1,000 requests](results/matched.png)
