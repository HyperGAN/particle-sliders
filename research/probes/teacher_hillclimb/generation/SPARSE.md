# Can eight pairs teach the same change as twelve?

[Main results](../../../../docs/research/teacher-generation.md) · [Try the collector](README.md#buy-12-pairs-and-teach-on-16) · [Repeat the comparison](README.md#repeat-the-eight-pair-test) · [Decision rules](PROTOCOL.md#do-weak-filter-coefficients-explain-the-remaining-errors)

**Eight came close but missed the quality requirement.**
At 22.306 renders per request instead of 33.512, it gave
974 first-try successes on 1,000 simulated requests. The
previous 12-pair rule gave 977. Most settings met the
target, but one cyanotype condition lost six passes in
100. The limit was five. Keep that failure visible when
deciding whether a 33.4% saving is worth the risk.

The more convincing gain came **at a fixed price**.
With the same eight purchases and grades, removing small
filter rows and restoring the strength took the game
from **915 to 974**. This works here because the chosen
features express the two requested changes with very
few active rows. A [faint tint](#when-does-a-small-coefficient-matter)
can make the same shortcut unsafe.

## Why remove part of the estimate?

Suppose the request asks for two colored trails outside a
shape. The teachers also show a little color on an inside
edge. Averaging across examples may reduce that error but
leave a faint unwanted edge. If the input representation
gives that edge its own coefficient, we can drop it. We
might also drop a faint detail the request **does** need.

We looked at the [earlier failures](RECOVERY.md). On
14 of 15 misses, the estimated filter worked when used
directly. It failed after training. The photos often had
too much change in other directions. We tried reducing
that error **before** teaching.

1. Start one subject at a time and stop at the requested
   count of eligible pairs. As in the [12-pair study](FEWER.md),
   choose between two groups of similar changes by asking
   up to four targeted questions. Every image still needs
   the ordinary quality, intensity and subject checks.
2. Estimate one filter from the median of up to six
   strong examples in the chosen group. Skip the earlier
   adjustment for disagreement. Take the 87.5th percentile
   of measured lengths across all eligible examples, with
   the usual limits, and use 95% strength.
3. Each of the 13 input features has three coefficients.
   Measure their combined RGB length. Drop all three when
   that length is below **half the largest**. Restore the
   filter's overall length on the purchased subjects, up
   to a multiplier of 0.8 to 1.2. This last step uses
   neither the true filter nor any test examples.
4. Give the game 16 [adaptive demonstrations](RECOVERY.md)
   of the resulting estimate. Use the first fit after 128
   updates of ParticleGAN 0.20.1. Also apply the same
   estimate directly.

### Choosing the cutoff

These are [development predictions](results/sparse-dev.json)
on 1,280 earlier requests. Each entry gives the direct score
and the mean score after adding either of two errors from
prior fits. The previous 12-pair rule gave **1,254 / 1,238.5**.
Eight was the lowest count to beat both predictions at 0.5.
We chose that round cutoff before fitting on new requests.
A slightly higher value predicted one more success. The
table shows the final sweep after exploratory work.

| Cutoff | Six | Eight | Ten | Twelve |
| --- | ---: | ---: | ---: | ---: |
| 0 | 1211 / 1139.5 | 1239 / 1166 | 1257 / 1185 | 1271 / 1198.5 |
| 0.15 | 1227 / 1152 | 1246 / 1174 | 1259 / 1191 | 1273 / 1202 |
| 0.3 | 1216 / 1214.5 | 1240 / 1234.5 | 1255 / 1254.5 | 1269 / 1265.5 |
| 0.35 | 1232 / 1230.5 | 1254 / 1248 | 1264 / 1263.5 | 1275 / 1271.5 |
| 0.4 | 1243 / 1241.5 | 1258 / 1252 | 1266 / 1265.5 | 1276 / 1272.5 |
| 0.45 | 1247 / 1245.5 | 1261 / 1255 | 1266 / 1265.5 | 1276 / 1272.5 |
| 0.5 | 1247 / 1245.5 | 1262 / 1256 | 1266 / 1265.5 | 1276 / 1272.5 |
| 0.55 | 1248 / 1246.5 | 1263 / 1257 | 1267 / 1266.5 | 1276 / 1272.5 |
| 0.6 | 1248 / 1246.5 | 1263 / 1257 | 1267 / 1266.5 | 1276 / 1272.5 |
| 0.65 | 1248 / 1246.5 | 1263 / 1257 | 1267 / 1266.5 | 1276 / 1272.5 |

## What did the new requests cost?

We [fixed seven choices each](results/sparse-plan.csv) on
1,000 new paired requests. We kept the same two edits,
five proposal conditions, 100 draws per cell, and the
same test banks of drawings and photographic shapes as in
the 12-pair test. These are fresh attempts on familiar
tasks. All 6,000 purchases [replayed from the requested
RGB pairs](results/sparse-callbacks.json) with a maximum
coefficient difference below 4 × 10⁻¹³. The seventh choice
is a control that gives the game the exact filter.

**Previous 12** is the earlier 12-pair estimator. **New 12**
uses the new estimator with the same purchases and grades.
**Plain eight** keeps the new median, percentile and strength
but omits the deletion and restoration. **No grades** uses
the ordinary subject match and group size as the tiebreaker
without asking the targeted questions. The price includes
neutral renders and unsuccessful attempts. The grade count
is separate.

| Plan | Pairs | Mean renders | Grades | Maximum | Short |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous 12 | 12000 | 33.512 | 2485 | 4 | 0 |
| New 12 | 12000 | 33.512 | 2485 | 4 | 0 |
| Eight | 8000 | 22.306 | 2579 | 4 | 0 |
| Six | 6000 | 16.724 | 2628 | 4 | 0 |
| Plain eight | 8000 | 22.306 | 2579 | 4 | 0 |
| No grades | 8000 | 22.306 | 0 | 0 | 0 |

There were 7,000 outcomes to score. Skipping the targeted
grades at eight left 882 teaching cases unchanged. We
reused the original fit only after comparing the seed,
settings and input and target tensors for exact equality.
That left **6,118** fits to compute. Both sides of every
tie still count.

## Did buying fewer pairs preserve quality?

The primary test compares eight to the previous 12. It
requires at least 25% fewer renders, at most four targeted
questions per request and **no wrong effects** for either
method. The exact control must have at least 99 joint
successes out of every 100 and no wrong effects. A short
purchase fails. Six must save 40% against the previous 12
or 20% against eight. Credit either saving only if eight
passes the primary comparison.

For each bank require at least 52 of 64 scenes, including
eight of 16 per group. At raw 1× each needs 75–125% of
the requested change and at most 15% error in other
directions. **Both** counts requests passing both banks.
**Wrong** counts a pass on the competing edit on either bank.

For preservation we require the paired 95% lower bound above
−2 points and no cell to lose more than five points. The
table reports the lowest bound and the worst cell across
drawings, photos and their intersection. The intervals
resample paired requests within each of the ten cells
10,000 times. Preserved includes the controls. It does
not require a price cut. Gains, wins and losses use the
joint score. An improvement requires at least five points,
a positive lower bound and the same controls and cell limit.

| Result | Plan | Drawings | Photos | Both | Wrong | Worst / 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Game | Exact | 1000 | 1000 | 1000 | 0 | 100 |
| Game | Previous 12 | 982 | 981 | 977 | 0 | 96 |
| Game | New 12 | 983 | 989 | 975 | 0 | 93 |
| Game | Eight | 979 | 988 | 974 | 0 | 93 |
| Game | Six | 955 | 961 | 948 | 0 | 91 |
| Game | Plain eight | 937 | 917 | 915 | 0 | 83 |
| Game | No grades | 869 | 880 | 866 | 0 | 82 |
| Direct | Exact | 1000 | 1000 | 1000 | 0 | 100 |
| Direct | Previous 12 | 988 | 979 | 979 | 0 | 96 |
| Direct | New 12 | 1000 | 1000 | 1000 | 0 | 100 |
| Direct | Eight | 995 | 993 | 993 | 0 | 96 |
| Direct | Six | 970 | 968 | 968 | 0 | 95 |
| Direct | Plain eight | 990 | 975 | 975 | 0 | 95 |
| Direct | No grades | 884 | 882 | 882 | 0 | 86 |

| Result | Change | Won | Lost | Joint gain [95% interval] | Lowest bound | Worst cell | Preserved? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Game | Eight vs Plain eight | 74 | 15 | +5.90 [+4.20, +7.60] | +2.60 | −4.00 | Yes |
| Game | Eight vs Previous 12 | 21 | 24 | −0.30 [−1.60, +1.00] | −1.60 | −6.00 | No |
| Game | Eight vs New 12 | 18 | 19 | −0.10 [−1.30, +1.10] | −1.40 | −4.00 | Yes |
| Game | Six vs Eight | 16 | 42 | −2.60 [−4.10, −1.20] | −4.10 | −7.00 | No |
| Game | Six vs Previous 12 | 18 | 47 | −2.90 [−4.50, −1.40] | −4.50 | −8.00 | No |
| Game | New 12 vs Previous 12 | 23 | 25 | −0.20 [−1.50, +1.10] | −1.50 | −6.00 | No |
| Game | No grades vs Eight | 0 | 108 | −10.80 [−12.70, −8.90] | −13.00 | −14.00 | No |
| Direct | Eight vs Plain eight | 18 | 0 | +1.80 [+1.00, +2.70] | +0.10 | 0 | Yes |
| Direct | Eight vs Previous 12 | 19 | 5 | +1.40 [+0.50, +2.40] | 0 | −1.00 | Yes |
| Direct | Eight vs New 12 | 0 | 7 | −0.70 [−1.20, −0.20] | −1.20 | −4.00 | Yes |
| Direct | Six vs Eight | 3 | 28 | −2.50 [−3.60, −1.50] | −3.60 | −5.00 | No |
| Direct | Six vs Previous 12 | 16 | 27 | −1.10 [−2.40, +0.20] | −3.00 | −3.00 | No |
| Direct | New 12 vs Previous 12 | 21 | 0 | +2.10 [+1.30, +3.00] | +0.60 | 0 | Yes |
| Direct | No grades vs Eight | 0 | 111 | −11.10 [−13.10, −9.20] | −13.10 | −14.00 | No |

**One condition decided the result.** When the
relative quality of the prompts had no persistence,
the previous rule passed 99 of 100 cyanotype requests
on both banks. Eight passed 93. The average change
of −0.3 points had a paired interval of −1.6 to +1.0,
inside the two-point loss allowance. The six-point
local loss still disqualified it. The direct estimator
would have approved the switch. At eight we saved
11,206 renders across 1,000 requests and asked 94
more targeted questions.

Eight did pass against the new 12, but the new 12
itself failed to preserve quality against the original
12. Six gave up 26 successes compared with Eight and
failed even on average. Dropping all grades cost
**108** successes, with no compensating wins.

## Which errors account for the misses?

Each request needs enough passing scenes on **both**
banks. **Spill** counts failures of the unwanted-change
limit alone. **Dose** counts failures of the strength
limit alone. **Both failed** means each requirement would
fail on its own. **Overlap** means enough scenes passed
each requirement separately but too few passed both
together. A blank input with no room for the target
counts as a miss. The last column counts joint successes
with the spill limit tightened to 10%.

| Result | Plan | Spill | Dose | Both failed | Overlap | Pass at 10% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Game | Previous 12 | 16 | 7 | 0 | 0 | 597 |
| Game | New 12 | 23 | 2 | 0 | 0 | 490 |
| Game | Eight | 16 | 10 | 0 | 0 | 506 |
| Game | Six | 18 | 19 | 15 | 0 | 537 |
| Game | Plain eight | 72 | 12 | 1 | 0 | 395 |
| Game | No grades | 17 | 7 | 110 | 0 | 444 |
| Direct | Previous 12 | 2 | 19 | 0 | 0 | 950 |
| Direct | New 12 | 0 | 0 | 0 | 0 | 918 |
| Direct | Eight | 1 | 6 | 0 | 0 | 896 |
| Direct | Six | 1 | 17 | 14 | 0 | 887 |
| Direct | Plain eight | 8 | 16 | 1 | 0 | 861 |
| Direct | No grades | 1 | 6 | 111 | 0 | 794 |

The benefit at eight was mainly less unwanted change.
Spill alone accounted for 72 misses without pruning
and 16 with it. The smaller purchase of six had more
trouble hitting the requested strength. The last column
also warns against treating 974 as a general fidelity
score. At the tighter limit, Eight passed 506 and the
original twelve passed 597.

## Would this work with different features?

A rotation of the 13 feature axes leaves the estimated
image change unchanged if we undo the rotation before
applying the filter. Try the same row deletion in between.
We used the orthogonal factor from a fixed random matrix
to mix the axes, applied the same cutoff, then converted
the coefficients back. We also did this to the exact
answer. All rows below apply the map directly, without
a second fit.

| Supplied map | Drawings | Photos | Both | Wrong |
| --- | ---: | ---: | ---: | ---: |
| Exact | 1000 | 1000 | 1000 | 0 |
| Exact after pruning | 1000 | 1000 | 1000 | 0 |
| Exact, rotated | 0 | 0 | 0 | 0 |
| Estimated, plain | 990 | 975 | 975 | 0 |
| Estimated, pruned | 995 | 993 | 993 | 0 |
| Estimated, rotated | 0 | 43 | 0 | 0 |

**The choice of features is essential.** Mixing the axes
before deleting rows erased every joint pass, even with
the exact answer. On the original axes a row can mean
an outline at a particular displacement. On mixed axes
a row can contribute to several parts of the image. This
stress test rules out using the threshold as a general
prescription for an arbitrary set of network weights.

## Did the cheap test predict how much we gained?

We fixed the [predictions](results/sparse-plan.csv)
before training. Direct checks the supplied filter.
Two errors averages two prior training errors applied
one at a time. Both predictions use the first bank of
photos. The game faces the third. The drawings are the
same for both predictions and the game. Each test requires the
full 95% paired error interval strictly inside ±5 points.
A good estimate of the average gain can still miss which
individual requests change.

| Model | Change | Forecast | Game | Game − forecast [95% interval] | Inside ±5? |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | Eight vs Plain eight | +1.70 | +5.90 | +4.20 [+2.40, +6.00] | No |
| Direct | Eight vs Previous 12 | +1.50 | −0.30 | −1.80 [−3.10, −0.50] | Yes |
| Direct | Eight vs New 12 | −0.70 | −0.10 | +0.60 [−0.60, +1.80] | Yes |
| Direct | Six vs Eight | −2.50 | −2.60 | −0.10 [−1.30, +1.10] | Yes |
| Direct | Six vs Previous 12 | −1.00 | −2.90 | −1.90 [−3.40, −0.40] | Yes |
| Direct | New 12 vs Previous 12 | +2.20 | −0.20 | −2.40 [−3.80, −1.00] | Yes |
| Direct | No grades vs Eight | −11.10 | −10.80 | +0.30 [0, +0.70] | Yes |
| Two errors | Eight vs Plain eight | +5.80 | +5.90 | +0.10 [−1.85, +2.05] | Yes |
| Two errors | Eight vs Previous 12 | +0.90 | −0.30 | −1.20 [−2.60, +0.15] | Yes |
| Two errors | Eight vs New 12 | −1.50 | −0.10 | +1.40 [+0.20, +2.60] | Yes |
| Two errors | Six vs Eight | −1.35 | −2.60 | −1.25 [−2.45, −0.05] | Yes |
| Two errors | Six vs Previous 12 | −0.45 | −2.90 | −2.45 [−3.80, −1.10] | Yes |
| Two errors | New 12 vs Previous 12 | +2.40 | −0.20 | −2.60 [−3.95, −1.25] | Yes |
| Two errors | No grades vs Eight | −11.05 | −10.80 | +0.25 [−0.05, +0.65] | Yes |

The game gained **5.9 points** from changing how it used
eight examples. The direct check expected 1.7. Its error
interval reached +6.0, outside the five-point allowance.
The two training errors gave a forecast of +5.8 and passed
all seven comparisons. They still predicted +0.9 for eight
against the previous twelve, where we measured −0.3.
A five-point tolerance leaves room to reverse a close call.

## Can we stop at four when the change looks strong?

The most useful early sign in the 1,280 development
requests was the strength of the strongest edit.
Some edits agreed very well but barely changed the
picture. Asking the filter to reproduce a weak edit
can leave it too weak on new subjects.

We [fixed a stopping rule](PROTOCOL.md#can-the-first-four-edits-tell-us-when-to-stop)
after seeing the price and the cheap predictions on
the 1,000 requests above, before fitting any of those
cases. This is an additional comparison on the same
sample. It uses the new coefficient cutoff at all
four prices. The [development replay](results/staged-dev.json)
includes the selected rule after exploration.

1. Buy four eligible pairs. Fit each change separately and
   measure its length on all four subjects. If the largest
   length reaches 15, stop.
2. Otherwise buy two more. Refit the measure on six subjects.
   Stop if the **mean** length reaches 11.
3. Otherwise check again at eight. Stop if the mean reaches 10.
4. Otherwise buy twelve. An incomplete purchase fails.

Length here means the square root of the average squared
length of the RGB change across subjects. Image size and
units matter. Each decision uses only examples purchased
so far. Ask the targeted questions once, after stopping,
then estimate a single map and teach it on 16 fields.

The [plan](results/staged-plan.csv) stores the four-pair
case and the identity of the selected case. Reuse the
six, eight or twelve result only if the selection,
questions, map, fields and scale agree. A [full pixel
replay](results/staged-callbacks.json) checked all 2,000
purchase sequences. The largest discrepancy between any
two corresponding coefficients was below 1.1 × 10⁻¹³.
The [reproduction steps](README.md#repeat-the-adaptive-purchase-test)
need only 1,000 additional fits.

Here are both predictions on the 1,280 development requests and the number stopping at each price on each sample.

| Policy | Map | Two errors | Renders | Grades | Stops / 1,280 | Stops / 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Four | 1174 | 1196 | 14384 | 3386 | 668 | 541 |
| Six | 1247 | 1245.5 | 21466 | 3396 | 403 | 294 |
| Eight | 1262 | 1256 | 28616 | 3303 | 180 | 138 |
| New 12 | 1276 | 1272.5 | 43040 | 3206 | 29 | 27 |
| Adaptive | 1263 | 1258 | 19280 | 3375 | — | — |

The primary comparison requires a **25% render saving
over eight**, with the same four-question limit,
controls, paired bounds and worst cells as before.
Separately require a 50% saving over the previous
twelve and 8% over six. As before, measure the game
and direct application separately.

| Plan | Renders | Grades | Short | Drawings | Photos | Both | Wrong | Both direct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact | 0 | 0 | 0 | 1000 | 1000 | 1000 | 0 | 1000 |
| Previous 12 | 33512 | 2485 | 0 | 982 | 981 | 977 | 0 | 979 |
| New 12 | 33512 | 2485 | 0 | 983 | 989 | 975 | 0 | 1000 |
| Eight | 22306 | 2579 | 0 | 979 | 988 | 974 | 0 | 993 |
| Six | 16724 | 2628 | 0 | 955 | 961 | 948 | 0 | 968 |
| Four | 11122 | 2631 | 0 | 915 | 918 | 905 | 0 | 914 |
| Adaptive | 14904 | 2616 | 0 | 958 | 967 | 953 | 0 | 976 |

| Adaptive | Against | Saved | Won | Lost | Gain [95% interval] | Lowest bound | Worst cell | Passed? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Game | Eight | 33.18% | 15 | 36 | −2.10 [−3.50, −0.70] | −3.50 | −8.00 | No |
| Game | Previous 12 | 55.53% | 20 | 44 | −2.40 [−3.90, −0.90] | −3.90 | −10.00 | No |
| Game | Six | 10.88% | 25 | 20 | +0.50 [−0.80, +1.80] | −0.90 | −3.00 | Yes |
| Direct | Eight | 33.18% | 5 | 22 | −1.70 [−2.70, −0.70] | −2.80 | −7.00 | No |
| Direct | Previous 12 | 55.53% | 18 | 21 | −0.30 [−1.50, +0.90] | −2.20 | −6.00 | No |
| Direct | Six | 10.88% | 19 | 11 | +0.80 [−0.20, +1.90] | −0.30 | −4.00 | Yes |

Stopping adaptively used **33.2% fewer renders than eight**
but lost 21 successes per thousand. It lost ground in the
weakest group too. It missed the primary target. Against
six, the adaptive plan saved 10.9% and met the quality
limits. The five extra successes over six could be noise.
The [decisions](results/staged-plan.csv) show how often
the first four sufficed. Only 27 requests went to twelve.

## Is choosing when to stop worth anything by itself?

Suppose every request gets the same chance of buying
four, six, eight or twelve pairs. Choose the probabilities
that give the most successes, even letting the choice see
the final results. Require that the **expected** number of
renders is no higher than the adaptive budget. Keep
targeted grades separate. This gives a strong benchmark
for a policy that ignores the early examples.

With one budget we only need to check the four fixed
policies and mixtures of two that spend the full budget.
Recompute costs and the best choice on each of 10,000
paired resamples within the ten cells. Require a positive
lower bound on the trained difference, the same exact
controls, no wrong effects from adaptive spending and
at most four questions. Counts for mixtures are expectations.

We also let each inexpensive prediction choose its own
best mixture and check whether it predicted the size of
the trained gain. The **direct** result uses both
evaluation banks. The **map forecast** uses the earlier
photo bank, as in the other forecast comparisons.

| Method | Best mix | Renders | Grades | Expected successes | Adaptive | Gain [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Game | 32.49% four + 67.51% six | 14904.0 | 2629.0 | 934.03 | 953 | +1.90 [+0.85, +2.87] |
| Direct | 32.49% four + 67.51% six | 14904.0 | 2629.0 | 950.46 | 976 | +2.55 [+1.64, +3.48] |
| Map forecast | 32.49% four + 67.51% six | 14904.0 | 2629.0 | 950.46 | 976 | +2.55 [+1.64, +3.48] |
| Two errors | 32.49% four + 67.51% six | 14904.0 | 2629.0 | 954.15 | 969.5 | +1.53 [+0.70, +2.37] |

| Prediction | Against | Gain | Game − prediction [95% interval] | Inside ±5? |
| --- | ---: | ---: | ---: | ---: |
| Map forecast | Eight | −1.70 | −0.40 [−1.50, +0.70] | Yes |
| Map forecast | Previous 12 | −0.20 | −2.20 [−3.60, −0.80] | Yes |
| Map forecast | Six | +0.80 | −0.30 [−1.40, +0.80] | Yes |
| Map forecast | Best mix | +2.55 | −0.66 [−1.52, +0.11] | Yes |
| Two errors | Eight | −1.05 | −1.05 [−2.20, +0.10] | Yes |
| Two errors | Previous 12 | −0.15 | −2.25 [−3.60, −0.90] | Yes |
| Two errors | Six | +0.30 | +0.20 [−0.80, +1.20] | Yes |
| Two errors | Best mix | +1.53 | +0.36 [−0.37, +1.04] | Yes |

At the same 14,904 renders, assigning more examples to
requests with weak early edits helped. The adaptive rule
gave **953 successes** against an expected **934.03** for
the best random allocation. The advantage of **1.90 points**
had a paired interval of +0.85 to +2.87. Both cheap methods
predicted a gain. This comparison supports using the first
four examples to direct a tight budget. With enough renders
to buy eight every time, eight still worked more often.

## Can we preserve a stronger sixteen?

On the [previous draws](FEWER.md#is-it-the-smaller-count-or-the-shrinkage),
using shrinkage at **both** prices made the saving at
twelve uncertain. We [added two comparisons](PROTOCOL.md#what-if-we-improve-the-16-pair-reference-too)
at sixteen before scoring the new game results.
Each of the new 1,000 menus gets a 16-pair estimate
with shrinkage and another with pruning. Both use the
same observations, grades and direction examples.
The [2,000 purchases](results/sixteen-plan.csv) agree
with a [replay using the actual RGB pairs](results/sixteen-callbacks.json)
within 4 × 10⁻¹³ on every coefficient. One purchase fell
short per method. We count it as a failure.

Renders are averages and grades are totals. The other
counts are out of 1,000. **Low** is the lowest of the
three paired lower bounds. **Cell** shows the worst
change on any bank or jointly within a condition and
edit. Both are in percentage points.

To [pass](results/sixteen.json), twelve must cut renders
by 20%, eight by 45%, six by 55% and adaptive by 60%.
The quality and review rules stay the same. We require
both comparisons for each pruned policy. We also require
eight to pass before crediting the adaptive saving.
The original comparison using shrinkage at both prices
gets a separate replication.

| Plan | Renders | Grades | Short | Game | Direct | Wrong in game |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shrunk 12 | 33.512 | 2485 | 0 | 977 | 979 | 0 |
| Shrunk 16 | 44.860 | 2417 | 1 | 982 | 995 | 0 |
| Pruned 16 | 44.860 | 2417 | 1 | 974 | 998 | 0 |
| Pruned 12 | 33.512 | 2485 | 0 | 975 | 1000 | 0 |
| Eight | 22.306 | 2579 | 0 | 974 | 993 | 0 |
| Six | 16.724 | 2628 | 0 | 948 | 968 | 0 |
| Adaptive | 14.904 | 2616 | 0 | 953 | 976 | 0 |

| Mode | Comparison | Saved renders | Won | Lost | Joint gain [95% interval] | Low | Cell | Passed? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Game | Shrunk 12 vs Shrunk 16 | 25.3% | 14 | 19 | −0.50 [−1.60, +0.60] | −1.60 | −4.00 | Yes |
| Game | Pruned 12 vs Shrunk 16 | 25.3% | 18 | 25 | −0.70 [−2.00, +0.50] | −2.00 | −7.00 | No |
| Game | Pruned 12 vs Pruned 16 | 25.3% | 16 | 15 | +0.10 [−1.00, +1.20] | −1.10 | −3.00 | Yes |
| Game | Eight vs Shrunk 16 | 50.3% | 18 | 26 | −0.80 [−2.10, +0.50] | −2.10 | −7.00 | No |
| Game | Eight vs Pruned 16 | 50.3% | 21 | 21 | 0 [−1.30, +1.30] | −1.30 | −5.00 | Yes |
| Game | Six vs Shrunk 16 | 62.7% | 16 | 50 | −3.40 [−5.00, −1.90] | −5.00 | −9.00 | No |
| Game | Six vs Pruned 16 | 62.7% | 19 | 45 | −2.60 [−4.10, −1.10] | −4.50 | −7.00 | No |
| Game | Adaptive vs Shrunk 16 | 66.8% | 17 | 46 | −2.90 [−4.40, −1.40] | −4.40 | −10.00 | No |
| Game | Adaptive vs Pruned 16 | 66.8% | 21 | 42 | −2.10 [−3.60, −0.60] | −3.80 | −8.00 | No |
| Direct | Shrunk 12 vs Shrunk 16 | 25.3% | 1 | 17 | −1.60 [−2.50, −0.80] | −2.50 | −4.00 | No |
| Direct | Pruned 12 vs Shrunk 16 | 25.3% | 5 | 0 | +0.50 [+0.10, +1.00] | +0.10 | 0 | Yes |
| Direct | Pruned 12 vs Pruned 16 | 25.3% | 2 | 0 | +0.20 [0, +0.50] | 0 | 0 | Yes |
| Direct | Eight vs Shrunk 16 | 50.3% | 5 | 7 | −0.20 [−0.90, +0.50] | −0.90 | −4.00 | Yes |
| Direct | Eight vs Pruned 16 | 50.3% | 2 | 7 | −0.50 [−1.10, +0.10] | −1.10 | −4.00 | Yes |
| Direct | Six vs Shrunk 16 | 62.7% | 5 | 32 | −2.70 [−3.90, −1.60] | −3.90 | −5.00 | No |
| Direct | Six vs Pruned 16 | 62.7% | 2 | 32 | −3.00 [−4.20, −1.90] | −4.20 | −5.00 | No |
| Direct | Adaptive vs Shrunk 16 | 66.8% | 5 | 24 | −1.90 [−3.00, −0.90] | −3.00 | −6.00 | No |
| Direct | Adaptive vs Pruned 16 | 66.8% | 2 | 24 | −2.20 [−3.20, −1.30] | −3.20 | −7.00 | No |

**Keep sixteen as the reference for the product.** On
this controlled task, shrinking both estimates gave a
promising result for twelve. It saved 25.3% of renders,
cost 68 more targeted grades across 1,000 requests and
cleared all the game limits on this repeat. It had missed
the interval bound on the original draws. Pooling the
two panels gives 27 wins, 41 losses and 1,932 ties, a
−0.7 point difference [−1.5, +0.1]. The first panel
motivated this comparison, so pooling is descriptive.

Eight preserved the pruned sixteen, with 21 wins and
21 losses. It missed the stronger shrunk sixteen on both
the lower bound and a seven-point cell loss. Pruned
twelve also missed that control. Neither six nor the
adaptive plan preserved either expensive method.
The two expensive plans cost the same. Shrinkage
finished eight requests ahead in the game. That lead
is uncertain, with the paired interval for pruning
minus shrinkage spanning −2.0 to +0.4 points.

Four repeated game fits gave identical weights. A
separate pixel calculation reproduced both bank scores
for all 2,000 new fits.

### Can a cheap check tell these apart?

The two miss intervals below are the 95% intervals for
game minus forecast. As before, the whole interval must
fit strictly within ±5 percentage points.

| Change | Game | Map | Map miss | Two errors | Two errors miss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eight vs Pruned 16 | 0 | −0.50 | [−0.70, +1.80] | −1.40 | [+0.10, +2.75] |
| Eight vs Shrunk 16 | −0.80 | −0.20 | [−1.90, +0.70] | −0.35 | [−1.80, +0.90] |
| Pruned 16 vs Shrunk 16 | −0.80 | +0.30 | [−2.40, +0.10] | +1.05 | [−3.25, −0.50] |
| Shrunk 12 vs Shrunk 16 | −0.50 | −1.70 | [+0.10, +2.30] | −1.25 | [−0.45, +1.95] |
| Six vs Pruned 16 | −2.60 | −3.00 | [−1.00, +1.80] | −2.75 | [−1.20, +1.50] |
| Six vs Shrunk 16 | −3.40 | −2.70 | [−2.10, +0.70] | −1.70 | [−3.05, −0.40] |
| Adaptive vs Pruned 16 | −2.10 | −2.20 | [−1.20, +1.40] | −2.45 | [−0.95, +1.65] |
| Adaptive vs Shrunk 16 | −2.90 | −1.90 | [−2.30, +0.20] | −1.40 | [−2.80, −0.20] |
| Pruned 12 vs Pruned 16 | +0.10 | +0.20 | [−1.20, +1.00] | +0.10 | [−1.10, +1.10] |
| Pruned 12 vs Shrunk 16 | −0.70 | +0.50 | [−2.50, 0] | +1.15 | [−3.25, −0.50] |

All ten miss intervals for each forecast fit inside the
five-point tolerance. That tolerance is wider than the
two-point quality margin. The direct map would accept
eight and pruned twelve against both expensive controls
and reject the shrinkage replication. The game makes
the opposite decisions on all three. Use the cheaper
tests to screen out large losses. Close calls need the
game, including the most competitive control.

## Which collections need a second opinion?

The eight purchases can be exactly the same and still
teach two different edits. The usual grade rule asks up
to two questions per group to resolve that choice. It
already [stops once no answer could matter](RECOVERY.md#which-questions-can-we-skip-for-free).
Here we take a risk to save more questions.

- **Ask first.** Start with the group that has better
  average subject match. Break ties by size, then group
  order. If its most intense example gets a top grade,
  take that group. Otherwise continue the usual rule,
  keeping the answer already paid for.
- **Selective.** Give that group's lead in average
  subject match a bonus of 0.1 times its lead in share
  of the eight pairs. A 5-to-3 split adds 0.025. A
  3-to-5 split subtracts the same amount. Take the
  preferred group immediately at 0.10 or above. In all
  other cases use Ask first.

We tried several confidence measures on the earlier 1,280
development cases. In the [final sweep](results/selective-dev.json),
Selective cut 3,303 grades to 1,221. Direct successes fell
from 1,262 to 1,257. We [fixed the rule](PROTOCOL.md#when-does-an-eight-pair-request-need-a-second-opinion)
before scoring the trained outcomes on the 1,000 eight-pair
requests. We knew the earlier totals for the two forecasts
and how often asking **all** the questions changed the
filter on these requests. This is a follow-up on the same
sample.

The [replay from RGB](results/selective-callbacks.json)
checked 2,000 purchases with skipped answers hidden.
Every filter agreed within 9 × 10⁻¹⁴. The [decision table](results/selective-plan.csv)
links each choice to an existing fit with identical
training inputs and seed. **No additional games** were
needed. We keep the ordinary purchase bill of 22,306
renders and require at least half the usual questions
saved for Selective, a quarter for Ask first and the
same preservation and wrong-edit tests as above.

| Plan | Questions | Max | Direct | Two errors | Drawings | Photos | Both | Wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eight | 2,579 | 4 | 993 | 980 | 979 | 988 | 974 | 0 |
| Ask first | 1,696 | 4 | 993 | 980 | 979 | 988 | 974 | 0 |
| Selective | 883 | 4 | 989 | 976 | 975 | 984 | 970 | 0 |
| No grades | 0 | 0 | 882 | 869.5 | 869 | 880 | 866 | 0 |

Changes from Eight. The two forecast columns count predicted joint successes. The final four columns use the game.

| Result | Shortcut | Won | Lost | Joint gain [95% interval] | Lowest bound | Worst cell | Saved? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Game | Selective | 0 | 4 | −0.40 [−0.80, −0.10] | −0.80 | −1.00 | Yes |
| Game | Ask first | 0 | 0 | 0 [0, 0] | 0 | 0 | Yes |
| Direct | Selective | 0 | 4 | −0.40 [−0.80, −0.10] | −0.80 | −1.00 | Yes |
| Direct | Ask first | 0 | 0 | 0 [0, 0] | 0 | 0 | Yes |

At each price, ask the usual questions at random on a fraction of requests. Use No grades for the rest. Recalculate the fraction in every paired resample.

| Result | Shortcut | Fraction asked | Random | Chosen | Gain [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Game | Selective | 34.24% | 903.0 | 970 | +6.70 [+5.60, +7.81] |
| Game | Ask first | 65.76% | 937.0 | 974 | +3.70 [+3.11, +4.30] |
| Direct | Selective | 34.24% | 920.0 | 989 | +6.90 [+5.78, +8.00] |
| Direct | Ask first | 65.76% | 955.0 | 993 | +3.80 [+3.20, +4.40] |

**Ask first kept all 974 successes** while using 883
fewer questions, a 34.2% saving. Selective cut the
original bill by 65.8% and lost four successes. The
loss was small enough for the two-point allowance and
real enough to matter if those four requests are costly.
Both shortcuts kept the same eight paid pairs in
every comparison.

The reason to choose where to ask is visible in the
last table. For the same expected question bill as
Selective, asking the usual questions on a random
fraction of requests gave **903 expected successes**
against **970** when we targeted them. This comparison
assumes replies come from the same simulated grading
rule in either order.

### A bound without a single fit

A change in success needs a change in the filter when the
demonstrations, training and test are deterministic given
that filter and the same seed. On [10,000 further requests](results/selective-risk.json)
we can therefore bound how much we could lose just by
replaying the questions. Count every different filter as
a possible loss. This gives an exact ceiling on the sample.
The last column adds a [one-sided 95% bound](stream_readout.py)
on how often filters would change on new independent draws
under the same conditions.

| Subject scores | Question rule | Questions | Different filters | Sample ceiling | Upper bound |
| --- | --- | ---: | ---: | ---: | ---: |
| Ordinary | Eight | 25,864 | — | — | — |
| Ordinary | Ask first | 16,971 | 16 | 0.16 points | 0.28 points |
| Ordinary | Selective | 9,232 | 65 | 0.65 points | 0.87 points |
| Reversed | Eight | 30,226 | — | — | — |
| Reversed | Ask first | 28,601 | 79 | 0.79 points | 1.03 points |
| Reversed | Selective | 19,453 | 2,816 | 28.16 points | 29.27 points |

**A confident mistake can be expensive.** We held the
purchases and questions available fixed but replaced
each match by one minus its original value while choosing
between groups. The reference also used this reversal.
Selective lost the guarantee and neither shortcut saved
as many questions as required. This is a deliberately
adverse test. No score here measures an actual loss.
Ask first retained a small upper bound but saved only
5.4% of the checks with reversed match scores.

Use this [check](README.md#repeat-the-selective-review-test)
on a new source of teachers before trusting the shortcut.
It needs complete answers on the audit sample and assumes
the same answers when a question is asked in isolation.
The bound applies to the average over this mix of
conditions. It cannot certify every condition separately,
establish a safe rate of wrong edits or tell us whether
the reference procedure made the right decision.

## When does a small coefficient matter?

**Try adding a faint tint to the paper.** The outlines
are bright and thin. The wash underneath them may be
almost imperceptible on any one pixel, yet change most
of the image. Dropping the wash can make the result
look wrong.

![Trails and a cyanotype before training. The pruned version loses the faint tint. The absolute error is magnified below each image.](results/accent.png)

[The figure](accent_view.py) uses the first draw of each
kind in the first condition. In the top row, the RGB
coefficient for the wash is only 4% of the largest.
The change it makes on the eight subjects has 14.7% of
the length of the entire estimated edit. It is also
fairly consistent across examples. The same issue shows
up in the paper color of the cyanotype. The insets
show six times the absolute differences after clipping
and rounding, while the scores use unrounded RGB.

### Protect a feature before deleting it

Keep large coefficients as before. Also keep a row if
its effect on the purchased subjects reaches **20%**
of the total change. Lower that threshold to **10%**
when the row is consistent across the chosen examples.
For this check, divide each example's filter by the length
of the change it produces over all eight inputs. Require
the RGB length of the median absolute deviations to be
at most a quarter of the length of the median row.
Keep the previous rule for restoring overall strength.
This uses the same examples and questions as Eight.

On the 1,280 development draws we tried limiting the
amount removed, measuring each feature's response and
also checking variation. We tried both the original
and a modified version with a tint. Here are four
[development choices](results/accent-dev.json).
Each pair gives direct successes followed by the
two-error prediction. The last row uses round cutoffs
selected after looking at these results.

| Rule | Ordinary | Plus tint |
| --- | ---: | ---: |
| Plain | 1,239 / 1,166 | 1,235 / 1,155.5 |
| Eight | 1,262 / 1,256 | 237 / 102.5 |
| Keep responses from 10% | 1,249 / 1,242 | 1,248 / 1,252 |
| Protected | 1,257 / 1,251.5 | 1,253 / 1,258 |

For an [exploratory check](results/accent-pilot.json)
we trained the first two tinted
development draws in each condition for each edit. We
kept the first bank of photos for this check. The game
passed **20 of 20** with exact maps, 17 with Plain,
zero with Eight and 20 with the simple 10% coverage
check. That last check had no consistency requirement.
The 1,000 test draws below use the full Protected rule
and the third photo bank. The small check started during
exploration. It finished after we fixed the larger test.

### Two versions of the same requests

The [new test](PROTOCOL.md#when-does-dropping-a-weak-feature-erase-the-requested-edit)
keeps all 1,000 sets of eight paid pairs. For each
one we also simulate a second instruction. Give the
trails a faint colored wash on dark areas or change the
paper color on light areas of the print. The color and
strength vary by request. Each proposed image gets
that extra tint in proportion to how much of the
primary edit is present, with additional noise. The
grades still concern the primary request. Recompute the
groups on the changed pairs. This lets us ask whether
the estimate keeps both changes. We do not know how
a generator or reader would actually react to a request
that combines two instructions.

All paid plans used **22,306 renders** per panel. They
used 2,579 targeted questions on the ordinary requests
and 2,581 after adding the tint. Within each version of
the request, the comparison keeps every purchase and
grade fixed. Plain keeps all rows. Eight deletes weak
rows by coefficient alone. Protected checks coverage
and consistency too. Exact gives the perfect map for
that version of the request to the same training game.

We [fixed all 5,000 new attempts](results/accent-plan.csv)
before measuring trained outcomes. They include the
Protected fit on ordinary requests and all four fits
on the tinted ones. The other three ordinary rows
come from the eight-pair study. The main comparison
requires a five-point gain over Eight when the tint
is requested, plus preservation on ordinary requests.
Apply the earlier paired bounds and control requirements.
Check separately whether the same method also preserves
quality against Plain in both settings.

**A group of one provides no replication.** On ten
tinted requests only one example supplied the direction.
Its measured variation was zero by construction. In
eight of those cases the 10% exception alone kept the
tint. We kept the frozen choices and counted every case.

| Request | Rule | Direct | Drawings | Photos | Both | Wrong | Worst / 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Exact | 1000 | 1000 | 1000 | 1000 | 0 | 100 |
| Ordinary | Plain | 975 | 937 | 917 | 915 | 0 | 83 |
| Ordinary | Eight | 993 | 979 | 988 | 974 | 0 | 93 |
| Ordinary | Protected | 991 | 969 | 979 | 964 | 0 | 93 |
| Tint | Exact | 1000 | 1000 | 1000 | 1000 | 0 | 100 |
| Tint | Plain | 974 | 937 | 905 | 901 | 0 | 81 |
| Tint | Eight | 217 | 145 | 237 | 132 | 0 | 2 |
| Tint | Protected | 990 | 986 | 990 | 985 | 0 | 97 |

Direct counts the estimates passing both tests. The final five columns use the trained filters.

| Request | Result | Comparison | Won | Lost | Gain [95% interval] | Low | Cell | Held? | Gained? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Game | Protected vs Eight | 0 | 10 | −1.00 [−1.60, −0.40] | −1.60 | −2.00 | Yes | No |
| Ordinary | Game | Protected vs Plain | 67 | 18 | +4.90 [+3.20, +6.70] | +1.60 | −4.00 | Yes | No |
| Ordinary | Direct | Protected vs Eight | 0 | 2 | −0.20 [−0.50, 0] | −0.50 | −1.00 | Yes | No |
| Ordinary | Direct | Protected vs Plain | 16 | 0 | +1.60 [+0.90, +2.40] | −0.10 | −1.00 | Yes | No |
| Tint | Game | Protected vs Eight | 854 | 1 | +85.30 [+83.10, +87.40] | +72.60 | +68.00 | Yes | Yes |
| Tint | Game | Protected vs Plain | 88 | 4 | +8.40 [+6.70, +10.20] | +3.50 | 0 | Yes | Yes |
| Tint | Direct | Protected vs Eight | 774 | 1 | +77.30 [+74.70, +79.80] | +60.50 | +55.00 | Yes | Yes |
| Tint | Direct | Protected vs Plain | 16 | 0 | +1.60 [+0.90, +2.40] | 0 | 0 | Yes | No |

Gain is in joint percentage points. Low and Cell are the lowest bound and largest single cell drop across all three measures. Held and Gained include the controls.

**Keep small changes that cover much of the picture.** Protected
took the tinted game from 132 to 985 passes. Plain, which simply
kept everything, already gave 901. The gain over Plain was still
8.4 points [6.7, 10.2]. No additional examples or grades went
into either comparison.

There was a real trade on the ordinary requests. Protected cost
ten successes relative to deleting every small coefficient.
The losses stayed inside the two-point allowance. Its 4.9-point
gain over Plain fell just short of the five-point target.
The perfect controls passed throughout. No rule passed on
the competing edit.

### Could we pass just by getting the main effect right?

Yes. Applying only the exact primary change passed the
combined check on 487 requests, including 412 prints
and 75 trails. Applying only the tint never passed.
For the 513 where omitting the tint failed, trained
Protected passed **504** compared with 48 for Eight and
448 for Plain. For the remaining 487, it passed **481**
compared with 84 and 453. Those counts show a benefit
even when losing the tint would fail the score. They
leave open how many individual results got both parts
right. [Omission results](results/accent.json)

The [forecasts](results/accent.json) applied the estimated map directly or added the two errors from the ordinary requests. Neither got a fresh calibration for the tint.

| Request | Change | Model | Forecast | Game | Game minus forecast [95% interval] | Inside ±5? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Protected vs Eight | Direct | −0.30 | −1.00 | −0.70 [−1.30, −0.20] | Yes |
| Ordinary | Protected vs Eight | Two errors | −0.20 | −1.00 | −0.80 [−1.40, −0.30] | Yes |
| Ordinary | Protected vs Plain | Direct | +1.40 | +4.90 | +3.50 [+1.80, +5.30] | No |
| Ordinary | Protected vs Plain | Two errors | +5.60 | +4.90 | −0.70 [−2.65, +1.25] | Yes |
| Tint | Protected vs Eight | Direct | +77.90 | +85.30 | +7.40 [+5.50, +9.40] | No |
| Tint | Protected vs Eight | Two errors | +89.80 | +85.30 | −4.50 [−5.80, −3.25] | No |
| Tint | Protected vs Plain | Direct | +2.10 | +8.40 | +6.30 [+4.50, +8.20] | No |
| Tint | Protected vs Plain | Two errors | +7.40 | +8.40 | +1.00 [−0.90, +2.90] | Yes |

Both shortcuts identified the large benefit of protecting
the tint over Eight. Neither measured its size within the
five-point allowance. The direct check undershot by 7.4
points and the two-error check overshot by 4.5 with a lower
bound of −5.8 on game minus forecast. The two-error check
did meet the target against Plain in both versions.
The result depends on which shortcut we want to replace.

### Did both instructions come through at the requested strength?

A plausible combined image can hide a missing detail.
Before training on the tinted test set, we [added a check](PROTOCOL.md#does-the-trained-image-actually-carry-both-changes).
On each test image, fit the actual RGB change using two
predictors, the exact primary change and the exact tint.
For example, coefficients of 1.0 and 0.4 would mean that
the outline came through in full but the wash reached
only 40% of the requested strength.

Require **both coefficients between 0.75 and 1.25** and
the original combined test on the **same image**. Keep
the 52/64 and 8/16 requirements on each bank. One of
the 64 photographic shapes has no visible outline trail.
This one image fails in all 500 trail requests. Applying
the exact map directly still passed every request.
Applying either component alone failed every request
under the stricter test.

[Direct counts](results/accent-parts-direct.json)
and [trained counts](results/accent-parts-game.json)
are out of 1,000 with 500 per edit. Combined repeats
the original score. The last three columns and both
paired gains use the stricter reading.

| Method | Rule | Combined | Trails + wash | Print + paper | Both strengths |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | Exact | 1000 | 500 | 500 | 1000 |
| Direct | Eight | 217 | 0 | 63 | 63 |
| Direct | Plain | 974 | 287 | 312 | 599 |
| Direct | Protected | 990 | 447 | 337 | 784 |
| Trained | Exact | 1000 | 240 | 168 | 408 |
| Trained | Eight | 132 | 0 | 33 | 33 |
| Trained | Plain | 901 | 82 | 97 | 179 |
| Trained | Protected | 985 | 268 | 70 | 338 |

| Method | Protected vs | Wins | Losses | Both strengths gain [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Direct | Eight | 722 | 1 | +72.10 [+69.50, +74.60] |
| Direct | Plain | 221 | 36 | +18.50 [+15.70, +21.40] |
| Trained | Eight | 305 | 0 | +30.50 [+28.00, +33.00] |
| Trained | Plain | 223 | 64 | +15.90 [+13.00, +18.90] |

**The combined score hid a training problem.** Of 985
trained Protected passes, only 338 recovered both strengths.
That still beats 33 for Eight and 179 for Plain. The result
varied by edit. Protecting the tint took trails from 82 to
268 relative to Plain but **reduced** print passes from 97
to 70. Even when given perfect maps, the game recovered
both strengths just 408 times. The direct version of the
same exact filter passed all 1,000. A better purchase
alone cannot explain that gap.

[Try masking inputs unused by the estimate](SUPPORT.md).
The next comparison keeps the selected examples, seed,
step count and requested RGB changes fixed when testing
the mask. It scores both components separately.

## Where can we still lose the edit?

1. **Which pairs do we buy?** Eight is a budget for this
   mixture of edits and costs. [Compare the price of
   questions and renders](results/costs.html) before
   applying it to a different collection.
2. **Which change do we keep?** A rule that rewards large
   coefficients can erase a color that is faint on each
   pixel. Look at coverage and measure the small effect
   separately when the request has two parts.
3. **What does the trainer do with the estimate?**
   [Compare the same filter with and without unused
   inputs](SUPPORT.md). This keeps the target images
   fixed and makes it possible to test the cost of the
   training step itself.
