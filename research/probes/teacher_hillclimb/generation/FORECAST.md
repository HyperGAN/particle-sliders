# Can a cheap test measure the whole improvement?

[Main results](../../../../docs/research/teacher-generation.md) · [Protocol](PROTOCOL.md#can-two-cheap-checks-predict-a-large-training-gain) · [Forecasts](results/product-plan.csv) · [Outcomes](results/product.json) · [Reproduce](README.md#repeat-the-two-part-forecast)

**Use the forecast to choose which experiments to run. Keep
training for the final comparison.** The two checks predicted
a 55-point gain in one minute of CPU time. A complete change
of teaching method plus up to four judgments raised success
from 392 to 974 out of 1,000 attempts on two simulated edits.
That is 58.2 points. The shortcut put all three main changes
in the right order, but missed our accuracy target for one
of them. It also missed when we switched estimators.

These are controlled tests of learning an image filter.
Success requires recovering the specified effect on two
image banks. The numbers describe that task alone.

## Two checks that catch different mistakes

Suppose we use the same eight purchased pairs, estimate
the same filter and change how we teach it. Applying the
estimated filter directly would predict **exactly zero**
gain. In an [earlier comparison](RECOVERY.md#how-many-requests-changed),
changing how we showed the trainer the same estimate made
the difference between 142 and 295 successes in 320 tries.

Here is a way to forecast the gain when the toy has a known
answer.

1. **Check the purchase.** Apply the estimated filter without
   training. If it fails, predict failure.
2. **Check the teaching.** Give the game perfect examples
   made from the known answer, using that teaching method.
   Use two training seeds per edit and method, eight fits
   total. Reuse those fits for every request.
3. If the first check passes, predict the fraction of the two
   clean fits that pass. Two successes mean 1, one means ½
   and zero means 0. A short purchase always predicts zero.

Call this the **product**. The two checks use the drawings
for the request and the first photo bank. Training on the
purchased estimate is tested on the same drawings and a
separate third bank of photographic shapes. The collector
and trainer never receive the known answer. That answer
enables the clean controls and the scoring.

This is an approximation. A flawed estimate can counteract
a training error. Teaching a perfect filter may be easier
or harder than teaching an approximation. The same
calibration seeds are shared across requests. The intervals
below condition on those eight fits, the two edits and the
photo banks.

## Predict before training

On the [same 1,000 requests](SPARSE.md) cross two decisions.

- **Teaching** uses either 16 fixed textures in the original
  units or 16 textures chosen for the estimate with rescaled
  inputs and targets. Same filter, same game seed, same 128
  updates in Unified v22 on 0.20.1.
- **Asking** permits up to four targeted judgments or none.
  Both versions use the same eight paid pairs. The grading
  decision can change the estimated filter.

We saw earlier results and verified the two calibration seeds
on one example of each edit before stating the rule. We
[froze predictions](results/product-plan.csv) on every
request before fitting the four arms. Each attempt has to
pass on both image banks at raw 1×. Reused identical fits
count in the denominator. We check the teaching inputs,
training arrays, game configuration and seed before reuse.

Compare the product to each of the two checks alone, and
to the earlier **two errors** method. The latter adds the
two calibration errors separately to the estimated map
after scaling the errors by the same 95% used in teaching.
Average those two decisions. All forecasts use the same
earlier images.

Require three actual gains of at least five percentage
points, correct signs and each 95% interval for game
minus forecast **strictly inside ±5 points**. The intervals
use 10,000 paired resamples within the ten combinations
of edit and proposal condition. Two more changes and the
interaction are diagnostics. A useful estimate of the
average gain could still miss which requests change.

## What happened in training?

Counts are out of 1,000. Each prediction column sums the
forecast probabilities. Wrong counts attempts where the
other effect passed on at least one bank.

| Method | Trained | Wrong | Short | Product | Direct | Clean | Two errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed, no grades | 392 | 0 | 0 | 443 | 882 | 500 | 236.5 |
| Fixed, graded | 436 | 0 | 0 | 495 | 993 | 500 | 259.5 |
| Adaptive, no grades | 866 | 0 | 0 | 882 | 882 | 1000 | 869.5 |
| Adaptive, graded | 974 | 0 | 0 | 993 | 993 | 1000 | 980 |

The first three rows are the tests for accuracy in
percentage points. Error means trained gain minus forecast.
Interaction is the extra gain from teaching adaptively when
asking for grades compared to doing so without grades.

| Change | Game | 95% interval | Product | 95% for error |
| --- | ---: | ---: | ---: | ---: |
| Teaching with grades | +53.80 | [+52.20, +55.40] | +49.80 | [+2.30, +5.70] |
| Asking, adaptive | +10.80 | [+8.90, +12.70] | +11.10 | [−0.70, 0] |
| Both | +58.20 | [+56.30, +60.10] | +55.00 | [+1.60, +4.80] |
| Asking, fixed | +4.40 | [+3.20, +5.70] | +5.20 | [−1.40, −0.20] |
| Teaching without grades | +47.40 | [+45.30, +49.50] | +43.90 | [+2.00, +5.10] |
| Interaction | +6.40 | [+4.90, +8.00] | +5.90 | [−0.20, +1.20] |

Changing how we teach a given estimate accounted for most
of the improvement. Adaptive examples and rescaling helped
553 requests and hurt 15 when the estimates included grades.
Keeping the adaptive method fixed, up to four questions
helped another 108 relative to leaving those requests ungraded.
These are overlapping interventions. Adding the last two
counts would double count requests.

The product forecast missed the teaching comparison by four
points. The upper end of the error interval reached 5.7, over
our five-point limit. It overstated the fixed method's chances
on cyan more than the adaptive method's chances. Subtracting
the two forecasts therefore understated the gain. It came
within one point for the extra questions. Neither the rule
that checks just the purchased filter nor the one that checks
only the clean fits can measure both changes.

### Did the simpler alternatives work?

These are the predicted changes on the same requests, in
percentage points. The second table shows the paired 95%
intervals for the error in each primary comparison.

| Change | Product | Direct | Clean | Two errors |
| --- | ---: | ---: | ---: | ---: |
| Teaching with grades | +49.80 | 0 | +50.00 | +72.05 |
| Asking, adaptive | +11.10 | +11.10 | 0 | +11.05 |
| Both | +55.00 | +11.10 | +50.00 | +74.35 |
| Asking, fixed | +5.20 | +11.10 | 0 | +2.30 |
| Teaching without grades | +43.90 | 0 | +50.00 | +63.30 |
| Interaction | +5.90 | 0 | 0 | +8.75 |

| Forecast | Teaching | Asking | Both | All three accurate |
| --- | ---: | ---: | ---: | ---: |
| Product | [+2.30, +5.70] | [−0.70, 0] | [+1.60, +4.80] | No |
| Direct | [+52.20, +55.40] | [−0.70, 0] | [+44.90, +49.20] | No |
| Clean | [+2.20, +5.40] | [+8.90, +12.70] | [+6.30, +10.10] | No |
| Two errors | [−20.45, −16.05] | [−0.65, +0.05] | [−18.30, −14.05] | No |

### Did we get the individual requests right?

For each product forecast these are observed minus predicted
success rates, in points. The last three columns count
individual mistakes and ½ forecasts. Only a prediction
above ½ calls a pass.

| Policy | Overall | Outlines | Cyan | False pass | False miss | At ½ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed, no grades | −5.10 | 0 | −10.20 | 54 | 3 | 0 |
| Fixed, graded | −5.90 | 0 | −11.80 | 62 | 3 | 0 |
| Adaptive, no grades | −1.60 | 0 | −3.20 | 18 | 2 | 0 |
| Adaptive, graded | −1.90 | −0.20 | −3.60 | 21 | 2 | 0 |

Among requests where the trained result changed, Right
counts correct directions. False changes counts predicted
changes among ties. The comparison uses the sign of the
difference in predicted probabilities. The last row counts
signs of differences of differences.

| Change | Gained | Lost | Right | False changes |
| --- | ---: | ---: | ---: | ---: |
| Teaching with grades | 553 | 15 | 495 | 3 |
| Asking, adaptive | 108 | 0 | 108 | 3 |
| Both | 594 | 12 | 544 | 6 |
| Asking, fixed | 44 | 0 | 43 | 9 |
| Teaching without grades | 487 | 13 | 437 | 2 |
| Interaction | 67 | 3 | 58 | 1 |

## Does the shortcut transfer to a different estimator?

We also [predicted](results/product-stress.csv) the
[ranking comparison](FEWER.md) on a different group of
1,000 requests. Each policy receives 96 renders. All three
use the same adaptive teaching method but obtain the filter
by fitting the selected examples together. The original
ranking here also gets the new training examples.

| Method | Trained | Wrong | Short | Product | Direct | Clean | Two errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rank | 551 | 0 | 59 | 673 | 673 | 941 | 560 |
| Wider | 580 | 0 | 3 | 705 | 705 | 997 | 587 |
| Agreement | 912 | 0 | 3 | 954 | 954 | 997 | 914 |

Agreement minus Original rank gained **+36.10
points** [+33.30, +39.00], with 371 wins and 10
losses. This test stands on its own.

| Forecast | Gain | 95% for error | Accurate |
| --- | ---: | ---: | ---: |
| Product | +28.10 | [+5.70, +10.30] | No |
| Direct | +28.10 | [+5.70, +10.30] | No |
| Clean | +5.60 | [+27.80, +33.30] | No |
| Two errors | +35.40 | [−1.30, +2.70] | Yes |

## How much compute does the forecast save?

We timed both sides on the same [CPU host](results/strength-time.json).
We counted user and system CPU time, including starting
each process. The [eight exact reruns](results/product-calibration.json)
took 38.82 seconds and reproduced all
calibration errors exactly. Rebuilding the purchases, both
versions of the teaching examples and all four forecasts
took 18.48 seconds. The first-bank forecasts match
[the original file](results/product-plan.csv) byte for byte.

The total was **57.30 seconds** against
**5,440.11 seconds** for the fixed games alone,
a **94.9×** saving. Those 2,000 attempts required
1,118 fits after 882 exact reuses. The game
clock includes reconstructing the locked purchases and
verifying the forecasts in each shard. It excludes the
adaptive games and final scoring. The two sides share
precomputed image measurements.

This prices a new comparison once the methods are chosen.
The earlier search over 108 demonstration fits used
2,007.12 CPU seconds on another host. The separate ranking
forecast used 101.41 seconds there.
None of the timings include making the photo banks or
developing the simulated edits.

## How much does it cost to find two locations?

The next question is whether the cheap forecast survives
a **different kind of error**. The proposals can all be
sharp and vivid. Some put amber inside a shape and others
put it on the rim. Which deserves more examples? On the
[previous test](STREAM.md#does-the-same-vote-help-with-adaptive-training)
we estimated both locations and asked a few targeted
questions. This time we try paying for fewer renders as
well. The four locations and the two teaching methods
already appeared in development. The 1,000 test draws
are new.

Before showing examples to a reviewer, estimate a map
for each eligible pair. Compare how those maps would
change the **same** subjects. Split the changes into
two groups by their direction. Stop buying at six if
the groups are sufficiently different and each has at
least two candidates including a strong example. We
require intensity of at least 0.85 for the strongest in
each group, and a pairwise cosine of at most 0.5 on
some pair. Otherwise try again at eight, ten, twelve
and finally take sixteen.

We [tried this](results/placement-dev.json) on 768
development requests. For this exploration stop the
vote at a three-vote lead or five, seven or nine
questions, whichever odd limit fits the purchase up
to nine. Direct checks the estimated map and two errors
uses two earlier clean fits. Both use the first photo
bank. The additional search included strength, choice
of direction, how many members to require in each group
and the signal required before stopping. The table
replays the final comparison only.

| Pairs | Direct | Two errors | Mean renders | Mean questions |
| --- | ---: | ---: | ---: | ---: |
| 6 | 682 | 668 | 15.091 | 3.688 |
| 8 | 719 | 709 | 19.997 | 3.831 |
| 10 | 739 | 732.5 | 24.958 | 3.763 |
| 12 | 750 | 749 | 29.901 | 3.753 |
| 16 | 763 | 762 | 39.82 | 3.669 |
| Both | 762 | 758.5 | 21.242 | 3.664 |

### What changed after development?

To keep protection against mistakes, we allow **up to
nine questions** even with a small initial purchase.
Ask about central examples from alternate groups.
A negative answer supports the other group. Stop when
one group leads by three or reaches five votes. If a
vote is unresolved at six or eight examples, extend to
ten, recompute membership and keep each answer with
its example. This works only when one of two groups
is right. The [question rule](placement.py) assumes
binary answers. The experiment simulates 90% accurate
independent votes.

The **Earlier** rule buys sixteen and takes the median
of up to six strong examples in the winning group. It
matches the 75th percentile of their lengths. The
new estimator uses the 87.5th percentile and [removes
weak coefficients](SPARSE.md). Both estimates use the
same limits on changes in scale. Keep this new estimator
fixed and compare buying **sixteen**, starting at
**eight** with a possible extension for a dispute, and
buying until **both groups** look strong.

The [receipts](results/placement-plan.csv) show 490
stops at six, 184 at eight, 148 at ten, 65 at twelve and
113 at sixteen. Of the 148 at ten, 42 followed a dispute
at six. The [pixel replay](results/placement-callbacks.json)
matched every one of 4,000 purchases and its questions
with the rest of the answers hidden. The largest change
in a coefficient from using pixels was below 2 × 10⁻¹¹.

Keep the previous game and raw 1× score. The **Fixed**
alternative teaches the same estimate as Both on the
original textures and scale. The other methods use
16 adaptive demonstrations. All six methods use the
same training seed within each request.

The [test](PROTOCOL.md#how-many-purchases-reveal-two-locations)
requires at least 40% fewer renders against both 16-pair
versions, with at most four questions on average and
nine on any request. Require a paired lower bound above
−2 points on each bank and jointly, no group losing over
five points, and an exact control with at least 124
passes per 125 and no wrong location. For both methods,
at most 1% of requests may pass for a wrong location on
either bank. Also require a one-sided upper 95% bound
below 1% on the rate of **new** wrong locations. A
pass can still include individual errors.

Renders count the mean per request. Checks count all
targeted answers. Every other number counts successes
out of 1,000. A wrong pass means success on the competing
location on either bank. No collection fell short.

| Method | Renders | Checks | Drawings | Photos | Both | Wrong | Direct | Wrong direct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact | — | 0 | 1000 | 1000 | 1000 | 0 | 1000 | 0 |
| Earlier | 39.75 | 3700 | 962 | 975 | 959 | 5 | 982 | 5 |
| Sixteen | 39.75 | 3700 | 989 | 984 | 984 | 5 | 990 | 5 |
| Eight | 19.928 | 3823 | 946 | 944 | 944 | 20 | 949 | 20 |
| Both groups | 21.088 | 3738 | 983 | 982 | 982 | 5 | 987 | 5 |
| Fixed | 21.088 | 3738 | 61 | 128 | 58 | 1 | 987 | 5 |

Each row compares **Both groups minus the named method**.
Gains and the worst cell on either bank or jointly are
in percentage points. Upper is the one-sided limit for
new wrong successes. The last column checks the price
claim. A dash means a diagnostic comparison.

**After training**

| Compared with | Wins / losses | Gain [interval] | Worst | New / removed wrong | Upper | Pass? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sixteen | 6 / 8 | −0.20 [−0.90, +0.50] | −1.60 | 1 / 1 | 0.573% | Yes |
| Earlier | 32 / 9 | +2.30 [+1.10, +3.50] | −0.80 | 1 / 1 | 0.573% | Yes |
| Eight | 44 / 6 | +3.80 [+2.50, +5.20] | 0 | 1 / 16 | — | — |
| Fixed | 927 / 3 | +92.40 [+90.70, +94.00] | +64.80 | 4 / 0 | — | — |

**Direct application**

| Compared with | Wins / losses | Gain [interval] | Worst | New / removed wrong | Upper | Pass? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sixteen | 3 / 6 | −0.30 [−0.90, +0.30] | −0.80 | 1 / 1 | 0.573% | Yes |
| Earlier | 11 / 6 | +0.50 [−0.30, +1.30] | −0.80 | 1 / 1 | 0.573% | Yes |
| Eight | 41 / 3 | +3.80 [+2.60, +5.10] | 0 | 1 / 16 | — | — |
| Fixed | 0 / 0 | 0 [0, 0] | 0 | 0 / 0 | — | — |

**Stop when both locations have credible examples.** This
passed the price test against both 16-pair methods. Against
the stronger one it saved **46.95% of renders** and gave
982 successes instead of 984. The drop on drawings alone
was 0.6 points [0.1, 1.2]. That small loss is consistent
with our two-point allowance. Review cost an extra 38
answers across 1,000 requests.

The five wrong passes in each method were not all on the
same requests. One new error came in and one went away.
The upper bound on *new* wrong passes was 0.573%. The
corresponding upper bound on the **total** error rate was
1.258%. We cannot promise fewer than 1% errors in use.

**How we chose the price mattered.** Starting at eight
saved another 1.16 renders per request but lost 38 net
successes and produced 20 wrong passes. To match the
21.088-render mean without looking, use Sixteen on 5.85%
of requests and Eight on the rest. The expected result
is 946.3 trained successes and 19.1 wrong passes. The
same mixture gives 951.4 direct successes against 987
for Both groups. These are expectations over random price
choices. The two locations and simulated votes are much
simpler than real requests.

### Did the forecast transfer?

For the teaching change from **Fixed to Both groups**,
compare the gain in joint passes. Error is game minus
forecast in points. As before, require an actual gain
of five points, positive lower bound and the whole
error interval strictly inside ±5 points.

| Forecast | Fixed | Both groups | Gain | Error [interval] | Pass? |
| --- | ---: | ---: | ---: | ---: | ---: |
| Product | 0 | 987 | +98.70 | −6.30 [−7.80, −4.80] | No |
| Two errors | 7.5 | 980 | +97.25 | −4.85 [−6.25, −3.55] | No |
| Direct | 987 | 987 | 0 | +92.40 [+90.70, +94.00] | No |
| Clean | 0 | 1000 | +100.00 | −7.60 [−9.30, −6.00] | No |

The same teaching change under the product, by location.

| Location | Game | Product | Error |
| --- | ---: | ---: | ---: |
| Background | +97.60 | +98.00 | −0.40 |
| Displaced | +97.60 | +98.40 | −0.80 |
| Interior | +83.60 | +98.80 | −15.20 |
| Rim | +90.80 | +99.60 | −8.80 |

The other product forecasts keep Both groups as
the candidate. A small error on a price comparison
does not ensure a small error on a teaching change.

| Compared with | Prediction | Error [interval] | Within five? |
| --- | ---: | ---: | ---: |
| Sixteen | −0.30 | +0.10 [−0.30, +0.50] | Yes |
| Earlier | +0.50 | +1.80 [+0.80, +2.80] | Yes |
| Eight | +3.80 | 0 [−0.50, +0.60] | Yes |
| Fixed | +98.70 | −6.30 [−7.80, −4.80] | No |

The product estimated the price effects within the
five-point allowance, including the full uncertainty
intervals. **All four forecasts missed the teaching
test.** The product expected zero successes with fixed
demonstrations. Training actually got 58. The largest
overestimate of the gain was inside the shape, at 15.2
points. Combining two passing or failing checks loses
information about **how** each fit failed. A bad fit
on the perfect target can still pass on some imperfect
estimates. A direct preview misses the entire gain
because both methods apply exactly the same estimate
before training.

On the [same CPU](results/placement-time.json) the
six sets of first attempts took 28,511.14 CPU seconds.
Rebuilding the purchases and forecasts for these plans
took 40.78 seconds. Repeating all [16 clean fits](results/placement-calibration.json)
cost another 70.31. Together this was
256.6× faster than running all six sets.
The timed forecasts matched the earlier plans exactly.
This comparison excludes exploration, verification and
scoring on the third photo bank. The public development
replay took 25.27 CPU seconds on the other host.

[Repeat the purchase test](README.md#stop-when-both-locations-are-clear) · [Inspect the matched scores](results/placement.json)

## Did the choice of seeds matter?

We used the same two clean training seeds to choose the
teaching method and to predict the gains. We know how
well these two fit the [selection result](FEWER.md#could-the-cheap-test-show-the-full-gain-this-time).
Before scoring the other four changes here, we
[planned a sensitivity check](PROTOCOL.md#did-we-just-use-two-lucky-calibrations)
using every exact fit from the earlier [teaching study](RECOVERY.md).
The 960 fits include both methods with 160 paired seeds per
original edit and 40 per location. None shares a seed with
the two originals or with the requests under test.
[Repeat the calculation](README.md#try-other-calibration-seeds).

We compared each forecast with the actual gain on the same
1,000 requests. The interval for the error uses paired
resampling of **requests** with the historical panel held
fixed. The last two columns hold the requests and their
trained outcomes fixed and vary the **calibration seeds**
instead. They give the chance a prediction lands strictly
within five points of the measured gain if we sample two
or eight seeds per edit from this history with replacement.
A seed applies to every request for that edit and to both
teaching methods. Draws are independent across edits.

These two probabilities concern the *point forecast* on
this sample. They do not require its uncertainty interval
to fit inside five points. The [historical calculation](results/calibration.json)
uses the exact distribution of the sums for this panel.
The eight-seed check and the full history are separate
from the cost of the original two-seed forecast.

Gains and errors in percentage points. Original uses the two
initial seeds. History uses all the earlier exact fits.
Add replays each training error on the purchased estimate.
Product multiplies direct success by clean success.

| Gain | Rule | Game | Original | History | Game − history [95%] | Two | Eight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Selection | Product | +36.10 | +28.10 | +28.10 | +8.00 [+5.70, +10.30] | 0% | 0% |
| Selection | Add | +36.10 | +35.40 | +35.07 | +1.03 [−0.46, +2.51] | 95.0% | >99.9% |
| Teaching | Product | +53.80 | +49.80 | +50.80 | +3.00 [+1.31, +4.69] | 96.3% | 99.1% |
| Teaching | Add | +53.80 | +72.05 | +64.82 | −11.02 [−13.27, −8.83] | 51.2% | 15.0% |
| Asking | Product | +10.80 | +11.10 | +11.10 | −0.30 [−0.70, 0] | 100% | 100% |
| Asking | Add | +10.80 | +11.05 | +11.03 | −0.23 [−0.59, +0.04] | 100% | 100% |
| Both | Product | +58.20 | +55.00 | +55.89 | +2.31 [+0.72, +3.90] | 96.3% | 99.1% |
| Both | Add | +58.20 | +74.35 | +67.85 | −9.65 [−11.71, −7.62] | 55.0% | 20.4% |
| Location | Product | +92.40 | +98.70 | +98.70 | −6.30 [−7.80, −4.80] | 0% | 0% |
| Location | Add | +92.40 | +97.25 | +97.00 | −4.60 [−5.96, −3.31] | 34.8% | 64.7% |

Using the full history brought the product's teaching
error interval inside five points. The two-seed result
still missed. Even the full history left the product
off by eight points on selection and 6.3 on location.
For those two comparisons no random draw of two or eight
historical seeds got the product within five points.

Replaying training errors worked well for selection.
It was unreliable for teaching and combining the changes.
In those cases taking eight seeds instead of two made
the estimate more consistently wrong. For location it
got closer, but the interval still extended to −5.96
points. Choosing whichever rule did best on each row
would use the very outcomes we wanted to predict.

## What would I trust the toy to do?

Use the direct score to screen a cheaper purchase when the
teaching method is already reliable. Try a few clean fits
with both sets of demonstrations whenever teaching changes.
They can flag a large opportunity quickly. Freeze a forecast
and run the paired comparison before putting a number on the
gain. Keep an exact control, a wrong-location check and the
breakdown by effect. Extra calibration seeds cannot repair
every bad forecast.

[Compare the methods at your own prices](results/costs.html) · [Run the comparison](README.md) · [Test a change before decoding](FIELD.md)
