# How do I teach a filter the game can actually learn?

**Show the same estimate on different examples.** On a
controlled two-edit test, switching the training examples
and their scale took **142 to 295 of 320** first attempts
past both tests. On four placement edits it took **5 to
155 of 160**. The trainer, seed, number of steps, paid
pairs and filter to be taught stayed fixed within each
comparison. We counted every collection.

**Check whether you need training at all.** The estimated
linear maps can also run directly. That gave **309 of 320**
and **158 of 160**. A generative slider may still need to
learn the change within a network. This test isolates what
can go wrong during that step.

![Two versions of the same teaching problem across six edits. The bars count successes on drawings and photographic shapes together.](results/recovery.png)

The illustration shows the first request of the first
condition for each edit and one common drawing. A visible
tint can miss the numerical test even when the difference
is hard to see at this size. The bars show full results.
[Recreate the figure](README.md#repeat-the-adaptive-texture-test)
or [try the method](README.md#teach-a-filter-on-adaptive-textures).
The [print study](PRINTS.md) asks a different question,
whether prompting an image generator supplies useful teachers.

## What changes in training?

The [fixed texture test](GEOMETRY.md) lost **all 160** clean
outline fits. This was a useful failure. We knew the exact
filter and we could make any training images we needed.
The question was which images made it easy for the game to
learn the filter in its 128 updates.

On the old textures an outline changed a lot of pixels. Its
typical RGB change had length 25.36, compared with 13.92
on drawings. The [trainer](../field.py) decorrelates the input
features but keeps the size of the RGB target. After training,
outlines were too faint and some color landed elsewhere.
The same issue can run the other way. A small error on a
texture can overwhelm a subtle edit on a new subject.

We tried choosing the textures separately for **each estimate**
and changing the units used to teach it. The procedure sees
the 13 × 3 map estimated from the purchased pairs. It uses
neither a correct answer nor an example from either test set.

1. Start with [375 inexpensive gray fields](textures.py)
   varying in pattern size, density and contrast. Use the
   full-rank candidates. For each empty slot choose the field
   that best limits the predicted error **as a fraction of the
   requested change** on the harder of two collections. The
   collections are 384 training drawings and 128 grayscale
   photographs used to construct the placement tasks.
2. Apply the estimated filter to the 16 chosen fields. Measure
   the root mean square length of their RGB changes. To bring
   that length to 13, multiply the input features and desired
   changes by the **same** factor, limited to ¼ through 4.
3. Train once. The exported filter goes straight onto ordinary
   inputs at 1×. No test target sets its strength.

If a filter `W` explains the original pairs, `X W = Y`,
then `(s X) W = s Y`. The least-squares solution for these
full-rank examples stays the same. But the numerical path
taken by the game can change, especially when it has a fixed
number of steps. We measure the result after those steps.

<details>
<summary>How the texture score works</summary>

For a collection of feature matrices, use their average
product $H = \operatorname{mean}(X^\top X)$. Its expected
squared RGB change under the estimate is
$E(H) = \operatorname{tr}(W^\top H W)$. For a candidate
teaching collection $H$ and each reference collection $G$,
the [score](relative.py) takes the worse of

$$
\max(3.25^2,E(H))\,
\frac{\operatorname{tr}((H+10^{-8} I)^{-1} G)}{13\,E(G)}.
$$

The trace measures how much error in the decorrelated
training coordinates could spread to a different collection,
assuming equally variable error in every direction. Division
by the reference energy makes it relative. The first factor
accounts for changing units with a maximum fourfold increase.
The factor stays fixed in this formula when testing different
training lengths. Each addition uses the average product
after adding that field. Ties favor the first candidate.
For negligible reference signal the rule uses the fixed
textures. This is a heuristic to choose teaching examples.
Only the final training runs can test the assumption about
the errors.

</details>

## A small search with exact answers

We used two common training seeds for each of six known
filters. Keeping the fixed textures and [changing only the units](results/units-choice.json)
reduced the largest relative root mean square error from
58.23% to 21.61%. The best of four lengths was 15. But
even then one fit put the tint on the rim correctly on just
**one drawing out of 384**. A different approach, keeping
[only fields with change lengths from 10 to 15](results/band-choice.json)
and using the original units, missed all 384 for one rim fit.

The final [development choice](results/relative-choice.json)
included both alternatives and the relative score at three
lengths. The search used 108 game fits in total. Each row
below covers 12 fits on the same 512 inputs. Worst fraction
means the lowest fraction of passing scenes within one edit,
seed and input bank. Worst error means the largest relative
RMS error across edits and banks after pooling the two
seeds. We chose by worst fraction first, then worst error.
The counts reuse scenes, so they are descriptive.

| Development choice | Passes / 6,144 | Worst fraction | Worst error |
| --- | ---: | ---: | ---: |
| Length 10–15, original units | 4917 | 0.00% | 27.15% |
| Fixed textures, scale to 15 | 4906 | 0.26% | 21.61% |
| Relative error, scale to 11 | 5112 | 0.00% | 31.62% |
| Relative error, scale to 13 | 6140 | 98.44% | 11.88% |
| Relative error, scale to 15 | 6136 | 98.44% | 19.17% |

Both 13 and 15 reached 126/128 in the worst case.
We kept **13** because it had smaller worst relative error.
The four misses at that setting all involved the interior
on the 128 photographic inputs. Here is what happened when
we held the rule fixed and tried [four further training seeds](results/relative-validation.json)
on the same inputs.

| New seeds | Drawings / 1,536 | Photos / 512 | Worst fraction | Worst error |
| --- | ---: | ---: | ---: | ---: |
| Outlines | 1536 | 512 | 100.00% | 11.93% |
| Cyanotype | 1536 | 512 | 100.00% | 4.92% |
| Interior | 1536 | 507 | 97.66% | 4.63% |
| Rim | 1536 | 512 | 100.00% | 6.21% |
| Shifted copy | 1536 | 512 | 100.00% | 7.22% |
| Background | 1536 | 512 | 100.00% | 3.28% |

Across those 24 fits, **12,283 of 12,288** scene checks
passed. The same edit on the same distribution accounted for
all five misses. The worst fraction was still 125/128. This
shows that perfect examples can survive different training
seeds on these two collections. We still need to test errors
in the estimates and unfamiliar shapes.

## Test on 480 fresh requests

We saved the [purchase, chosen pairs, texture IDs, scale and
forecasts](results/recovery-plan.csv) before starting any of
the 3,040 game fits. The [protocol](PROTOCOL.md#a-separate-test-on-new-requests-and-a-third-photographic-bank)
specifies two panels. They share a training budget and
evaluation method. The edits and kinds of feedback differ,
so we keep their results separate.

**Both** means a single unadjusted filter passed two tests,
one on 64 drawings and one on 64 new photographic inputs. It needs 52 successes per bank including at
least eight of 16 per group. For each scene we allow 25% error
in strength and 15% unwanted change relative to the desired
signal. A scene with zero signal fails. **Wrong** counts
requests where the competing effect passed on either bank.
An incomplete collection always misses. The [new photographs](print-subjects.txt)
supply grayscale shapes, with the same mathematical edits as
on drawings. Learning a style from prompted photographs is a
[different test](PRINTS.md).

The exact controls supply the right answer for free. The
stopped controls use [early collection](STREAM.md) with the
same price and the **same estimated filter** in each pair.
Fixed uses the earlier 16 textures and original units. Adaptive
uses the rule above. The remaining comparisons all use the
adaptive rule. The trainer, 128 steps and seed stay the same
within each request.

We also [replayed the 480 stopped collections](results/recovery-callbacks.json)
through the acquisition code with actual pixel arrays. The
decisions matched. Replacing the stored feature products
with pixels changed the largest coefficient by less than
7 × 10⁻¹². Using those new estimates at the next step chose
the identical ordered textures on all 480 requests. The
largest difference in any training input or RGB target was
less than 1.6 × 10⁻¹¹. These are simulated collections with known changes,
so a render here counts one image called for by the rule.

### Outlines and cyanotypes

Each row includes ten combinations of request and prompt
condition, 32 draws apiece. Renders include every neutral
and proposed edit. Graded counts eligible pairs that received
a targeted score. Both columns show means per request.
The stopped plan starts at least 24 subjects and aims for
16 pairs from different subjects. Its top six estimate the
direction of the change and all 16 set the desired strength.
The all-16 variant keeps the same pairs and also uses them all
for direction. Full buys two proposals for all 32 subjects.

| Method / 320 | Renders | Graded | Short | Drawings | Photos | Both | Wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact · fixed | — | — | 0 | 157 | 160 | 157 | 0 |
| Exact · adaptive | — | — | 0 | 320 | 320 | 320 | 0 |
| Stop · fixed | 50.01 | 18.33 | 0 | 142 | 156 | 142 | 0 |
| Stop · adaptive | 50.01 | 18.33 | 0 | 295 | 296 | 295 | 0 |
| Stop · all 16 | 50.01 | 18.33 | 0 | 182 | 186 | 162 | 0 |
| Full · all 16 | 96.00 | 47.06 | 0 | 245 | 246 | 241 | 0 |
| Full · six | 96.00 | 47.06 | 0 | 258 | 256 | 254 | 0 |

The game learned the exact reference on every request
with adaptive teaching. The old fixed examples failed the
control on **every outline request**. This matters when
interpreting the low score of Stop · fixed. We cannot
attribute those losses to bad examples from the collector.

With adaptive teaching, the six highest-ranked pairs
determined direction more reliably than all 16 on the
stopped collection. Keeping the purchases, selection and
strength rule fixed, the change was **162 to 295**, with
139 gains and six losses. Using the six also helped at the
higher price, by a much smaller amount.

### Putting the same color in the right place

These four edits have either one third or two thirds of
proposals in the correct location on average. There are
20 draws per combination. The [grouping rule](modes.py)
can use up to five binary questions to identify a minority
that shows the right change. The reader is simulated, with
independent 90% accuracy. Review all asks about every eligible
proposal. Asked is the mean number of those judgments.
The [separate sensitivity test](STREAM.md) examines correlated
mistakes and extra votes.

| Method / 160 | Renders | Asked | Short | Drawings | Photos | Both | Wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact · fixed | — | — | 0 | 0 | 3 | 0 | 0 |
| Exact · adaptive | — | — | 0 | 160 | 160 | 160 | 0 |
| Stop · fixed | 48.12 | 3.38 | 0 | 5 | 19 | 5 | 0 |
| Stop · adaptive | 48.12 | 3.38 | 0 | 155 | 157 | 155 | 0 |
| Review all | 48.12 | 19.13 | 0 | 123 | 130 | 123 | 8 |

Both review policies bought the same 7,700 renders. Asking
about representative proposals took **540** answers, against
**3,061** for asking about every eligible pair. That saved
82.4%. The complete policy graded every proposal but did
not group them the same way. This comparison changes which
answers get bought and how the examples are combined.

We observed no wrong-location success with the five-question
policy. The one-sided upper bound on that risk is still
1.85% across 160 tries. The result meets the stated *observed*
1% limit. It does not establish that the true rate is below
1%. Wrong answers can cluster when a reader misunderstands
the request. See the [stress test](STREAM.md).

## How many requests changed?

The columns count fits that passed on both banks. Wins,
losses and net changes below compare the two stopped fits,
keeping the collection, selected teachers and estimate
fixed. Intervals are paired 95% bootstrap intervals from
10,000 resamples within the same conditions. They describe
variation over requests on these image banks. Changes and
bounds are in percentage points.

| Edit | Draws | Exact fixed | Exact adaptive | Stop fixed | Stop adaptive | Wins | Losses | Gain [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Outlines | 160 | 0 | 160 | 0 | 141 | 141 | 0 | +88.12 [+83.12, +92.50] |
| Cyanotype | 160 | 157 | 160 | 142 | 154 | 12 | 0 | +7.50 [+3.75, +11.88] |
| Interior | 40 | 0 | 40 | 4 | 39 | 35 | 0 | +87.50 [+77.50, +95.00] |
| Rim | 40 | 0 | 40 | 1 | 40 | 39 | 0 | +97.50 [+92.50, +100.00] |
| Shifted copy | 40 | 0 | 40 | 0 | 36 | 36 | 0 | +90.00 [+80.00, +97.50] |
| Background | 40 | 0 | 40 | 0 | 40 | 40 | 0 | +100.00 [+100.00, +100.00] |

The sparse edits accounted for most of the change. Cyanotype,
which already passed the fixed control on 157 of 160 requests,
improved by 12. Neither panel lost a **joint** success from
changing the demonstration. A win on one bank alone may
still disappear. We use the [stored coefficients](results/recovery-weights.csv)
for both tests.

### Separating better training from lower prices

Compare the adaptive stopped rule against each alternative.
Worst gives the largest loss or smallest gain within any
condition on the joint result or either bank alone. Drawings
and Photos give the lower confidence bounds on each bank.
Loss bound is a separate one-sided 95% upper limit on the
chance of losing a request on the joint measure, ignoring
wins. A gain requires at least five points, a positive lower
bound for the joint change, no condition losing over five
points and no increase in wrong answers.

We credit a saving only when all three lower bounds exceed
−2 points with the same five-point limit on losses in any
condition. For the two edits this must hold against both
full-price methods within 60 renders on average. For
placement we need at least an 80% reduction in judgments,
at most five per request and no more than 1% observed
wrong-location successes.

The exact controls must pass all but at most one request
in each condition with no wrong answers. For the two edits
the new plans must also have zero wrong answers. A failed
control disqualifies the claim even if the total improves.

| Alternative | Wins | Losses | Gain [95% interval] | Worst | Drawings | Photos | Loss bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two edits · Stop · fixed | 153 | 0 | +47.81 [+44.69, +50.94] | −3.12 | +44.69 | +41.25 | 0.93 |
| Two edits · Stop · all 16 | 139 | 6 | +41.56 [+36.25, +47.19] | 0 | +30.00 | +29.06 | 4.36 |
| Two edits · Full · all 16 | 65 | 11 | +16.88 [+12.50, +21.56] | −9.38 | +11.25 | +11.25 | 6.53 |
| Two edits · Full · six | 53 | 12 | +12.81 [+8.44, +17.19] | −9.38 | +7.19 | +8.44 | 6.94 |
| Placement · Stop · fixed | 150 | 0 | +93.75 [+90.00, +96.88] | +60.00 | +90.00 | +81.25 | 1.85 |
| Placement · Review all | 32 | 0 | +20.00 [+14.38, +25.62] | 0 | +14.38 | +11.25 | 1.85 |

**Both teaching gains passed.** The placement policy also
cleared its saving rule. The stopped two-edit policy beat both
full plans on average, but the price cut failed the test for
individual conditions. When prompts carried little information
for cyanotype, it lost three joint passes out of 32 against
Full · six. A 9.38-point loss exceeds the five-point limit.

These statements concern [3,040 game attempts](results/recovery.json)
on the same 480 requests. We used the released 0.20.1 game.
The 20 training processes used **21,025 CPU seconds** in total
on the second machine. Reconstructing collections, measuring
outputs and checking for display changes are separate costs.

## Which part of the training change helped?

The first comparison changed both the textures and the scale
of the training data. We added [one step between the two](PROTOCOL.md#how-much-did-choosing-different-fields-add)
on the same requests. Keep the fixed textures and scale their
features and RGB changes together to aim for length 13. We
[locked all 960 attempts](results/normalized-plan.csv) before
reading out the adaptive results.

The table counts joint passes out of 320 requests for the two
edits and 160 for placement. Δ Length is the change in **passes**
from matching the training length on fixed textures. Δ Fields
is the further change from choosing the textures separately for
each filter while keeping the same rule for the length. Doing
the steps in the other order could give different answers.

| Panel | Map | Fixed | Fixed at 13 | Adaptive at 13 | Δ Length | Δ Fields |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two edits | Exact | 157 | 302 | 320 | 145 | 18 |
| Two edits | Stopped | 142 | 229 | 295 | 87 | 66 |
| Placement | Exact | 0 | 118 | 160 | 118 | 42 |
| Placement | Stopped | 5 | 104 | 155 | 99 | 51 |

Each row below uses the stopped collection. Worst covers
all conditions on either bank or jointly. We also asked
whether [two calibration fits per effect](results/normalized-pilot.json)
could predict each gain. Miss gives the paired 95% interval
for game minus forecast in percentage points. The whole
interval must fall inside ±5 points.

| Panel | Step | Wins | Losses | Gain [95% interval] | Worst | Predicted | Miss | Within five? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two edits | Match length | 87 | 0 | +27.19 [+23.12, +31.25] | 0 | +53.28 | [−30.94, −21.41] | No |
| Two edits | Choose fields | 68 | 2 | +20.62 [+16.88, +24.69] | −3.12 | +1.56 | [+14.84, +23.28] | No |
| Placement | Match length | 101 | 2 | +61.88 [+55.00, +68.75] | +35.00 | +45.94 | [+9.06, +22.50] | No |
| Placement | Choose fields | 52 | 1 | +31.88 [+25.00, +38.75] | 0 | +52.50 | [−27.19, −14.06] | No |

**Both parts mattered.** Keeping the textures and
changing the units raised the stopped two-edit result
from 142 to 229, and placement from 5 to 104. Those
are large observed differences. But even with the
exact map, the new units alone missed the control on
both panels. We would not adopt that change by itself.

**Choosing the examples added another 66 and 51
successes.** Only that combination passed the exact
controls. At the same target length, the additional
gains passed the paired test on both panels. On the
two edits the simple forecast assigned just 1.56
points to the choice of fields. We measured 20.62
points. None of the four intermediate forecasts met
the five-point requirement. See the [matched
comparison](results/normalized.json).

## Could a cheap test have predicted the improvement?

A direct test applies the estimated map. Because the two
demonstrations specify exactly the same map, it has to
predict **zero** gain from the change in training.
For a second forecast we measured the difference between
the filter learned on each of the first two exact calibration
seeds and its target. We added each of these errors to the
new estimate and averaged the two resulting pass indicators.
Each forecast uses drawings and the first photographic
test bank. The game uses drawings and the third bank.

A third forecast, **Length**, uses the very same two fits
differently. In the units sweep, increasing the size of
the interior tint in training from 12 to 18 barely moved
the size learned, from 12.63 to 12.60 on the first seed.
For outlines the corresponding lengths were 13.54 and
16.53. Before seeing these new game outcomes, we tried the
[fixed-length approximation](length_forecast.py) on every
edit. Transfer the errors in the trainer’s decorrelated
coordinates. Keep the direction of the estimated change
but give it the length of the exact training target in
those coordinates. Then add the earlier training error.
Only this forecast uses that adjustment. All game inputs
and the [earlier forecasts](results/recovery-plan.csv)
stay the same.

Miss is observed minus predicted change in percentage
points. We required the **whole** paired 95% interval for
that error to fit inside ±5 points. The primary test in
each panel is against Stop · fixed. These intervals
condition on the two calibration errors, which also helped
choose the rule.

| Alternative | Predictor | Predicted | Observed | Miss [95% interval] | Within five? |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two edits · Stop · fixed | Direct | 0 | +47.81 | +47.81 [+44.69, +50.94] | No |
| Two edits · Stop · fixed | Two errors | +54.84 | +47.81 | −7.03 [−10.94, −3.12] | No |
| Two edits · Stop · fixed | Length | +50.62 | +47.81 | −2.81 [−5.94, +0.47] | No |
| Two edits · Stop · all 16 | Direct | +27.50 | +41.56 | +14.06 [+10.00, +18.44] | No |
| Two edits · Stop · all 16 | Two errors | +33.75 | +41.56 | +7.81 [+3.59, +12.19] | No |
| Two edits · Stop · all 16 | Length | +34.38 | +41.56 | +7.19 [+2.81, +11.56] | No |
| Two edits · Full · all 16 | Direct | −2.81 | +16.88 | +19.69 [+15.62, +23.75] | No |
| Two edits · Full · all 16 | Two errors | +12.81 | +16.88 | +4.06 [+0.47, +7.66] | No |
| Two edits · Full · all 16 | Length | +16.09 | +16.88 | +0.78 [−2.66, +4.38] | Yes |
| Two edits · Full · six | Direct | −3.44 | +12.81 | +16.25 [+12.50, +20.00] | No |
| Two edits · Full · six | Two errors | +10.16 | +12.81 | +2.66 [−0.62, +6.09] | No |
| Two edits · Full · six | Length | +12.97 | +12.81 | −0.16 [−3.59, +3.28] | Yes |
| Placement · Stop · fixed | Direct | 0 | +93.75 | +93.75 [+90.00, +96.88] | No |
| Placement · Stop · fixed | Two errors | +98.44 | +93.75 | −4.69 [−8.12, −1.88] | No |
| Placement · Stop · fixed | Length | +98.12 | +93.75 | −4.38 [−7.50, −1.56] | No |
| Placement · Review all | Direct | +17.50 | +20.00 | +2.50 [−0.62, +5.62] | No |
| Placement · Review all | Two errors | +19.06 | +20.00 | +0.94 [−1.56, +3.75] | Yes |
| Placement · Review all | Length | +18.75 | +20.00 | +1.25 [−1.56, +4.06] | Yes |

For the main comparison each forecast also assigns a
probability to each stopped fit. These are predicted joint
counts for the two demonstrations and mean squared probability
error over both sets of attempts. Lower error is better.

| Panel | Predictor | Fixed | Adaptive | Error |
| --- | ---: | ---: | ---: | ---: |
| Two edits | Direct | 309.0 | 309.0 | 0.2828 |
| Two edits | Two errors | 114.5 | 290.0 | 0.0816 |
| Two edits | Length | 123.5 | 285.5 | 0.0547 |
| Placement | Direct | 158.0 | 158.0 | 0.4875 |
| Placement | Two errors | 0.0 | 157.5 | 0.0242 |
| Placement | Length | 0.0 | 157.0 | 0.0234 |

Neither primary comparison passed the ±5-point test. Length
came closest, off by 2.81 points on two edits and 4.38 on
placement. In both cases the interval extended beyond five.
For the two full-price comparisons, Length did clear that
bar. Both calibrated methods passed for the switch from full
review to representative questions.

The [cheap forecast](results/length-forecast.json) can help
choose experiments. It is a poor reason to skip training
checks when the decision turns on a few points. The direct
method's zero prediction is particularly instructive. It
can measure the quality of what we supply but cannot tell
us whether the trainer will learn it.

## Can we buy just enough training to check the gain?

The [first stopping rule](SEARCH.md#can-we-stop-sooner-when-few-pairs-change)
works best when almost every pair ties. In this trial the
pilot predicted many changes. We can exploit **predictable**
changes by counting mistakes one fit at a time.

Take one comparison of two methods on the same n requests.
Start from a predicted pass or failure for each of 2n fits.
A surprise on any fit can only move the gain in one direction.
For example, discovering that the cheaper plan actually
worked adds a win. Discovering that the comparator worked
subtracts one. Put these two kinds of potential corrections
in separate sets.

We [fixed three designs](results/corrections-plan.json) before
training. All three use the same error limit.

- **Calibration** inspects every fit on which the four
  predictions from the two training seeds disagree. It uses
  the unanimous prediction on the rest. Training those pilots
  costs two fits per edit and demonstration.
- **Direct** predicts the effect of the supplied map on both
  forecast banks without any game training.
- **None** starts from all failures. It checks how much
  information the other designs actually bought.

In each set inspect a random 25%, then 45%, then 65%,
rounding up. Stop when the interval for the gain is at
most ten points wide. Use its midpoint. If that never
happens, train every remaining fit.

<details>
<summary>Why this controls the error even if the predictions are bad</summary>

Fix the selected requests, demonstrations, fits and their
outcomes. Randomize the two orders independently. Each
count of surprising results at one look is a sample without
replacement. For any proposed pair of totals we can compute
both tail probabilities exactly. A large positive total
combined with a small negative total can be ruled out by
observing few positive and many negative corrections.
Multiply the corresponding inclusive tail probabilities.
Reverse them to test the opposite possibility.

Reject a pair of totals if either product is 0.001 or less.
The [bound](PROTOCOL.md#can-we-certify-an-estimate-when-a-large-fraction-of-requests-change)
allows for both directions at all three looks. Intersect the
surviving ranges of net totals and take the midpoint once
they are sufficiently narrow. An empty intersection triggers
full inspection. The [implementation](corrections.py)
uses integer counts. The [tests](test_corrections.py) check
them against direct enumeration.

For a single comparison fixed in advance, over random orders
the chance of missing its full-panel gain by more than five
points is under 5%. The guarantee does not apply after
choosing the cheapest reported method, to repeated orders
until an answer looks good, or to requests outside this
panel. A five-point error can still reverse a close ranking.

</details>

We actually ran every fit to check the replay. Each entry
below shows **training attempts including the calibration
cost** followed by the signed error in percentage points.
We count the calibration cost separately in each comparison,
without sharing a fit across comparisons. The original
development search and purchase of teaching images are
outside this budget. The [complete results](results/corrections.json)
include the interval and counts at every look.

| Alternative | Full fits | Gain | Calibration | Direct | None |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two edits · Stop · fixed | 640 | +47.81 | 351 (−2.03) | 640 (0) | 640 (0) |
| Two edits · Stop · all 16 | 640 | +41.56 | 452 (−1.09) | 417 (−0.47) | 640 (0) |
| Two edits · Full · all 16 | 640 | +16.88 | 446 (+1.88) | 640 (0) | 640 (0) |
| Two edits · Full · six | 640 | +12.81 | 441 (−0.47) | 417 (−0.62) | 416 (−0.78) |
| Placement · Stop · fixed | 320 | +93.75 | 226 (−3.75) | 208 (−4.06) | 208 (−2.50) |
| Placement · Review all | 320 | +20.00 | 221 (+0.62) | 209 (−1.56) | 320 (0) |

For the primary two-edit comparison, the calibrated
inspection used **351 instead of 640 fits** including
the pilot. The gain estimate was 2.03 points too low.
It was the only strategy to save work in this comparison.
On placement, starting from all failures or from the direct
estimate took just 208 of 320 fits. Calibration cost 226.
For this replay there was little value in a more elaborate
pilot on a nearly unanimous change.

## Could a weaker target help the full-price plan?

Two of our forecasts predicted a surprise. Buying more
proposals might **reduce** the chance of success. The
additional proposals give us more strong examples to choose
from. Taking the upper quartile of their strengths can ask
for too much change. The game can amplify the error.

Before reading out those fits we [screened 13 strengths](results/strength-search.json)
on the 320 earlier development requests, 80% through 110%
in steps of 2.5 points. Use the two errors from exact
calibration to predict the trained filters. Choose the
single setting with the best worse result across the two
prices. The [screen](strength_search.py) took **11.82 CPU
seconds** with the earlier calibration fits in hand. It
chose **95%**. Joint predictions at the full price improved
from 256 to 317 of 320, at the stopped price from 291 to
305.5. The direct prediction changed by zero and −2
respectively. No further game fit entered the choice.

We [fixed a second test](PROTOCOL.md#test-95-teaching-strength-on-new-draws)
on 320 new draws with the same test banks. Within each price
we kept every purchase, judgment, choice of 16 and top six.
We multiplied the estimated map by 0.95 **before** choosing
textures and units. Both games used the same training seed.
Both exported filters ran at the same 1× setting. As before,
the exact control checks the original task with no reduction.
Outlines and Cyan are joint passes by effect. A request can
only pass when its single fit works on both banks.

| Game / 320 | Renders | Graded | Short | Drawings | Photos | Outlines / 160 | Cyan / 160 | Both | Wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact | — | — | 0 | 320 | 320 | 160 | 160 | 320 | 0 |
| Stop 100% | 49.99 | 18.36 | 1 | 295 | 296 | 139 | 155 | 294 | 0 |
| Stop 95% | 49.99 | 18.36 | 1 | 308 | 305 | 150 | 154 | 304 | 0 |
| Full 100% | 96.00 | 47.41 | 1 | 255 | 254 | 94 | 159 | 253 | 0 |
| Full 95% | 96.00 | 47.41 | 1 | 308 | 307 | 147 | 159 | 306 | 0 |

The primary comparison is the first row. We required
a gain of five points with a positive lower bound and
no loss of over five points within a condition. Worst is
the smallest change on either bank or jointly in any
condition. The last column gives the lowest of the three
lower confidence bounds. To use one reduction at both
prices we also required preservation at the stopped price.
To credit a saving we compared each stopped plan against
**both** full plans. The same controls apply throughout.

| Game | Wins | Losses | Joint gain [95% interval] | Worst | Lowest bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full 95% vs Full 100% | 53 | 0 | +16.56 [+13.12, +20.31] | 0 | +13.12 |
| Stop 95% vs Stop 100% | 11 | 1 | +3.12 [+1.25, +5.31] | −3.12 | +0.94 |
| Stop 95% vs Full 95% | 8 | 10 | −0.62 [−3.44, +1.88] | −6.25 | −3.44 |
| Stop 95% vs Full 100% | 58 | 7 | +15.94 [+11.88, +20.00] | −6.25 | +11.88 |
| Stop 100% vs Full 95% | 7 | 19 | −3.75 [−6.88, −0.94] | −12.50 | −6.88 |
| Stop 100% vs Full 100% | 50 | 9 | +12.81 [+8.75, +16.88] | −6.25 | +8.44 |

**Full price improved from 253 to 306 of 320.** At 95%
the full plan gained 53 outline fits and lost no successes.
Cyanotype stayed at 159. Asking for slightly less kept
more of the learned changes inside the target range. The
direct full-price estimate had no room to gain. It already
passed all 319 requests that had enough teachers.

At the lower price the improvement was smaller, **294 to
304**, below five points. It cleared the preservation test.
The results support 95% at both prices for this game,
using the raw score. [After display rounding](#what-changes-after-clipping-and-rounding)
much of the advantage disappeared.

**The cheaper plan still missed the savings test.**
With both methods at 95%, it won eight times and lost
ten. The interval allows a 3.44-point loss. When the
prompt ranking was reversed on cyanotype it went from
32 to 30 of 32. Losing two successes in a cell is already
6.25 points. Keep this separate from the effect of changing
strength at the same price.

| Contrast | Direct | Two errors | Length | Game |
| --- | ---: | ---: | ---: | ---: |
| Full 95% vs Full 100% | 0 | +19.06 | +22.03 | +16.56 |
| Stop 95% vs Stop 100% | −0.31 | +2.50 ✓ | +3.91 ✓ | +3.12 |
| Stop 95% vs Full 95% | −1.56 ✓ | −3.12 | −2.34 ✓ | −0.62 |
| Stop 95% vs Full 100% | −1.56 | +15.94 ✓ | +19.69 | +15.94 |
| Stop 100% vs Full 95% | −1.25 | −5.62 ✓ | −6.25 | −3.75 |
| Stop 100% vs Full 100% | −1.25 | +13.44 ✓ | +15.78 | +12.81 |

The quick screen picked the right direction for the
main change. The two-error forecast put the gain 2.50
points too high. Its interval for game minus forecast,
[−5.78, +0.62], just missed the limit. The direct method
predicted no improvement at all. All three forecasts
missed the five-point test for this gain.

## Can four grades replace a check on every eligible pair?

On the two original edits we graded every eligible pair.
For outlines, for instance, we checked for both colors
trailing the subject. A simple color score can also be high
when the edit fills the shadow. A more specific check
should help, but it has a price.

We tried a different order. Pick the 16 pairs first,
using the ordinary scores for intensity, match and quality.
Divide them into [two groups](modes.py) by the directions
of their changes. Grade the two most intense examples in
each group if available. Give the higher mean grade the
decision. Break ties with the higher average subject match,
then group size, then the first group. Use up to six of the
most intense examples in the selected group for direction,
all 16 for strength and apply the 95% multiplier.
This procedure assumes similar changes tend to deserve
similar grades. A weak change in one group doesn't imply
the other group is right.

We [screened 48 rules](results/grade-search.json) on earlier
requests in 23.62 CPU seconds with the two calibration errors
already available. Dropping the agreement bonus when choosing
the 16, then using up to four checks, predicted 308.5 passes
out of 320. The best rule with zero checks made identical
choices except that it always chose the group by match,
then size and group order. It predicted 293.5. The
original coarse rule predicted 264.

For the [960 additional attempts](results/graded-plan.csv)
we used the same 320 requests, training seeds, paid examples
and exact controls as the strength test. Each policy had
**15,997** simulated renders in total. One collection again
fell short. Sixteen pairs do not require 16 targeted grades.
Of the 319 complete requests, 306 needed four and 13 needed
three. This reduced the simulated targeted grades from
5,874 to 1,263 (**78.5%**). It still requires the ordinary
measurements on the images. These figures cannot predict
how long a person will spend making those judgments.

We [replayed all 960 collectors](results/graded-callbacks.json)
from pixel arrays, exposing individual answers only when
asked. The purchases, inspections, decisions and demonstration
fields matched. The maximum coefficient difference was below
2 × 10⁻¹³. In the four-grade versus zero-grade comparison,
only **24 maps changed** on these 320 draws. Fourteen were
outlines and ten were cyanotypes. The study needs at least
16 more joint passes to credit a five-point gain from the
questions themselves.

The [same test](results/graded.json) compares checking every
eligible pair at two strengths with the original coarse rule
and the two winners. The two grouped rows isolate the value of
the answers. Grade counts cover all 320 requests. All successes
are at raw 1× on **both** test banks. Direct applies the
estimated filter before training. Predicted is the average
over the two earlier calibration errors.

| Plan | Grades | Direct | Predicted | Game | Wrong |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact | 0 | 320 | 320 | 320 | 0 |
| All · 100% | 5,874 | 315 | 297 | 294 | 0 |
| All · 95% | 5,874 | 314 | 305 | 304 | 0 |
| Original coarse | 0 | 290 | 270.5 | 270 | 0 |
| Groups · zero | 0 | 295 | 286.5 | 285 | 0 |
| Groups · up to four | 1,263 | 319 | 309 | 308 | 0 |

Four and Zero denote the two grouped rules. All changes are
in percentage points, from the comparator to the grouped
rule. Lowest bound and Worst take the minimum across joint
success, drawings and photographic shapes. Worst also takes
the minimum across all ten conditions. Forecast miss is
measured gain minus the two-error prediction. The comparisons
against full grading are subject to the same
two-point preservation test and five-point condition limit
as the strength comparison. Compare each rule against **both**
fully graded versions before crediting a saving.

| Change | Wins | Losses | Gain | 95% interval | Lowest bound | Worst | Forecast miss, 95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Four vs Original coarse | 41 | 3 | 11.88 | [8.12, 15.62] | 6.56 | 0 | [−2.97, 2.66] |
| Four vs Groups · zero | 23 | 0 | 7.19 | [4.68, 10] | 4.68 | 0 | [−0.62, 0.94] |
| Four vs All · 100% | 18 | 4 | 4.38 | [1.56, 7.19] | 1.25 | 0 | [−2.03, 3.28] |
| Four vs All · 95% | 10 | 6 | 1.25 | [−1.25, 3.75] | −2.19 | −6.25 | [−2.5, 2.34] |
| Zero vs Original coarse | 38 | 23 | 4.69 | [0, 9.38] | −1.56 | −18.75 | [−2.97, 2.34] |
| Zero vs All · 100% | 17 | 26 | −2.81 | [−6.57, 1.25] | −7.19 | −18.75 | [−2.19, 2.97] |
| Zero vs All · 95% | 8 | 27 | −5.94 | [−9.38, −2.5] | −10.62 | −18.75 | [−2.5, 2.03] |

**The answers themselves helped.** Adding up to four
questions to the same grouping policy took joint success
from **285 to 308 of 320**. Of the 24 requests on which
the estimated map changed, 23 gained and one still failed.
The 23 gains include 13 outlines and ten cyanotypes.
The full comparison added 7.19 points [4.68, 10.00].
Against the original coarse policy the gain was 11.88
points, which includes the change to grouping.

**We could not establish that the cheaper review preserves
the trained result.** It passed against full grading at
100%. At 95%, the grouped rule won ten and lost six
jointly. But on drawings alone the lower bound was
−2.19 points. With the availability mask removed the
outline count fell from 31 to 29 of 32, and with the
prompt ranking reversed it fell from 30 to 28. Both
are losses of 6.25 points. The zero-grade policy missed
both the preservation test and the required gain over
the original coarse policy.

For a filter used **directly**, four questions passed
the full-grading comparison against both strengths.
It succeeded every time enough pairs were available.
This result shows why testing the taught filter separately
matters.

The two-error forecast met the five-point requirement for
all seven joint differences. In particular it predicted
**+7.03 points** for adding the questions. The game minus
forecast interval was [−0.63, +0.94]. It measured the
size of this change well even though it had missed
the much larger effect of changing teaching images.

### Which questions can we skip for free?

**Ask first about the group that wins a tie.** Suppose both
groups have two examples. If both answers on the first group
are clear, even two clear answers on the other group could
only tie. Stop. The same argument works after a single grade,
with smaller groups and for other orders. Compare the worst
remaining scores for one side with the best for the other.
Stop only when no possible answer can change the decision.

This [extra check](PROTOCOL.md#can-we-stop-asking-for-grades-earlier)
came after seeing that questions changed just 24 target maps.
We compared [all 24 orders](results/grade-order.json) on the
old development set. The first tied winner asked about both
members of the preferred group first. On the 320 strength
requests, keeping the original order and stopping as soon as
possible used 774 grades. Starting with the preferred group
used **765**, or **2.39 per request**.

| Grades actually asked | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Requests | 1 | 0 | 201 | 109 | 9 |

The one zero was the short collection. Stopping saved 498
of 1,263 grades with the same chosen examples, direction,
estimated map and demonstrations. Over 98% of those 498
savings came from the stopping criterion alone. Against
grading all 5,874 eligible pairs the saving is **87.0%**.
Preservation against that policy is a separate test above.
A different order for each request, chosen with hindsight
after seeing every answer, could have reached 672 grades.

The [replay](results/grade-stopping.json) hid every skipped
answer from the live collector. We [checked each order](test_graded.py)
with every possible assignment of scores, including ties
and singletons. This guarantee is conditional on fixed
answers. Changing the order or showing fewer pairs might
also change a reviewer's judgment.

## Can we stop when 16 examples qualify?

The original price comparison started at least 24
subjects. Here we pay for **one new subject at a time**
until 16 pass the ordinary checks. Both schedules can
start 32 subjects, buy retries and spend up to 96 renders.
Both use the same grading policy at either price. For
ordinary edits it is the winning four-grade method with
early stopping. For placement it is the five-question
method that protects a small group.

We [froze the requests and forecasts](results/minimum-plan.csv)
before training on these new draws. Every one of the 480
requests filled all 16 slots. We [replayed both purchases](results/minimum-callbacks.json)
from whole RGB images. The largest difference in an estimated
coefficient was below 3.1 × 10⁻¹². All choices and questions
matched.

| Task | Requests | 24 starts | 16 starts | Saved | Grades at 24 | Grades at 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two edits | 320 | 50.01 | 44.68 | 10.7% | 770 | 776 |
| Placement | 160 | 48.14 | 40.75 | 15.3% | 536 | 540 |

Renders are averages. Grades are totals. We bought slightly
more grades at the lower price. [The price test](PROTOCOL.md#can-we-stop-as-soon-as-16-examples-qualify)
requires at least 10% fewer renders. It keeps the lower bound
above −2 points and the worst cell at or above −5 for each
bank and jointly. The wrong-effect count cannot increase and
must stay at zero on the two original edits and at most 1%
on placement. Both prices have the same control using exact
targets and the new training examples.

In the [next comparison](results/minimum.json) **16 fixed**
uses the estimate at the lower price with the old teaching
examples. The other game columns use adaptive teaching.
The direct columns apply the corresponding filter without
training. Each entry counts requests passing on **both** banks.

| Panel | Requests | Exact | 16 fixed | 16 | 24 | Direct 16 | Direct 24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two edits | 320 | 320 | 157 | 305 | 309 | 315 | 315 |
| Placement | 160 | 160 | 7 | 146 | 147 | 153 | 155 |

Teach compares 16 with 16 fixed. Price compares 16 with 24.
Wins and losses are paired on the joint outcome. The last
two measures give the lowest 95% lower bound and worst cell
over all three outcomes, in points.

| Panel | Change | Won | Lost | Joint gain [95% interval] | Lowest bound | Worst cell | Passed? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two edits | Teach | 148 | 0 | +46.25 [+43.75, +48.44] | +43.75 | 0 | Yes |
| Two edits | Price | 1 | 5 | −1.25 [−2.81, 0] | −2.81 | −12.50 | No |
| Two edits | Price direct | 1 | 1 | 0 [−0.94, +0.94] | −1.56 | −3.12 | Yes |
| Placement | Teach | 139 | 0 | +86.88 [+81.88, +91.25] | +76.25 | +45.00 | No |
| Placement | Price | 3 | 4 | −0.62 [−3.75, +2.50] | −4.38 | −20.00 | No |
| Placement | Price direct | 3 | 5 | −1.25 [−4.38, +1.88] | −4.38 | −20.00 | No |

The cheaper collection gave the same clear teaching result
on the two original edits. Of the **148 extra successes**, 146
were outlines. Both versions started with a good print filter.
Of 160 prints, changing the teaching added only two.

Placement gained 139 successes and lost none. It failed the
rule against new wrong answers. On [one interior
request](results/minimum.csv) with seed 1730010, the paid
estimate already put the effect in the wrong place. Fixed
teaching failed to reproduce it. Adaptive teaching did.
The 24-start version also had three wrong answers on other
requests. The exact control passed all 480.

**Keep the longer start for now.** The smaller price
lost four of 32 joint passes for outlines without the extra
simulated render failures. For rare displaced effects, the photo
count fell from 19 to 15 of 20. These drops exceed the
five-point limit. Applying the filter directly passed
the price test on the two edits alone.

### How much can we predict from 72 old requests?

Keep the first four requests per condition and edit from
the original 24-start comparison. For each take the paid
map's game fit on both the fixed and the adaptive examples.
This costs **144 earlier fits**, 15% of the 960 attempts in
a full two-arm test. We know the earlier results. We chose
the forecast before training on the new requests.

[Transfer](minimum_game.py) records how much the game
missed the supplied filter in the coordinates used during
training. For each new estimate it adds back every error
for the same edit and demonstration method, undoing the
change of coordinates with the new inputs. The prediction
is the fraction working on both the drawings and the first
photo bank. History uses the old success rate alone.
Direct ignores training error. Two uses the older two
calibration errors from exact maps.

The [scoring](minimum_readout.py) uses the third photo
bank. Teach compares adaptive with fixed examples on
the cheaper estimate. Price compares the cheaper with
the longer schedule, teaching both adaptively. Miss gives
the paired 95% interval for game minus forecast in points.
The extra column resamples the four old requests per cell,
keeping both sides paired and sharing each draw across all
new requests for that edit. To pass, **each available
interval** must lie strictly within ±5 points. The
resampling check for Transfer and History rests on just
four old requests per cell.

| Panel | Change | Model | Forecast | Game | Miss | With old sample | Passed? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two edits | Teach | Direct | 0 | +46.25 | [+43.75, +48.44] | – | No |
| Two edits | Teach | Two | +67.81 | +46.25 | [−25.62, −17.50] | – | No |
| Two edits | Teach | History | +52.50 | +46.25 | [−8.75, −4.06] | [−15.00, +1.88] | No |
| Two edits | Teach | Transfer | +68.44 | +46.25 | [−24.84, −19.73] | [−30.05, −14.34] | No |
| Two edits | Price | Direct | 0 | −1.25 | [−2.50, −0.31] | – | Yes |
| Two edits | Price | Two | −0.78 | −1.25 | [−2.03, +0.94] | – | Yes |
| Two edits | Price | History | 0 | −1.25 | [−2.81, 0] | [−2.81, 0] | Yes |
| Two edits | Price | Transfer | −0.19 | −1.25 | [−2.08, −0.25] | [−2.12, −0.25] | Yes |
| Placement | Teach | Direct | 0 | +86.88 | [+81.88, +91.25] | – | No |
| Placement | Teach | Two | +92.81 | +86.88 | [−9.38, −2.81] | – | No |
| Placement | Teach | History | +93.75 | +86.88 | [−11.88, −2.50] | [−15.00, +0.62] | No |
| Placement | Teach | Transfer | +89.30 | +86.88 | [−6.02, +0.86] | [−7.58, +3.05] | No |
| Placement | Price | Direct | −1.25 | −0.62 | [−1.25, +2.50] | – | Yes |
| Placement | Price | Two | −1.56 | −0.62 | [−0.62, +2.81] | – | Yes |
| Placement | Price | History | 0 | −0.62 | [−3.75, +2.50] | [−3.75, +2.50] | Yes |
| Placement | Price | Transfer | −0.47 | −0.62 | [−1.33, +1.09] | [−2.03, +1.56] | Yes |

All four forecasts failed on the teaching gain. History
came closest on the two original edits, missing by 6.25
points. On placement the transfer missed by only 2.42
points, but the interval exceeded five. All four forecasts
passed both **price** comparisons. Even predicting no
change would pass those tests. Those predictions do not
justify the price cut in individual conditions.

## Can we stop the game early to predict a gain?

The fast filter tests skip the competition between the
generator and discriminator. Here we keep the original
images, seed, noise and 128-step schedule. We take a
snapshot after a few updates. That gives us a cheaper
game to predict the benefit of adaptive teaching on the
two minimum-start panels. We also test what it says about
reducing the minimum from 24 starts to 16.

We [retrained 144 old cases](results/prefix-dev-weights.csv)
and required all final filters to match exactly. For each
snapshot, we considered 121 simple corrections. One number
multiplies the error in strength along the requested
direction. Another multiplies the part of the filter
pointing elsewhere. Both are measured relative to the
supplied estimate in the training coordinates. Setting
both to one keeps the snapshot unchanged.

We [chose the corrections](results/prefix-choice.json)
on 72 fixed and 72 adaptive runs, giving the two panels
equal weight. We used the earliest step within one
percentage point of the best mean error. Each miss is
a wrong prediction of joint success. The repeats measure
the cost of calibration. All 144 had been seen before.

| Step | Fixed a / b | Misses | Adaptive a / b | Misses | Balanced error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 1 / 1 | 16 | 0 / 1.25 | 3 | 12.03% |
| 16 | 1 / 1 | 16 | 0 / 1 | 2 | 11.41% |
| 32 | 1 / 1 | 16 | 0 / 0.5 | 3 | 12.19% |

We locked **step 8** and the two corrections
on that row. The [1,440 predictions](results/prefix-forecast.csv)
use the first bank. The [full test](results/prefix.json) uses
the third bank. All differences are in percentage points.
The interval covers the full game minus each forecast.

| Panel | Change | Snapshot | Forecast | Full | Miss [95% interval] | Inside ±5? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two edits | Teach | Raw | 0 | +46.25 | +46.25 [+43.75, +48.44] | No |
| Two edits | Price | Raw | 0 | −1.25 | −1.25 [−2.81, 0] | Yes |
| Two edits | Teach | Corrected | +96.25 | +46.25 | −50.00 [−52.50, −47.50] | No |
| Two edits | Price | Corrected | −0.31 | −1.25 | −0.94 [−2.19, 0] | Yes |
| Placement | Teach | Raw | 0 | +86.88 | +86.88 [+81.88, +91.25] | No |
| Placement | Price | Raw | 0 | −0.62 | −0.62 [−3.75, +2.50] | Yes |
| Placement | Teach | Corrected | +95.00 | +86.88 | −8.12 [−12.50, −4.38] | No |
| Placement | Price | Corrected | −0.62 | −0.62 | 0 [−2.50, +2.50] | Yes |

Individual errors are disagreements with the full game,
counted separately for each fit. The last column rescored
the early outputs on the third photo bank to remove the
difference in pictures. This check came after the forecast.

| Panel | Snapshot | Fits | Fixed 16 | Adaptive 16 | Adaptive 24 | Total | Same photos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two edits | Raw | 960 | 157 | 305 | 309 | 771 | 771 |
| Two edits | Corrected | 960 | 157 | 15 | 14 | 186 | 186 |
| Placement | Raw | 480 | 7 | 146 | 147 | 300 | 300 |
| Placement | Corrected | 480 | 7 | 6 | 6 | 19 | 19 |

**Eight steps were too early.** Every raw forecast was
a failure. The correction rescued most adaptive predictions
but left the fixed inputs unchanged. On the two edits it
predicted no passes for the fixed inputs where the full
game got 157. The resulting teaching gain was **50 points
too high**. It also missed the placement gain. Predicting
nearly equal results at the two prices worked, just as
with direct application.

Changing the scoring images had little impact. The table
below repeats the comparison using the same photos for
both the short and the full game.

| Panel | Change | Snapshot on third bank | Forecast | Miss [95% interval] | Inside ±5? |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two edits | Teach | Raw | 0 | +46.25 [+43.75, +48.44] | No |
| Two edits | Price | Raw | 0 | −1.25 [−2.81, 0] | Yes |
| Two edits | Teach | Corrected | +96.25 | −50.00 [−52.50, −47.50] | No |
| Two edits | Price | Corrected | −0.31 | −0.94 [−2.19, 0] | Yes |
| Placement | Teach | Raw | 0 | +86.88 [+81.88, +91.25] | No |
| Placement | Price | Raw | 0 | −0.62 [−3.75, +2.50] | Yes |
| Placement | Teach | Corrected | +95.00 | −8.12 [−12.50, −4.38] | No |
| Placement | Price | Corrected | −0.62 | 0 [−2.50, +2.50] | Yes |

### Did eight steps save CPU time?

We measured [user and system CPU seconds](results/strength-time.json)
including process startup. The 144 full historical fits and
1,440 new short runs ran on the second CPU host. We selected
the corrections and made the final forecasts on the first.
This measures total work on those machines, conditional on
already having the purchases and plans.

| Work | Updates | CPU seconds |
| --- | ---: | ---: |
| Fit historical trajectories | 18,432 | 706.34 |
| Choose step and correction | — | 13.51 |
| Start each new game | 11,520 | 606.92 |
| Compute forecasts | — | 76.84 |
| Entire short test | 29,952 | **1,403.61** |
| Full run including 480 controls | 245,760 | 9,181.96 |
| Estimate for just the 1,440 full games | 184,320 | 6,886.47 |

The estimate takes three quarters of the recorded total.
The controls ran in the same processes, so we lack a
separate time for them. Including calibration, the short
test used about **20.4%** of that estimated budget.
It clears our twofold speed threshold under that assumption.
Timing alone cannot validate the predicted effect.

### Which runs could we skip with no prediction?

Two prices can produce exactly the same lesson. With
identical inputs, initialization and trainer, we can
already record a tie. Compare the parameters of each lesson
and ask for both full fits only when they differ. We used
this argument in the four-grade test. Here we checked it
again against **every** saved fit at the two prices.

| Panel | Requests | Identical lessons | Fits available | Fits needed | Avoidable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two edits | 320 | 148 | 640 | 344 | 46.2% |
| Placement | 160 | 21 | 320 | 278 | 13.1% |

The [replay](results/minimum-changed.json) reproduced the
paired gains, wins, losses and intervals exactly. It
reads the changed fits from the full experiment. Savings
here are possible fit counts. We did run all the fits.
This shortcut does not give the absolute number of working
sliders, since two equal fits can both succeed or both fail.
Use it when only the difference matters.

## Can one fit tell us what a second strength would do?

A reviewer noticed that the change in training strength
almost canceled out inside the game. For all 638 complete
pairs of fits we chose **the same 16 textures in the same
order** at 100% and 95%. Let `X` be the training inputs
after the common scaling and `W` the estimated change.

* At 95%, `W` becomes `0.95 W`. To keep the training
  length at 13, the rule makes `X` larger by a factor
  of `1 / 0.95`. The product that specifies the RGB target
  stays the same.
* Whitening the inputs should mostly cancel that increase
  in `X`. If the two games learn the same coefficients in
  those coordinates, transforming them back to ordinary
  features multiplies the final filter by **0.95**.

This is approximate. Whitening adds a small diagonal term
and training uses 32-bit floats. We [checked the training
arrays](results/scaling-inputs.csv) before running either
strength. The RGB targets matched byte for byte in 633
of 638 pairs. None of the whitened inputs matched exactly.
The largest discrepancy in either array was below 8 × 10⁻⁹.

We [compared the shortcut with real retraining](PROTOCOL.md#is-a-second-training-run-necessary-to-try-a-nearby-strength).
Multiply the 100% fit by 0.95, then measure both paths on
the same test banks. This shortcut **needs the original
game fit**. Unlike the earlier predictions, it sees the
third bank when scoring both results. The first three
counts are joint successes. All four means the two bank
decisions, joint success and wrong effect all agree.
We required at least 99% agreement on all four and a paired
95% interval strictly inside ±2 points for the difference
between the scaled fit and retraining.

| Plan / 320 | 100% | Retrain at 95% | Multiply by 0.95 | All four agree | Difference [95% interval] | Usable? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 253 | 306 | 306 | 320 | 0 [0, 0] | Yes |
| Stop | 294 | 304 | 304 | 320 | 0 [0, 0] | Yes |

We compared [the coefficients](results/scaling.json)
on each plan’s 319 complete collections. Exact counts
byte-identical exports after multiplying by 0.95. The last
three columns give the size of the coefficient error divided
by the size of the retrained matrix using Frobenius norms.
The median is over requests.

| Plan | Exact | Largest absolute error | Median | 95th percentile | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 0 | 2.01e-05 | 1.21e-06 | 3.54e-06 | 5.67e-05 |
| Stop | 0 | 4.37e-05 | 1.13e-06 | 4.48e-06 | 0.00013 |

**We could have skipped the extra 638 fits** for these
two comparisons. All bank and wrong-effect decisions
agreed. The two shortages also agreed without fitting.
There was a small difference in every learned matrix.
The result is evidence for a shortcut when changing
the strength of the **same estimate**, with the same
seed, textures and normalization. A change in the
selected examples needs its own test.

## Would I train a game if I could use the map itself?

On these tasks the filter that specifies the demonstration
can also run directly on a new image. We [scored that filter](results/recovery-estimates.csv)
on the **same** two test banks as the game. These are
measured outcomes on the third photographic bank, distinct
from the earlier forecasts on the first. In the [strength test](results/strength-trial-estimates.csv)
a 95% game is compared with its own 95% target.

Wins and losses describe the game compared with applying
the estimate. To credit skipping training, look in the
opposite direction. The estimate must preserve the game's
quality within the same limits overall and in every condition,
with no increase in wrong answers. Each row has 320 requests
except placement with 160. Exact controls and estimates for
all the other arms are in the [six-edit results](results/recovery.json)
and [strength results](results/strength-trial.json).

| Panel and choice | Use map | Train | Wins | Losses | Game minus map [95% interval] | Can skip? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two edits · stop | 309 | 295 | 0 | 14 | −4.38 [−6.56, −2.50] | Yes |
| Two edits · full six | 320 | 254 | 0 | 66 | −20.62 [−24.38, −16.88] | Yes |
| Two edits · full 16 | 318 | 241 | 0 | 77 | −24.06 [−28.12, −20.00] | Yes |
| Placement · stop | 158 | 155 | 0 | 3 | −1.88 [−3.75, 0] | Yes |
| Placement · review all | 130 | 123 | 0 | 7 | −4.38 [−7.50, −1.88] | No |
| Strength · Stop 100% | 315 | 294 | 0 | 21 | −6.56 [−9.06, −4.06] | Yes |
| Strength · Stop 95% | 314 | 304 | 0 | 10 | −3.12 [−5.00, −1.56] | Yes |
| Strength · Full 100% | 319 | 253 | 0 | 66 | −20.62 [−24.38, −16.88] | Yes |
| Strength · Full 95% | 319 | 306 | 0 | 13 | −4.06 [−6.25, −2.19] | Yes |

The direct estimate is a strong option when the deployed
slider can just apply this kind of linear filter. Across
the nine rows above, training never rescued a failed
joint result. But higher success on the desired effect
does not exclude a failure on the competing effect. The
fully reviewed placement map gave **ten** wrong effects
when applied directly and eight after training. Both
exceeded the one-percent limit. The five-question
placement method had none.

## What changes after clipping and rounding?

For each test scene, show the requested result, competing
effect, actual result and the neutral as 8-bit RGB images.
Compute each change by subtracting the displayed neutral.
We repeated both bank tests, including the groups and
wrong-effect controls. The first set of columns counts
game fits with joint success before and after rounding,
including gains and losses. The last two show the same
check on the supplied map.

The [six-edit](results/recovery-display.json) and
[strength](results/strength-trial-display.json) checks
use the same 480 and 320 requests respectively. This asks
whether numerical fidelity survives the display. For the
separate blind review see the [print study](PRINTS.md).

| Choice | Raw game | Display | Gained | Lost | Raw map | Displayed map |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two edits · Fixed | 142 | 142 | 0 | 0 | 309 | 309 |
| Two edits · Adaptive | 295 | 304 | 9 | 0 | 309 | 309 |
| Two edits · Full six | 254 | 303 | 50 | 1 | 320 | 320 |
| Two edits · Full 16 | 241 | 292 | 52 | 1 | 318 | 318 |
| Placement · Fixed | 5 | 7 | 3 | 1 | 158 | 158 |
| Placement · Adaptive | 155 | 155 | 0 | 0 | 158 | 158 |
| Placement · Review all | 123 | 122 | 0 | 1 | 130 | 130 |
| Strength · Stop 100% | 294 | 299 | 5 | 0 | 315 | 315 |
| Strength · Stop 95% | 304 | 305 | 1 | 0 | 314 | 314 |
| Strength · Full 100% | 253 | 296 | 43 | 0 | 319 | 319 |
| Strength · Full 95% | 306 | 306 | 0 | 0 | 319 | 319 |

**The two main teaching gains survived.** With rounding,
the switch to adaptive examples took the original edits
from 142 to 304 passes, placement from 7 to 155. The
savings conclusions also stayed the same. The stronger
result of the adaptive filter says little about whether
the collector supplied a better estimate. The fixed and
adaptive rows use identical maps.

**The large strength gain depended on the score.** At
full price, clipping and rounding raised the 100% game
count from 253 to 296, leaving the 95% count at 306.
That shrank the gap from 53 to ten successes. Ten out
of 320 is 3.12 points, below our five-point improvement
threshold. Every direct estimate in the table kept its
joint verdict. Display fidelity and raw accuracy both
matter if a filter will be used at several settings.

## Which result should I use?

If a common linear filter can express the change, try
[applying it directly](README.md#teach-a-filter-on-adaptive-textures)
first. Where training is required, check an exact target and
the paid estimate separately. A poor exact control points
to the teaching problem. A wrong estimate needs attention
before training can help.

The [next experiment](FEWER.md) keeps these 16 training
examples and cuts the number of eligible pairs needed to
estimate the filter. It also compares all the best methods
on the same 1,000 requests, including the original ranking
after giving it the same improved teaching method.
