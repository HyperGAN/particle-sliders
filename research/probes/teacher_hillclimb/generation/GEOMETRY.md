# Can a filter learned on drawings handle new shapes?

[Main results](../../../../docs/research/teacher-generation.md) · [Protocol](PROTOCOL.md#do-the-same-edits-work-on-unfamiliar-shapes) · [Repeat the comparison](README.md#change-only-the-neutral-fields-used-for-teaching)

**Hold the requested edit fixed and change the input.** An outline
that follows one simple shape has to follow hundreds of different
edges in a photograph. A print that works on black and white may
look wrong on a range of intermediate grays. Both effects are
known mathematical rules here. They use 13 measurements of each
gray pixel and its neighborhood.

This is a test of how faithfully the filters reproduce those rules.
The [photographic print study](PRINTS.md) asks a different question.
It uses prompt-generated positives to learn a transformation that
can run on a frozen image generator.

## A failure on perfect examples

All **160** clean fits from the intermediate-price study worked on
the held-out drawings. We took those exact filters without any change
to strength and scored them on the first set of 64 SD-Turbo test
photographs. The number passing fell to **90**. For the outlines
it fell from 80 to 61, for the cyanotype from 80 to 29. The cheap
fit passed all 160 on both. Even with the right teaching targets,
the training inputs left room for large errors on new shapes.

We used this [0.20.0 result](results/geometry.json) to design the next
experiment. The **second** set of 64 photographs was the test for
transfer. The choice of textures, the review thresholds and the
cheap forecasts were fixed before generating those photographs.

## How we scored the same change on three sets of images

- For each fit keep its original 64 test drawings. Also score
  it on all 64 neutral photographs in each of the two test sets.
  Every fit in a comparison sees the same photographs.
- Clip and round the 512 × 512 neutrals for display. Average each
  8 × 8 block, take luma and compute the original features. These
  include the same edge wrapping as in the drawing study. Treat a
  negligible goal as a miss. Compare predicted and desired RGB
  changes before rounding. Keep four groups of 16, using the
  original interleaved order on the photographic sets.
- At raw 1× require 52 of 64 passes, including eight per group.
  Dose must be within 25% of the target and unwanted change at most
  15% of its length. Repeat with limits of 10% and 20% as checks.
  Hold the training parameters fixed. Short collections count
  as failures under every limit.

The [per-image feature products](results/geometry-banks.json)
suffice for a public replay. Confidence intervals use paired draws
of requests within the original ten groups. They are conditional
on these sets of images. Repeating a fit on three banks gives
three readings of the same request.

### Does the chosen limit decide the winner?

The first two rows compare agreement on 32 starts with the original
rank on 24. The third compares stronger targets at ten retries with
the median at the same price. Each row shows the **change** in the
percentage of game fits that worked on the original drawings.
The brackets give 95% intervals. Only the middle column with the
15% limit enters the decision.

| Comparison, requests | 10% | 15% | 20% |
| --- | ---: | ---: | ---: |
| Collection, 240 | +24.58 [+18.33, +31.25] | +22.92 [+17.92, +27.92] | +18.33 [+13.75, +22.92] |
| Repeat, 160 | +30.00 [+22.50, +37.50] | +27.50 [+21.25, +33.75] | +18.75 [+12.50, +25.00] |
| Strength, 320 | −12.19 [−18.75, −5.62] | +8.44 [+3.75, +13.12] | +5.00 [+2.81, +7.50] |

### Do the same fits work on the photographs?

The rows below repeat those comparisons on photographic inputs
at the 15% limit. Clean counts use the game trained on exact
targets. The fast and game columns count passes before and
after the change. The last two columns are differences in points
for the game. The worst group is the smallest net change within
a single combination of task and proposal condition.

| Comparison and bank | Clean | Fast | Game | Gain [95% interval] | Worst group |
| --- | ---: | ---: | ---: | ---: | ---: |
| Collection, 240 · First | 136 | 168 → 229 | 36 → 96 | +25.00 [+17.92, +32.08] | 0 |
| Collection, 240 · Second | 100 | 164 → 229 | 27 → 72 | +18.75 [+12.49, +25.00] | −8.33 |
| Repeat, 160 · First | 90 | 110 → 155 | 31 → 66 | +21.88 [+13.12, +30.62] | +6.25 |
| Repeat, 160 · Second | 67 | 104 → 154 | 19 → 50 | +19.38 [+11.88, +26.88] | +6.25 |
| Strength, 320 · First | 199 | 312 → 317 | 107 → 68 | −12.19 [−18.12, −6.25] | −31.25 |
| Strength, 320 · Second | 148 | 310 → 316 | 83 → 48 | −10.94 [−16.25, −5.62] | −34.38 |

**Selection helped at every drawing tolerance.** The stronger
target was sensitive to the limit. Its gain of 8.44 points became
a loss of 12.19 points when we asked for no more than 10% spill.
On the second set of photographic shapes it lost **35** working
fits at the original limit. The cheap method predicted six more.

The improved collection beat the old one on both sets of
photographic shapes. Even so, **none of the three comparisons
qualified for transfer**. On the second set only 100 of the first
240 clean attempts succeeded. In the 160-request repeat it was
67 and in the strength panel 148 of 320. At least 95% in every
group had to work even with perfect teaching pairs.

We [checked](geometry.py) how many new inputs each saved filter
could handle using the products of its 13 features. We also recomputed the decisions from all
4,096 individual pixels. The two methods agreed for all 9,224
completed fast and game fits from the 0.20.1 comparisons on
each bank. The 2,376 completed fits in the 0.20.0 price study also agreed
on the first bank. The next experiment changes what the game
sees during training.

## What if we vary the neutrals used in training?

Once the 16 purchased pairs give us a shared filter, we can
demonstrate that filter on inputs of our choice. The input and
target change together. No additional prompt or image-model call
is needed. This is possible because the edit is a function of
known pixel features. Direct supervision on a unique change in
each scene does not provide that function.

![The same estimated transformations applied to an original drawing and to two gray textures.](results/texture-pairs.png)

The left pairs are the first chosen examples for requests 860000
and 861000. The two on the right show the same filter applied to
two of the 16 new neutrals. Both rows use the stronger ten-retry
targets. The examples show training targets before a game fit.
Each panel is a 64 × 64 field enlarged threefold for display.

### A cheap way to choose 16 textures

Aim to expose the learner to features it would otherwise rarely
see. We used 384 training drawings and 16 existing neutral
development photographs as a guide. No positive image, desired
edit, new test input or game outcome entered the texture search.

For a matrix X with one row per pixel and 13 columns, XᵀX
describes feature sizes and correlations. Call its average on
the proposed textures H and its average on a development bank G.
The trainer decorrelates the inputs using H. If training errors
had the same variance in every resulting coordinate, the average
error energy on the development bank would be proportional to

$$
\frac{1}{13}\,\mathrm{tr}\left((H+10^{-8}I)^{-1}G\right).
$$

Compute this score separately on the drawings and photographs and
minimize the worse value. This models where errors might spread.
It does not measure whether the trained slider works.

We made 375 gray fields with different tile sizes, proportions of
bright pixels and contrast. Start with 16, visit each position in
order and keep the single replacement that most improves the score.
Stop after a pass with no changes. [All 23 replacements](results/texture-design.json)
took about two CPU seconds including startup.

| Proposed inputs | Drawing score | Photographic score |
| --- | ---: | ---: |
| All training drawings | 1.00 | 5.01 |
| Development photographs | 1.02 | 1.00 |
| Initial 16 textures | 0.76 | 0.88 |
| Final 16 textures | 0.60 | 0.68 |

The first two rows describe the feature distributions alone. The same set of 16 textures served every
request, at both strengths and for both effects.

### Comparing training inputs

On each of the 320 requests take the exact, median and upper
quartile filters from the strength study. In the original runs,
each filter supplied the RGB changes on 16 drawings. Here apply
it to the textures and train one new slider on those 16 examples.
Keep the paid selection, coefficients, training seed, 0.20.1
game and 128 updates fixed. This adds **960 paired attempts**.

For the primary upper-quartile comparison we required a gain
of five points or more on the second photographic set, a positive
lower bound there and a lower bound above −2 points on drawings.
No group could lose over five points. Require at least 31 clean
successes in each group of 32 on each test and no wrong-effect
passes. Also check the stricter joint result. The **same fit**
has to succeed on both the drawings and the second set of
photographs. The median comparison is descriptive.

The [results](results/texture.json) give counts out of 320 for
each fit method. Each arrow goes from teaching on the original
drawings to teaching on the 16 textures. The last two columns
compare the paired game outcomes.

| Test set and target | Fast | Game | Wins / losses | Gain in points [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Drawings · Exact | 320 → 320 | 320 → 157 | 0 / 163 | −50.94 [−52.19, −50.00] |
| Drawings · Median | 316 → 316 | 261 → 154 | 2 / 109 | −33.44 [−37.19, −29.69] |
| Drawings · Upper quartile | 317 → 317 | 288 → 139 | 6 / 155 | −46.56 [−50.31, −42.81] |
| First photographs · Exact | 320 → 320 | 199 → 160 | 93 / 132 | −12.19 [−16.88, −7.50] |
| First photographs · Median | 312 → 312 | 107 → 158 | 95 / 44 | +15.94 [+10.94, +20.94] |
| First photographs · Upper quartile | 317 → 317 | 68 → 157 | 132 / 43 | +27.81 [+23.44, +32.19] |
| Second photographs · Exact | 320 → 320 | 148 → 160 | 104 / 92 | +3.75 [−1.56, +8.75] |
| Second photographs · Median | 310 → 310 | 83 → 158 | 102 / 27 | +23.44 [+18.75, +28.12] |
| Second photographs · Upper quartile | 316 → 316 | 48 → 156 | 133 / 25 | +33.75 [+29.69, +37.81] |
| Drawings and second set · Exact | 320 → 320 | 148 → 157 | 102 / 93 | +2.81 [−2.50, +8.12] |
| Drawings and second set · Median | 310 → 310 | 83 → 154 | 98 / 27 | +22.19 [+17.50, +26.88] |
| Drawings and second set · Upper quartile | 316 → 316 | 48 → 138 | 117 / 27 | +28.12 [+23.44, +32.50] |

**The textures lost every outline fit.** On the second
photographic bank the upper-quartile game improved from 48 to
156. The total hides a collapse from 25 to **zero** outlines
and a jump from 23 to **156** cyanotypes. On drawings the same
game fell from 139 to zero outlines and from 149 to 139
cyanotypes. No fit produced a pass for the opposite effect.

Even teaching the exact outline resulted in **zero of 160**
on drawings and either set of photographs. The exact cyanotype
worked in 157, 160 and 160 fits. The improved total on the
second set misses the [requirements](PROTOCOL.md#can-more-varied-neutrals-teach-the-same-filter-better)
for an improvement. These include working clean controls, no
large loss within any condition and keeping the drawing
result. The [first 3,200 attempts on new collections](STREAM.md)
were already committed to this same teaching bank.

### Did searching for better textures help?

An improvement over drawings can come just from showing the
game many kinds of edges. We repeated the exact and upper-quartile
game fits on the [starting set](results/unoptimized.json)
of textures. This adds 640 attempts. All counts below use the
same 320 requests with the stronger ten-retry targets. The final
two columns compare the search result against the starting
textures. The last row tightens the tolerance on unwanted change.

| Test | Drawings as teachers | Initial textures | Final textures | Wins / losses | Gain in points [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Drawings | 288 | 133 | 139 | 22 / 16 | +1.88 [−1.88, +5.62] |
| Second photographs | 48 | 156 | 156 | 2 / 2 | 0 [−1.25, +1.25] |
| Both | 48 | 131 | 138 | 21 / 14 | +2.19 [−1.25, +5.94] |
| Both at 10% | 0 | 28 | 31 | 23 / 20 | +0.94 [−3.12, +5.00] |

**Changing the fixed set did little.** The starting textures
already produced the jump on photographic shapes. Searching
for a better set added seven joint successes after losses,
and the interval includes zero. Even the exact controls went
from 156 to just 157 joint successes. Neither set taught a
single outline that passed both banks. This rules out the
choice of one unfortunate starting set as the whole explanation.
The later [adaptive test](RECOVERY.md) changes the images and
their scale for each individual edit.

## Could we predict the gain cheaply?

The least-squares fit expected **317 of 320** successes on both
sets of training inputs. Training on textures made essentially
no difference to its estimates of the common filter. This model
has little opportunity to explain a gain from exposing the game
to a wider range of neutral features.

We repeated the [training error forecast](strength_forecast.py)
on the first photographic bank. Take errors from fitting earlier
filters on the 160 price requests. Carry them over in the
coordinates the game used for training. Converting the same
error to RGB can have very different consequences on the two
sets of inputs. Match 24 earlier requests of the same effect by
the length of the response on the training neutrals. Compare
that with all 80 earlier ten-retry errors for the same effect.

The [frozen predictions](results/texture-predictions.json) took
16.5 CPU seconds, including feature extraction from the first
photographs and excluding historical fits. No new game results
were available to this predictor. Each fractional count sums
estimated probabilities across the 320 requests. The two rows
for the historical errors make different assumptions about
how much estimating the strength matters.

| Reading | Drawings as inputs | Textures as inputs | Gain in points |
| --- | ---: | ---: | ---: |
| Least squares | 317 | 317 | 0.00 |
| All 80 earlier errors | 98.68 | 291.46 | +60.25 |
| Matched errors | 97.63 | 315.58 | +68.11 |
| Game on the new set | 48 | 156 | +33.75 |

**The [matched forecast](results/texture-forecast.json) overshot
the gain by 34.36 points** [30.70, 38.20]. It understated the
change for cyanotypes by 15 points and overstated the outline
change by 83.72. The mean squared probability error was 0.319,
better than 0.675 for least squares, worse than 0.265 for the
full set of earlier errors. No forecast qualified. A prior
training error on one set of neutral fields can be a poor guide
to the error on different fields.

### Could we just turn the slider up?

For exact outlines the typical trained filter produced only
**68%** of the desired change on its own texture distribution.
The median unwanted change was 21% of the desired length. Even
if we set a separate dial for each fit, increasing the dose
also increases unwanted change. To reach at least 75% dose
while staying under 15% spill requires a spill-to-dose ratio
of at most 0.20.

On the development photographs, aggregating all pixels before
taking that ratio, the **smallest** value over all 160 clean
outline fits was 0.296. On the original training drawings it
was 0.290. This rules out simply multiplying each fit by a number
to meet both limits on those aggregates. Our main score still
counts scenes individually. Rendering the drawings at eight bits
changed [one pass of 960](results/pixels-texture.json). The
individual-pixel calculation on both sets of photographic
shapes also reproduced the continuous pass decisions for all
1,920 fast and game fits.

The shared filter asks for more change on some neutrals. The
root mean squared length of the exact outline across the 384
training drawings was 13.92. On the 16 selected textures it
was **25.36**. The cyanotype changed much less, from 13.94 to
15.02. That difference motivated [a new teaching test](RECOVERY.md).
