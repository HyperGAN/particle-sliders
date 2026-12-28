# Do the examples teach anything beyond an outline filter?

[Main results](../../../../docs/research/teacher-generation.md) · [Original ink choices](PRINTS.md#can-we-collect-a-change-that-a-color-filter-cannot-express) · [Decision rules](PROTOCOL.md#can-the-ink-examples-teach-a-spatial-change) · [Reproduce the test](README.md#repeat-the-pen-drawing-test)

**The hand-designed rule for finding strokes did most of
the work.** Using it to place the dark ink gave 61 useful
drawings on 64 new photos. Fitting the RGB differences
between the original pictures and the proposed drawings
gave none. In the 61 successes, what did the generated
drawings contribute? Replacing them with the unedited
images while keeping the stroke rule still gave **60**.
The test gives little reason to buy more drawn examples
for this particular filter.

The cheap ridge fit predicted the entire 61-image gain
over learning the RGB differences. It was **20.7× faster**
from cached images. These are blind judgments by three
AI readers on one set of learned filters. They do not
establish how a human would rate the drawings or how a
model trained inside the generator would behave.

## Same subjects, different drawings

The user asks for a drawing in dark pen on light paper.
A black and white photograph is insufficient. The
earlier print slider could give the picture a new color.
It could not find a line around a wing or a roof.
This time a spatial filter looks at each pixel's
neighborhood before deciding how much color to add
or subtract.

We already had [two collections](results/ink.json).
For each, one AI reader had selected from 32 subjects
with two proposals each, or 24 with three. We call those
policies **Wide** and **Balanced**. Both cost 96 renders.
Independent votes had credited Wide with 26 useful
teaching pairs and Balanced with 25, out of 32. The
question here is what happened to the images after
training.

The two policies had selected the **same subjects**
in the same order. The difference came down to six
positive choices in the first collection and four in
the second. That gives us a close comparison of the
examples that were actually used. It tells us less about
the value of exploring more subjects in general.

We use the first collection for development and the
second for testing. We freeze each stage before
opening the next set of visual assessments. The learner
never sees the earlier evaluation votes. We know their
totals and the [selected slots](results/ink-choices.csv).

## What can the cheap version learn?

A dark pixel under the brim of a hat might be a shadow.
A narrow group of dark pixels between two much lighter
areas is more likely to mark its outline. The [spatial
features](lines.py) score each pixel against both a small
and a larger neighborhood. **Fine** uses the pixel itself.
**Broad** averages its nearest neighbors first. Each
photograph gets its own ranking from likely stroke to
likely background.

That ranking is hand-designed. It already tells the filter
where it might put a line. **The examples teach the colors
and how much of the scene to cover.** We put the RGB
colors from each training drawing into 100 equally
populated bins, from darkest to lightest. We also measure
the fraction of its pixels that are dark compared with
their surroundings. We tried four ways to transfer
these measurements.

| Method | How to assign a color to each rank |
| --- | --- |
| Median | Use the median color at that brightness percentile across all 16 drawings. |
| Light | Use the same rule on four drawings with a light ground relative to their dark tones. |
| Coverage | Use the darkest and lightest bins for ink and paper. Estimate the ink fraction by counting bins near the dark end. |
| Strokes | Use the same endpoints. Estimate the ink fraction from dark local contrasts in the drawings. |

For the last two rules, cap coverage between 4% and
24% of the area. Give the first half of the coverage
solid ink, then blend to paper over the next full
coverage width. For instance, at 10% coverage, the
first 5% is solid and the blend ends at 15%.
Shifting the drawings one subject over leaves every
curve exactly unchanged. They supply a distribution,
so this version of the task does not require one
drawing to align with its corresponding photo.

For comparison we designed an ink-to-paper ramp by hand,
with dark strokes fading to white by the 19th percentile.
The **authored** filter uses no positive examples. A
strong result for that filter would limit how much
credit the purchased examples can earn.

We fit one cheap ridge regression per candidate. Each
pixel supplies three original color values and ten
interpolation weights. Their linear combination gives
the predicted RGB change. The [stored products](results/pen-dev-plan.json)
let us [reproduce the fits](results/pen-dev-ridge.json)
without any of the original images.

Two AI readers separately saw 408 original and result
pairs each on **24** calibration photos in random order.
The numbers count useful votes per reader. Each vote
requires all three checks described below. We chose the
best transfer and best authored prior separately. We
maximized the weaker reader's score first, then total
votes, then fewer preservation misses and finally fixed
order. The remaining rows are controls. The two neutral
controls use the strokes rule with neutral images
supplying the colors and coverage.

| Plan | Reader A / 24 | Reader B / 24 | Preservation misses / 48 | Split / 24 |
| --- | ---: | ---: | ---: | ---: |
| Median · fine | 7 | 9 | 0 | 4 |
| Median · broad | 9 | 1 | 0 | 8 |
| Light · fine | 23 | 24 | 0 | 1 |
| Light · broad | 20 | 10 | 0 | 10 |
| Coverage · fine | 24 | 24 | 0 | 0 |
| Coverage · broad | 23 | 23 | 0 | 2 |
| Strokes · fine | 16 | 16 | 3 | 2 |
| Strokes · broad | 13 | 15 | 5 | 6 |
| Authored · fine | 14 | 16 | 4 | 2 |
| Authored · broad | 19 | 16 | 2 | 7 |
| Paired RGB · fine | 0 | 0 | 0 | 0 |
| Paired RGB · broad | 0 | 0 | 0 | 0 |
| Neutral strokes · fine | 1 | 6 | 25 | 5 |
| Neutral strokes · broad | 1 | 3 | 27 | 2 |
| Tone | 0 | 0 | 0 | 0 |
| Grayscale | 0 | 0 | 0 | 0 |
| Unchanged | 0 | 0 | 0 | 0 |

We kept **Coverage with fine edges**. Both readers
accepted all 24 outputs. Light missed just one of the
48 individual votes. Among the authored alternatives,
Broad won because the lower of its two scores was
16, compared with 14 for Fine. The two readers split
on seven of Broad's 24 outputs. Both readers rejected
all 24 direct RGB fits at each edge scale.

These were the images used to choose both competitors.
We test the [fixed choices](results/pen-choice.json) on
another collection and new photo subjects below.

## What changes in the full fit?

We took [one native 64 × 64 patch](results/pen-test-plan.json)
per subject in the **second** collection. All seven fits
used the same patch positions, selected subjects, training
seed and 128 steps of ParticleGAN 0.20.1, Unified v22.
We calculated the ranks on the full image before taking
any patches. Inputs and changes share one scale factor
per training set. We set the root mean squared length
of a patch's RGB change to 13 where possible, limiting
the factor to the range 0.25–4. Both sides use the
original units when applying the final filter.

| Method | What did the game learn? |
| --- | --- |
| Wide | The selected ink transfer from the 32 × 2 purchases. |
| Balanced | The same construction using the 24 × 3 selection. |
| First | The first scheduled positive for each of the same 16 subjects in Wide. |
| Neutral | The same transfer, substituting the 16 unedited images for the positives. |
| Paired RGB | The actual pixel differences of the selected Wide pairs, with the same features as Wide. |
| Trained prior | The chosen authored ramp on the same neutral subjects. |
| Tone | The Wide curve using brightness alone to order pixels. |

First still uses the selected subjects. It does not
simulate paying for only one attempt. The positive
selection can affect which subjects make it through.

The other methods apply the authored filter directly or
use [ridge regression](results/pen-test-ridge.json) on
the same training patches and targets. Unchanged and
exact grayscale are negative controls. The intervention
acts on the decoded image. We made no changes to the
diffusion model.

### How did we score each output?

Three other AI readers saw each original alongside a
result, blind to the method, with separate random orders.
Each [complete vote](results/pen-test-votes.csv) needs
all of the following.

- New dark pen strokes form recognizable contours on
  light paper. Hatching is optional. Posterization,
  halos or texture noise alone fail.
- The same subject and framing remain recognizable.
- The picture has no visible breakdown.

Two readers must each approve all three attributes.
Separate two-vote majorities for each attribute are
insufficient. Unreadable cases count as misses.
Identical displays share votes only if both halves
have exactly identical pixels on the same subject.
OFF must reproduce every original.

We require at least 52 useful outputs out of 64,
including at least eight of 16 each for objects,
animals, landscapes and built scenes. At most two
unchanged and two grayscale controls can pass.
**Split** counts cases where the three readers
disagreed on the complete vote.

| Plan | Useful / 64 | Per group | Each reader / 64 | Split | Unreadable votes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wide | 61 | 16, 16, 13, 16 | 62 / 61 / 54 | 8 | 0 |
| Paired RGB | 0 | 0, 0, 0, 0 | 0 / 0 / 0 | 0 | 0 |
| Authored | 37 | 13, 8, 4, 12 | 47 / 38 / 30 | 18 | 0 |
| Trained prior | 37 | 13, 8, 5, 11 | 46 / 40 / 6 | 43 | 0 |
| Balanced | 61 | 16, 16, 13, 16 | 61 / 60 / 55 | 7 | 0 |
| First | 62 | 16, 16, 14, 16 | 62 / 61 / 54 | 9 | 0 |
| Neutral | 60 | 16, 16, 12, 16 | 62 / 59 / 54 | 9 | 0 |
| Tone | 0 | 0, 0, 0, 0 | 0 / 0 / 0 | 0 | 0 |
| Ridge Wide | 61 | 16, 16, 13, 16 | 62 / 61 / 54 | 8 | 0 |
| Ridge Paired RGB | 0 | 0, 0, 0, 0 | 0 / 0 / 0 | 0 | 0 |
| Grayscale | 0 | 0, 0, 0, 0 | 0 / 0 / 0 | 0 | 0 |
| Unchanged | 0 | 0, 0, 0, 0 | 0 / 0 / 0 | 0 | 0 |

We required eight net gains, a positive lower bound and at most two losses in the net count for any group, in addition to the absolute requirements. The 95% intervals use 10,000 paired resamples within the four groups. They describe variation across photographs for these particular fits.

| Wide against | Won | Lost | Tied | Gain in points [95% interval] | Worst group change / 16 | Passed? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired RGB | 61 | 0 | 3 | +95.31 [+90.62, +100.00] | 13 | Yes |
| Authored | 24 | 0 | 40 | +37.50 [+26.56, +48.44] | 3 | Yes |
| Trained prior | 24 | 0 | 40 | +37.50 [+26.56, +50.00] | 3 | Yes |
| Neutral | 1 | 0 | 63 | +1.56 [0, +4.69] | 0 | No |
| Balanced | 0 | 0 | 64 | 0 [0, 0] | 0 | No |
| First | 0 | 1 | 63 | −1.56 [−4.69, 0] | -1 | No |
| Tone | 61 | 0 | 3 | +95.31 [+90.62, +100.00] | 13 | Yes |

**The three misses for Wide were all landscapes.** Wide
beat the fixed authored filter by 24 images. Learning
the authored ramp with the same game still gave 37.
The second version had much worse reader agreement.
One reader accepted 46 of those images and another only
six. All three accepted over 50 with Wide. Unchanged
and grayscale got zero, and no judgment was unreadable.

The crucial comparison for the value of the positive
drawings is **Neutral**. Replacing the drawings with
the unedited photos cost one success. Wide failed the
eight-image improvement rule against Neutral. Switching
to the other purchase plan changed no majority verdicts.
Using the first proposal on each selected subject even
gained one. That does not show we could have selected
the same subjects without inspecting the alternatives.

### Did the ridge fit predict the gain?

Before fitting the game we froze both cheap projections.
The test asks whether the improvement of Wide over
Paired RGB is the same with either learner. It compares
useful outputs by blinded vote. It does not require
the ridge and game images to have identical pixels.
The 95% interval for the difference in gains must stay
strictly inside ±5 points.

| Gain over paired RGB | Points | 95% interval |
| --- | ---: | ---: |
| Ridge | +95.31 | [+90.62, +100.00] |
| Game | +95.31 | [+90.62, +100.00] |
| Game − ridge | 0 | [0, 0] |

**The cheap fit got all 64 paired changes right.** Both
learners failed on the same three images with Wide and
every image with Paired RGB. The zero-width interval
describes resampling these observations. It cannot measure
uncertainty about another fitted model. The displays were
distinct and voted on separately.

The easy decision here was whether to learn arbitrary
pixel differences or first specify where lines belong.
This result does not test whether ridge can resolve a
one-image difference between two good teaching rules.
When the goal is a useful pen filter, try the stroke rule
with unedited photos first and compare visually before
paying for generated alternatives.

## How much computation can the shortcut save?

The [CPU seconds](results/pen-time.json) include startup
for each command on a Ryzen 9 5900X. We reused the
generated images. We count the cost of preparing the
review pairs separately and exclude reader time.

| Set | Ridge fits | Plan from cache | Solve from plan | Game from cache | Prepare reviews |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 15 | 6.60 | 0.38 | — | 72.96 |
| Test | 7 | 6.38 | 0.45 | 141.47 | 106.69 |

Both methods need the pixel measurements. Starting
from the cached renders, the seven ridge fits took
6.83 CPU seconds, including the plan. The seven
game fits took 141.47 seconds, including reconstruction
and verification of that plan. That makes the complete
ridge computation 20.7 times as fast in this run.
Only two of the seven test projections went to the
readers. We excluded the original image generation cost.
