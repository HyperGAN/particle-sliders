# How to repeat the teacher collection experiments

[Question and results](../../../../docs/research/teacher-generation.md) · [Decisions in order](PROTOCOL.md) · [Trial data](results/) · [Original selection study](../)

## Try the releases

[Review new pairs in Anima or Illustrious XL](RELEASE_REPLAY.md#try-it-on-a-new-slider)
or [repeat the Vibe 0.5.0 archive check](RELEASE_REPLAY.md#reproduce-on-cpu)
without a GPU. See [the learned results through a frozen decoder](FIELD.md)
and [reproduce that transfer test](FIELD_RUN.md) for a different model.
The [grayscale control](SILVER.md) asks whether the same attachment
can learn a print when given an exact example on each training subject.

## Choose an experiment

A teacher is a neutral image paired with an example of the requested change.
The search maximizes how often **one fit at raw strength 1× works on new
scenes**. In the original tests 16 distinct subjects must supply
teachers. A [separate test](FEWER.md) changes the number of purchased
pairs while keeping 16 demonstrations. The candidate must pass at least
52/64 new scenes, including 8/16 from each of four groups. An incomplete
collection gets zero. A qualified teacher, a useful pair and a working
slider are three different measurements.

**Short on time?** [Download the price calculator](results/costs.html)
with GitHub's Download raw file button and open it offline.
Set a price for targeted reviews, pick any two plans, and
compare their wins, losses and ties across all conditions
or within one. Selection, price and placement use different
sets of 1,000. Teaching reuses the price sample to isolate
the effect of the demonstrations.
The calculator gives descriptive counts. Use the
[matched comparison](FEWER.md), [eight-pair study](SPARSE.md)
and [forecast tests](FORECAST.md)
for uncertainty and decision rules.

For a text version from the repository root, the command
below uses just the Python standard library. It checks
paired requests and reads the decisions already scored on
both banks. Here we price a targeted judgment at the cost
of two renders. Replace 2 with your own price.

```console
python -m research.probes.teacher_hillclimb.generation.scorecard --grade-cost 2
```

| What would you like to check? | Where to start |
| --- | --- |
| How do I teach the estimated change? | [Fixed and adaptive examples](RECOVERY.md), [apply the rule](#teach-a-filter-on-adaptive-textures) and [repeat the comparison](#repeat-the-adaptive-texture-test) |
| Can we stop before paying for 32 subjects? | [Which six set the direction](STREAM.md), [collect one subject at a time](#collect-one-subject-at-a-time) and [repeat the paired test](#repeat-the-24-start-test) |
| Can we ask for fewer location judgments? | [Ask up to five questions](#ask-up-to-five-questions), [trace one selection](results/mode-selection.svg) and [repeat the comparison](#repeat-the-five-question-test) |
| Can we grade fewer pairs on the two original edits? | [Ask for up to four grades](#ask-for-up-to-four-grades) and [test the same choices without grades](#repeat-the-four-grade-test) |
| Can we finish as soon as we have 16 good pairs? | [Run both prices](#repeat-the-minimum-start-test) and [skip identical fits when comparing two plans](#measure-a-paired-change-with-fewer-fits) |
| Can 12 purchases supply 16 demonstrations? | [Try 12 pairs](#buy-12-pairs-and-teach-on-16) or [see the price test](FEWER.md) |
| Is eight enough if some features have very little effect? | [Try the eight-pair collector](#buy-12-pairs-and-teach-on-16), [repeat its test](#repeat-the-eight-pair-test) and [check how changing the features affects it](SPARSE.md) |
| When can I stop earlier? | [Check the strength after four pairs](#buy-12-pairs-and-teach-on-16) and [compare to a mixture at the same price](#repeat-the-adaptive-purchase-test) |
| Which collections need a second opinion? | [Ask fewer questions for eight pairs](SPARSE.md#which-collections-need-a-second-opinion), [try the callback](#buy-12-pairs-and-teach-on-16) or [bound the loss before training](#repeat-the-selective-review-test) |
| Will pruning erase a faint but requested tint? | [Measure coverage and consistency](SPARSE.md#when-does-a-small-coefficient-matter), [inspect the errors](results/accent.png) or [repeat the paired test](#repeat-the-faint-tint-test) |
| Can we teach both strengths more faithfully? | [Check inactive inputs](SUPPORT.md), [repeat the training comparison](#teach-with-only-the-active-inputs) and [check each strength](accent_parts.py) |
| Which change earns another render? | [Search and matched controls](SEARCH.md) and the [live collector](#try-the-three-prices-on-a-new-collection) |
| Can eight clean fits predict the effect of better teaching? | [Test on two groups of 1,000](FORECAST.md) and [repeat the comparison](#repeat-the-two-part-forecast) |
| When can I stop buying examples of competing locations? | [Check both groups](#stop-when-both-locations-are-clear), [see the price and wrong edits](FORECAST.md#how-much-does-it-cost-to-find-two-locations) and [inspect the purchases](results/placement-plan.csv) |
| Can readers recognize a single print by name? | [Compare four and sixteen examples](SHADES.md#can-you-tell-which-print-was-requested-from-just-one-picture) and [repeat the blind test](#identify-a-single-print) |
| Does a toy predict the effect on training? | [Matched errors](results/forecast.json), [packed coordinates](results/packed.json), [fresh probabilities](results/uncertainty-test.json) and [an early snapshot](#predict-from-an-early-snapshot) |
| How many paired fits will I need? | [Stop using only the fits bought so far](#when-to-stop-a-paired-comparison) and [check the error bound](SEARCH.md#can-we-stop-sooner-when-few-pairs-change) |
| What does the change look like? | [Offline comparison](results/budget.html) and [static results](results/budget.svg) |
| What kept the old collections from working? | [Anima selections and review](ANIMA.md) and [how to repeat them](#use-the-exact-review-order-on-a-new-collection) |
| Do the findings transfer to a one-step generator? | [Print, ink and iris tests](PRINTS.md) and [model setup](#repeat-the-local-generator-experiment) |
| Do the ink teachers improve the result beyond a hand-built outline filter? | [Blinded results](PEN.md) and [repeat the spatial comparison](#repeat-the-pen-drawing-test) |
| Can varied training images teach the same edit better? | [How we chose the textures](GEOMETRY.md) and [retrain on the two banks](#change-only-the-neutral-fields-used-for-teaching) |
| Can a few colors specify the whole edit? | [Try Moonprint on an image](#try-the-cyanotype-on-an-image), [estimate a new print](#estimate-a-print-directly-from-example-images) and [reproduce the print comparison](#repeat-the-direct-estimate) |
| Does the same method work on new training examples? | [Test the median against the middle half](#repeat-the-test-on-eight-fresh-collections-per-tint) and [check the paired results](results/collections.json) |
| Can a correction learned on one shade help new collections? | [Repeat the sepia comparison](#repeat-the-sepia-correction) and [see the paired results](results/sepia.json) |
| Can I specify the ink and paper myself? | [Choose colors](#choose-ink-and-paper) and [compare them with learning from generated examples](SHADES.md) |

## Recalculate from the public data

Run from the repository root in a disposable Python environment. The fast
path uses [the original dependencies](../README.md#start-with-the-cheap-experiments).
The stored tables and weight exports are sufficient for the commands here.
No model downloads, private images, remote grading or GPU are needed.

```sh
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
p=research/probes/teacher_hillclimb/generation
m=research.probes.teacher_hillclimb.generation
out=$(mktemp -d)
python -m pip install ./packages/particle-sliders-vibe numpy==2.4.6 pillow==13.0.0 pytest==9.2.0
(cd "$p" && sha256sum -c SHA256SUMS)
python -m pytest -q -p no:cacheprovider "$p" --ignore="$p/test_fuse.py"
```

**Check the adaptive demonstrations.** Reproduce the choice
of textures and units, reconstruct 480 fresh collections and
score 3,040 training attempts on drawings and photographic
shapes. This also checks the three predictions made before training
and the costs of sampling individual fits. The separate
[length control](#check-training-length-on-the-original-fields)
adds 960 matched attempts.

```console
python -m research.probes.teacher_hillclimb.generation --recovery
```

**Check a lower teaching strength.** Repeat the search and
compare both prices at both strengths on another 320 requests
with 1,600 training attempts. Compare the original fit scaled by
0.95 with a new fit. Both this and the preceding command also
measure how often applying the estimate directly succeeds.

```console
python -m research.probes.teacher_hillclimb.generation --reduction
```

**Check the 24-start rule.** This command verifies the early
collection, refits the cheap solver, scores the 3,200 exported
game attempts and rechecks the paired predictions, including
the [40-fit pilot](#repeat-the-40-fit-prediction). To pass,
the same fit must work on both drawings and photographic shapes.

```console
python -m research.probes.teacher_hillclimb.generation --stream
```

**Check location and print quality.** The first command
reconstructs the four regional effects, counts passes for the
wrong location, checks transfer to the first two edits and
replays the five-question budget and the optional extra votes.
The second replays the two unpaired print comparisons, balanced
swatches, 64 further subjects, six-color check and transfer to Anima from
recorded display measurements and blind votes. It reports
fidelity and visible usefulness separately.
Neither command needs the base image generator or private images.

```console
python -m research.probes.teacher_hillclimb.generation --location
python -m research.probes.teacher_hillclimb.generation --prints
```

**Check the original purchases.** The first command reconstructs
the 240 requests at the same budget. The second uses the 160 fresh
price comparisons. Both reselect the teachers, refit the cheap model
and rescore the exported game filters on the same 64 drawings per
request. They print raw 1× counts, the change with uncertainty and
whether the toy predicted its size to within five percentage points.
They need no output folder. Training the full game again is a
[separate step](#repeat-the-released-image-game).

```console
python -m research.probes.teacher_hillclimb.generation
python -m research.probes.teacher_hillclimb.generation --prices
```

Add `--release 0.20.1` to either command to check the same comparison
on the subsequent release. It includes the original and final ranks.
The extra scores-only arm ran on 0.20.0 alone.

To check the **320 new strength trials**, use the command below. This
comparison used only 0.20.1. It shows which comparisons passed the
ordered tests, the forecast after matching old training errors to
new target strengths and the result of checking half the requests.
The sampling error applies only to the fixed 320 requests.

```console
python -m research.probes.teacher_hillclimb.generation --strength
```

To replay **how many game fits to buy**, the following command
reconstructs both audit decisions from the sealed predictions and
observed wins, losses and ties. It compares each estimate to the
full panel. Both panels were trained in full to measure the error.

```console
python -m research.probes.teacher_hillclimb.generation --sampling
```

Choose any group below. They read the frozen rules in [results](results/).
Writing to a fresh directory keeps a new calculation separate from the
original evidence. Compare a regenerated file with `cmp`. In other
numerical environments, check tolerances and rankings if bytes differ.

```sh
# Saved Anima pools and a separate lighting request
python -m "$m.evening" "$out"
python -m "$m.replay" "$out"
python -m "$m.anima" select "$out"
python -m "$m.anima" evaluate "$out"
python -m "$m.supply" "$out"
python -m "$m.chart" "$out"
python -m "$m.second_look" history "$out"
python -m "$m.second_look" components "$out"
python -m "$m.second_look" select "$out"
python -m "$m.second_look" evaluate "$out"
python -m "$m.inspect_pairs" dev "$out"
python -m "$m.inspect_pairs" test "$out"
python -m "$m.limited" select "$out"
python -m "$m.limited" evaluate "$out"
python -m "$m.rescue_archive" select "$out"
python -m "$m.rescue_archive" evaluate "$out"

# Training replay on procedurally generated RGB images
python -m "$m.stock" evaluate "$out" --supplement
python -m "$m.economize" evaluate "$out"
python -m "$m.forecast" evaluate "$out"
python -m "$m.backtest" evaluate "$out"
python -m "$m.packed" "$out" --replay "$p/results"
python -m "$m.bridge" evaluate "$out"
python -m "$m.rescue_game" evaluate "$out"
python -m "$m.rescue_toy" replay "$p/results"
python -m "$m.uncertainty" dev "$out"
python -m "$m.uncertainty" predict "$out"
python -m "$m.sample" draw "$out"
python -m "$m.consensus_game" evaluate "$out"
python -m "$m.middle_game" evaluate "$out"
python -m "$m.uncertainty" evaluate "$out"
python -m "$m.sample" evaluate "$out"
python -m "$m.factorial" predict "$out"
python -m "$m.factorial" evaluate "$out"
python -m "$m.view" "$out"
python -m "$m.release" evaluate "$out"
python -m "$m.amplitude" predict "$out"
python -m "$m.strength_forecast" predict "$out"
python -m "$m.upgrade" plan "$out"
python -m "$m.amplitude" evaluate "$out"
python -m "$m.strength_forecast" evaluate "$out" --source "$out"
python -m "$m.upgrade" evaluate "$out"
python -m "$m.geometry" "$out"
python -m "$m.textures" "$out"
python -m "$m.texture_forecast" predict "$out"
python -m "$m.texture_game" evaluate "$out"
python -m "$m.texture_forecast" evaluate "$out"
python -m "$m.texture_game" evaluate "$out" --initial
python -m "$m.stream" "$out"
python -m "$m.stream_game" predict "$out"
python -m "$m.stream_game" verify "$out"
python -m "$m.stream_archive" "$out"
python -m "$m.stream_caps" "$out"
python -m "$m.stream_readout" "$out"
python -m "$m.stream_example" "$out"
python -m "$m.pilot" predict "$out"
python -m "$m.pilot" evaluate "$out"
python -m "$m.region_game" predict "$out"
python -m "$m.region_readout" "$out"
python -m "$m.region_replay" "$out"
python -m "$m.six" predict "$out"
python -m "$m.six" verify "$out"
python -m "$m.six_readout" "$out"
python -m "$m.mode_search" "$out"
python -m "$m.mode_game" predict "$out"
python -m "$m.mode_readout" "$out"
python -m "$m.mode_example" "$out"
python -m "$m.dispute" predict "$out"
python -m "$m.dispute_readout" "$out"
python -m "$m.units" choose "$out"
python -m "$m.band" choose "$out"
python -m "$m.relative" choose "$out"
python -m "$m.relative" verify "$out"
python -m "$m.recovery_game" plan "$out"
python -m "$m.length_forecast" predict "$out"
python -m "$m.length_forecast" evaluate "$out"
python -m "$m.correction_study" plan "$out"
python -m "$m.correction_study" evaluate "$out"
python -m "$m.recovery_readout" "$out"
python -m "$m.recovery_view" "$out"
python -m "$m.normalized" plan "$out"
python -m "$m.normalized" evaluate "$out"
python -m "$m.display_check" recovery "$out"
python -m "$m.strength_search" "$out"
python -m "$m.strength_trial" plan "$out"
python -m "$m.strength_trial" evaluate "$out"
python -m "$m.scale_check" inputs "$out"
python -m "$m.scale_check" evaluate "$out"
python -m "$m.display_check" strength-trial "$out"
python -m "$m.grade_search" "$out"
python -m "$m.grade_game" plan "$out"
python -m "$m.grade_game" verify "$out"
python -m "$m.grade_order" "$out"
python -m "$m.grade_order" "$out" --test
python -m "$m.grade_readout" "$out"
python -m "$m.minimum_game" sample "$out"
python -m "$m.minimum_game" plan "$out"
python -m "$m.prefix" plan prefix-dev "$out"
python -m "$m.prefix" choose prefix-dev "$out"
python -m "$m.prefix" plan prefix "$out"
python -m "$m.prefix" predict prefix "$out"
python -m "$m.minimum_readout" "$out"
python -m "$m.reconsider" plan "$out"
python -m "$m.reconsider_readout" "$out"
python -m "$m.preview" prepare "$out"
python -m "$m.preview" examples "$out"
python -m "$m.preview_readout" "$out"
python -m "$m.prefix_readout" "$out"
python -m "$m.changed" check graded "$out"
python -m "$m.changed" check minimum "$out"
python -m "$m.few_search" "$out"
python -m "$m.few_game" plan "$out"
python -m "$m.few_game" verify "$out"
python -m "$m.few_readout" "$out"
python -m "$m.few_display" "$out"
python -m "$m.shrink" plan "$out"
python -m "$m.shrink" verify "$out"
python -m "$m.shrink" evaluate "$out"
python -m "$m.combined" plan "$out"
python -m "$m.combined_readout" "$out"
python -m "$m.correction" history "$out"
python -m "$m.correction" predict "$out"
python -m "$m.correction_readout" "$out"
python -m "$m.retaught" plan "$out"
python -m "$m.retaught" verify "$out"
python -m "$m.retaught_readout" "$out"
python -m "$m.matched_chart" "$out"
python -m "$m.sparse" "$out"
python -m "$m.sparse_game" plan "$out"
python -m "$m.sparse_game" verify "$out"
python -m "$m.sparse_readout" "$out"
python -m "$m.selective" "$out"
python -m "$m.selective_readout" plan "$out"
python -m "$m.selective_readout" evaluate "$out"
python -m "$m.accent" "$out"
python -m "$m.accent_pilot" "$out"
python -m "$m.accent_game" plan "$out"
python -m "$m.accent_game" verify "$out"
python -m "$m.accent_readout" "$out"
python -m "$m.accent_view" "$out"
python -m "$m.accent_parts" "$out"
python -m "$m.accent_parts" "$out" --trained
python -m "$m.support_search" "$out"
python -m "$m.support_pilot" "$out"
python -m "$m.support_game" plan "$out"
python -m "$m.support_game" verify "$out"
python -m "$m.support_readout" "$out"
python -m "$m.support_units" "$out"
python -m "$m.staged" "$out"
python -m "$m.staged_game" plan "$out"
python -m "$m.staged_game" verify "$out"
python -m "$m.staged_readout" "$out"
python -m "$m.sixteen" plan "$out"
python -m "$m.sixteen" verify "$out"
python -m "$m.sixteen_readout" "$out"
python -m "$m.product" plan "$out"
python -m "$m.product" stress "$out"
python -m "$m.product_readout" "$out"
python -m "$m.placement_search" "$out"
python -m "$m.placement_game" plan "$out"
python -m "$m.placement_readout" "$out"
python -m "$m.calibration" "$out"
python -m "$m.calibration_readout" "$out"
python -m "$m.precision" "$out"
python -m "$m.scorecard" --html "$out"
python -m "$m.stopping" plan "$out"
python -m "$m.stopping" prices "$out"
python -m "$m.stopping" strength "$out"
python -m "$m.remaining" plan "$out"
python -m "$m.remaining" prices "$out"
python -m "$m.remaining" strength "$out"
python -m "$m.strength_chart" "$out"
python -m "$m.quantized" "$out"

# Choices from paid SD-Turbo images, visual checks and decoder scores
python -m "$m.prints" dev "$out"
python -m "$m.prints" select "$out"
python -m "$m.votes" "$out"
python -m "$m.print_review" select "$out"
python -m "$m.print_review" evaluate "$out"
python -m "$m.questions" select "$out"
python -m "$m.questions" evaluate "$out"
python -m "$m.ink" select "$out"
python -m "$m.ink" evaluate "$out"
python -m "$m.rescue_ink" select "$out"
python -m "$m.rescue_ink" evaluate "$out"
python -m "$m.iris" select "$out"
python -m "$m.iris" evaluate "$out"
python -m "$m.standards" check "$out"
python -m "$m.readout" evaluate "$out"
python -m "$m.output_votes" evaluate "$out"
python -m "$m.shared" "$out"
python -m "$m.review_fit" evaluate "$out"
python -m "$m.marginal" evaluate "$out"
python -m "$m.discount" evaluate "$out"
python -m "$m.confirm" select "$out"
python -m "$m.confirm_readout" evaluate "$out"
python -m "$m.confirm_readout" audit "$out"
python -m "$m.chart_readout" evaluate "$out"
python -m "$m.chart_readout" audit "$out"
python -m "$m.positive_readout" dev "$out"
python -m "$m.positive_stop" "$out"
python -m "$m.positive" estimate "$out"
python -m "$m.positive_readout" evaluate "$out"
python -m "$m.positive_readout" audit "$out"
python -m "$m.distill_readout" evaluate "$out"
python -m "$m.distill_readout" audit "$out"
python -m "$m.equalize" select "$out"
python -m "$m.chroma_chart" forecast "$out"
python -m "$m.chroma_readout" evaluate "$out"
python -m "$m.subjects" lock "$out"
python -m "$m.subjects" evaluate "$out"
python -m "$m.subjects" audit "$out"
python -m "$m.repeat_prints" "$out"
python -m "$m.print_chart" "$out"
python -m "$m.moonprint_readout" evaluate "$out"
python -m "$m.donors" plan "$out"
python -m "$m.donor_check" evaluate "$out"
python -m "$m.print_agreement" "$out"
python -m "$m.cyanotype" "$out"
python -m "$m.transfer" plan "$out"
python -m "$m.transfer_readout" evaluate "$out"
python -m "$m.collection_search" "$out"
python -m "$m.collections_trial" plan "$out"
python -m "$m.collections_trial" combine "$out"
python -m "$m.collections_review" evaluate "$out"
python -m "$m.sepia" sweep "$out"
python -m "$m.sepia" plan "$out"
python -m "$m.sepia_readout" evaluate "$out"
python -m "$m.presets" "$out"
python -m "$m.shade_trial" plan paid "$out"
python -m "$m.shade_trial" plan control "$out"
python -m "$m.shade_measure" fast "$out"
python -m "$m.shade_readout" "$out"
python -m "$m.shade_review" evaluate "$out"
python -m "$m.shade_names" evaluate "$out"
python -m "$m.shade_budget" score "$out"
python -m "$m.shade_budget" evaluate "$out"
python -m "$m.swatches" plan "$out"
python -m "$m.swatches" evaluate "$out"
python -m "$m.shade_review" evaluate "$out" --swatches
python -m "$m.identify" plan "$out"
python -m "$m.identify_readout" "$out"
python -m "$m.ramp" plan "$out"
python -m "$m.ramp" fast "$out"
python -m "$m.ramp_readout" "$out"
python -m "$m.pen_trial" ridge development "$out"
python -m "$m.pen_review" select development "$out"
python -m "$m.pen_trial" ridge test "$out"
python -m "$m.pen_readout" "$out"
python -m "$m.capped_sweep" "$out"
python -m "$m.capped" plan "$out"
python -m "$m.capped" evaluate "$out"
(for file in "$out"/*; do
  cmp "$file" "$p/results/$(basename "$file")" || exit 1
done)
```

[The budget explorer](results/budget.html) lets you compare matched fits
on all 160 fresh draws. Use GitHub’s Download raw file button and open
the file offline. Choose **Hold cost fixed** to separate retry placement
from the choice of training targets. Select *Targeted · matched 80* and then *Coarse · same
80* to change the review without changing requests. Filter to *Models
disagree* for cases where the predicted change differs. The dial affects
the previews. Expand **See all 64 test scenes** to find where one
fit lost a framing group. Choose any tile to inspect the same drawing.
The scores always refer to the unadjusted 1× result.
For GitHub's inline version see the [static table](results/budget.svg).

Expand **Inspect the training pairs** to see every selected teacher
in the current plan or its comparator. Pick a thumbnail to compare the
paid edit with the teaching target on the same neutral. The receipts
link constructed targets to the original paid edits. For each
measured change the matching action must be unique in that scene.
The panels use the training drawings and stay at 1×. The desired
edit and its two error measures are for inspection after selection.
A short set shows the paid edits and leaves the training target blank.

The [two illustrated teachers](results/teachers.png) are the largest
adjustments by RGB distance in the first request for each edit. Their
relative errors divide the length of the error by the length of the
desired change. To include all selected examples in the targeted
ten-retry experiment, run this after-the-fact diagnostic. The score
here is on teaching images. It uses the synthetic answer only to
describe the change made by the median.

```python
import numpy as np
from research.probes.teacher_hillclimb import pixels
from research.probes.teacher_hillclimb.generation import factorial

errors = {"placed_direct": [], "middle": []}
receipts = {key: [] for key in errors}
for task, head, scenes, coef, cost in factorial.menu():
    arm = head[3]
    if arm in errors:
        receipts[arm].append((task.seed, head[-1], cost))
        goal = pixels.filters(task.effect)[0]
        gain, spill = pixels.readings(task.gram[scenes], coef, goal)
        errors[arm].append(np.hypot(gain - 1, spill))
assert receipts["placed_direct"] == receipts["middle"]
before, after = map(np.array, errors.values())
assert before.shape == after.shape == (160, 16)
print("Lower error", (after < before).sum(), "higher", (after > before).sum())
print("Medians", np.median(before), np.median(after))
```

[The direct rendering audit](quantized.py) checks all the held-out
drawings against the floating-point 1× verdict, then clips and rounds
the neutral, target and model images to eight-bit channels. It also
checks whether the other effect passes before and after rounding.
This takes longer than scoring from summaries. The `pixels-*.json`
files list verdict changes in the order condition, effect, seed, plan,
number of passing scenes before rounding and number after.
The displayed check uses the full exported parameters. The browser
uses 32-bit floats for previews.

The RGB training replay redraws the same held-out images and refits the
cheap solver. The learned game weights are inputs. The decoder replay
uses saved sums of products computed **after** display clipping and
rounding. It checks every fit ID, ordering, reference curve and panel
receipt. Neither the raw images nor a new visual vote can be recovered
from the public tables.

## Try the cyanotype on an image

Download [the offline preview](results/cyanotype.html) using
GitHub's download button. Open the saved HTML in a browser.
Choose the game or least squares on either side and drag across
the preview. You can use your own PNG, JPEG or WebP. Processing
stays in the browser. **Save PNG** exports the right side at the
displayed strength, with a maximum long edge of 2,048 pixels.
The counts come from [the two measured panels](ANIMA.md#what-if-the-reference-blue-is-too-pale).
Switching panels changes the counts and leaves the filter fixed.

Use Python for the original dimensions. The input is an array
of RGB or RGBA bytes, with no special preprocessing. The map
preserves the alpha channel. The default uses ridge regression.
Choose `method="approved"` for the first game fit. These are
global color filters applied after generation.

```python
import numpy as np
from research.probes.teacher_hillclimb.generation import cyanotype

image = np.full((16, 16, 3), 90, dtype=np.uint8)
blue = cyanotype.apply(image)
game = cyanotype.apply(image, method="approved")
assert (blue[:, :, 2] > blue[:, :, 0]).all()
assert np.array_equal(cyanotype.apply(image, strength=0), image)
```

## Estimate a print directly from example images

When the entire edit is a recoloring of the same pixels, it can
be possible to learn the RGB mapping from example prints alone.
The [positive-only collector](positive.py) takes an image callback.
It returns a 4 × 3 matrix for the RGB residual, including the bias
in the last row. `apply` adds the scaled change before clipping.
The [decoder folding check](fuse.py) shows how to apply the same
edit at the last convolution on the tested image model.

Here is a runnable example using a gray ramp and a tint. Replace
`example` with a callback that returns an H × W × 3 float array on
a unit RGB scale or `None` if a purchase failed. H and W must be
multiples of 16. Give every index a new subject. For the same
subject, action 2 puts the [description](render.py) last and
action 5 puts it first. The two actions share the same starting
noise. A subject contributes at most once to each color estimate.

```python
import numpy as np
from research.probes.teacher_hillclimb.generation import positive

ramp = np.broadcast_to(np.linspace(0.02, 0.98, 64)[:, None, None], (64, 64, 3))


def example(scene, action):
    return ramp + np.array([-0.07, 0.01, 0.09])


result = positive.collect("cyan", example)
assert result.renders == 64 and result.measurements == (32, 32)
assert result.apply(ramp, alpha=0) is ramp
printed = result.apply(ramp, alpha=1).clip(0, 1)
assert (printed[..., 2] > printed[..., 0]).all()
```

Use `"sepia"` for the warm print and `suffix_only=True` for
the 32-render schedule. Check for `result.weight is None` before
applying it to real inputs. This indicates that at least one
brightness band lacked three qualifying subjects. The collector
implements the print experiment. The paired collector below also
supports edits that use local image structure.

To reproduce a [stopping experiment](results/positive-stop.json),
set `suffix_only=True` with `stop_after=k`. Each brightness band
must then have at least k contributing prompts before collection
can end early. If it reaches the limit of 32, the usual three
contributions per band suffice for an estimate. No early threshold
cleared the development test on both tints.

To try the estimator chosen in the [36-rule search](results/collection-search.json),
return one positive per subject using action 2. This example pays for
32 calls. It keeps the middle half of the clear readings in each
channel and brightness band before averaging. Use
`collection_search.ORIGINAL` in place of `collection_search.locked()`
for the median on the same schedule.

```python
import numpy as np
from research.probes.teacher_hillclimb.generation import collection_search

ramp = np.broadcast_to(np.linspace(0.02, 0.98, 64)[:, None, None], (64, 64, 3))


def positive_only(i):
    return ramp + np.array([-0.07, 0.01, 0.09])


result = collection_search.collect("cyan", positive_only, collection_search.locked())
assert result.renders == 32 and result.measurements == (32, 32)
assert result.weight is not None and result.apply(ramp, 0) is ramp
```

## Collect one subject at a time

Use [stream.run](stream.py) when a single linear map could describe
the edit across subjects. Each start costs a neutral render and,
if admitted, one attempt to produce the edit. By default, stop
after **at least 24 starts** and **16 eligible subjects**. A short
collection at 32 starts receives retries on failed subjects in
order. The collector never requests the unused neutrals.

Check that 32 starts can supply 16 distinct eligible subjects.
On the [archived Anima collections](ANIMA.md#when-are-32-starts-too-few)
four of five requests could never reach that threshold. Treat a
missing map as a failed attempt. The archive replay also measures
what it would cost to keep looking beyond this limit.

Here is a runnable example where the first nine subjects fail.
The collector needs 25 starts to get 16 valid pairs. It uses
six of those pairs to estimate the direction and all 16 to set
the strength. No rating of later subjects enters either step.

```python
import numpy as np
from research.probes.teacher_hillclimb.generation import collect, stream

features = {}
calls = []


def start(i):
    calls.append((i, "off"))
    rgb = np.random.default_rng(60 + i).uniform(0.2, 0.8, (256, 3))
    features[i] = np.column_stack([rgb, np.ones(len(rgb))])
    return collect.Neutral(i % 4, 0.05, 0, features[i])


def edit(i, action):
    calls.append((i, action))
    if i < 9:
        return None
    change = np.tile([0.07, 0.01, -0.08], (256, 1))
    return collect.Edit(0.8, 2, 0.95, 0.90, change)


run = stream.run(start, edit, seed=81)
assert run.renders == len(calls) == 50 and run.starts == 25
assert len(run.direction) == 6 and len(run.chosen) == 16
assert set(run.direction) <= set(run.chosen)
for i, k in run.chosen:
    target_change = features[i] @ run.common
    assert target_change.shape == (256, 3)
```

See [the callback fields](#try-the-three-prices-on-a-new-collection)
and [checks before training](#check-before-spending-on-training).
For the [location test](STREAM.md#what-if-the-right-color-lands-in-the-wrong-place),
pass `prefer_review=True` to prefer clear positives with an absent OFF
when picking the six. Break ties by the usual score. Pass
`scale_on_direction=True` to use those six for the reference length
as well. The two options affect the estimated map. They leave the
purchases and 16 selected teachers unchanged.

You can cap total renders with `max_renders` between twice the
floor and 96. The collector reserves space for both calls before
starting another subject. The cap includes rejections. Check
`run.common is not None` for a complete set. A value of
`run.limited` indicates the chosen direction could not be scaled
to the desired length within the allowed range. `floor=32`
repeats the original minimum purchases but still uses the top
six for direction. The other floors are 16, 20, 24 and 28.

The 13-feature drawing test then applies the map to
[16 fixed textures](GEOMETRY.md). Each texture uses the same
feature columns as a drawing. This example uses a different
feature space and only illustrates the purchase interface.

## Teach a filter on adaptive textures

This example uses the [same 13 gray-image features](../pixels.py)
as the drawing experiments. It collects 16 teachers and turns
their estimated change into 16 new training pairs. Grading is
deliberately simple here. Every pair shows the requested change.

```python
import numpy as np
from research.probes.teacher_hillclimb import pixels
from research.probes.teacher_hillclimb.generation import collect, stream, teaching

x = {}


def start(i):
    _, x[i] = pixels.drawing(0, i % 4, i)
    return collect.Neutral(i % 4, 0.0, 0, x[i])


def edit(i, action):
    # Vary the strength of a measured change in the dark regions.
    change = x[i][:, :1] * [0.02, 0.06, 0.12] * (0.9 + i / 120)
    return collect.Edit(0.8, 2, 0.95, 0.90, change)


run = stream.run(start, edit, seed=81)
assert run.common is not None
features, changes, multiplier = teaching.demonstrate(run.common)
assert features.shape == (16, 4096, 13)
assert changes.shape == (16, 4096, 3)
assert np.allclose(features @ run.common, changes, atol=1e-12, rtol=0)
assert 0.25 <= multiplier <= 4
```

With the [released training environment](#replay-the-version-comparison)
use the following call after the example. The common multiplier
applies only when training. Apply `fitted` directly to ordinary
unscaled features to predict a new RGB change.

```py
from research.probes.teacher_hillclimb import field, field_control

fitted = field.fit(
    features, changes, seed=81, release="0.20.1", **field_control.locked()
)
```

Use `run.collection.common` instead of `run.common` after
a [placement survey](#ask-up-to-five-questions). Check first that
the collection is complete. Both routes assume these particular
features and one shared linear map. A map from unrelated features
can have the same shape and still be meaningless on the textures.
See the [matched test](RECOVERY.md) for the limits of this approach.

## Ask for up to four grades

For the two original edits the [four-grade test](RECOVERY.md)
checks how often a few specific questions can replace full grading.
Keep ordinary quality, intensity and subject match scores. Set
`grade=-1` when collecting a neutral or an edit. Only `ask(i, k)`
sees a targeted question, such as whether there are **two** trailing
outlines. Return a Python integer, 0 for absent, 1 for weak and
2 for clear. Ask about the change from OFF to ON. The rule compares
average grades between two groups of edits. An absent change
gives that group zero. It doesn't count as a vote for the other group.

```python
import numpy as np
from research.probes.teacher_hillclimb.generation import (
    collect,
    grade_order,
    grade_search,
    graded,
)


def start(i):
    return collect.Neutral(i % 4, 0, -1, np.eye(4))


def edit(i, k):
    change = np.roll(np.eye(4)[:, :3], i % 2, axis=0)
    return collect.Edit(0.8, -1, 1, 1, change)


def ask(i, k):
    return 2 if i % 2 == 0 else 0


rules = grade_search.locked()
checked = graded.run(start, edit, ask, seed=513, rule=rules["few"])
assert len(checked.answers) == 4
assert checked.collection.renders == 48
assert all(i % 2 == 0 for i, k in checked.collection.direction)
same = graded.run(start, edit, None, seed=513, rule=rules["none"])
assert not same.answers and same.collection.bought == checked.collection.bought
early = graded.run(
    start, edit, ask, seed=513, rule=rules["few"], stop_order=grade_order.locked()
)
assert early.collection.direction == checked.collection.direction
np.testing.assert_array_equal(early.collection.common, checked.collection.common)
```

The tiny example illustrates the callback order. To teach
`checked.collection.common` on adaptive textures use the actual
13 features from the [preceding example](#teach-a-filter-on-adaptive-textures).
Check for an incomplete collection before training. For the
original coarse comparison, use `rule=None`.

For the four-grade rule, `stop_order=grade_order.locked()`
asks first about the group that wins a tie. The callback stops
once no remaining grade can change the answer. The
[complete replay](results/grade-stopping.json) records every
question it actually needs. This assumes the answer to a
particular question is independent of when it is asked.

Both `graded.run` and `modes.run` accept `floor=16` to stop
as soon as 16 suitable pairs are available. The default
is 24 starts. The cap of 32 subjects, fallback retries,
and requirement of 16 different subjects stay the same.
Measure both price and quality when changing the floor.

## Buy 12 pairs and teach on 16

The [12-pair test](FEWER.md) separates two quantities.
We estimate a filter from fewer examples, then show it
on the same number of training images. The policy stops
at 12 eligible pairs on distinct subjects. The price
includes the neutral image for each subject, unsuccessful
edits and retries. In this example the first edit always
qualifies, so it needs only 24 renders.

```python
import numpy as np
from research.probes.teacher_hillclimb import pixels
from research.probes.teacher_hillclimb.generation import (
    accent,
    collect,
    few_pairs,
    selective,
    sparse,
    staged,
    teaching,
)

observed = {}


def start(i):
    _, observed[i] = pixels.drawing(0, i % 4, i)
    return collect.Neutral(i % 4, 0.0, -1, observed[i])


def edit(i, k):
    color = [0.02, 0.06, 0.12] if i % 3 else [0.12, 0.06, 0.02]
    delta = observed[i][:, :1] * color * (0.9 + i / 120)
    return collect.Edit(0.8, -1, 0.95, 0.90, delta)


def ask(i, k):
    return 2 if i % 3 else 0


review = few_pairs.run(start, edit, ask, seed=81)
paid = review.collection
assert paid.renders == 24 and len(paid.chosen) == 12
assert len(review.answers) <= 4 and paid.common is not None
assert paid.required == 12 and paid.readiness()["action"] == "review"
features, changes, multiplier = teaching.demonstrate(paid.common)
assert features.shape == (16, 4096, 13)
np.testing.assert_allclose(features @ paid.common, changes, atol=1e-12, rtol=0)

smaller = sparse.run(start, edit, ask, seed=81)
eight = smaller.collection
assert eight.renders == 16 and eight.required == len(eight.chosen) == 8
assert len(smaller.answers) <= 4 and eight.common is not None
inputs, targets, scale = teaching.demonstrate(eight.common)
assert len(targets) == 16
np.testing.assert_allclose(inputs @ eight.common, targets, atol=1e-12, rtol=0)

fewer_questions = selective.run(start, edit, ask, seed=81)
assert fewer_questions.collection.bought == eight.bought
used = fewer_questions.answers
assert used == smaller.answers[: len(used)]

protected = accent.run(start, edit, ask, seed=81)
assert protected.collection.bought == eight.bought
assert protected.answers == smaller.answers

adaptive = staged.run(start, edit, ask, seed=81)
group = adaptive.collection
assert group.required in (4, 6, 8, 12) and group.common is not None
assert group.renders == 2 * group.required and len(adaptive.answers) <= 4
```

The five calls above are separate experiments. The example
edits always succeed on the first attempt. In a real run,
charge every purchase in `group.renders`. The adaptive version
buys more pairs when the first changes look too weak. It uses
one nested collection, including any failed attempts. It
waits until all buying stops to ask for grades. Its thresholds
assume our 64 × 64 images and the original units.

Selective review uses the same pairs as Eight. It can choose
one group without asking any questions. Its confidence depends
on how well subject match predicts the intended edit. Pass
`policy="first"` to `selective.run` to keep the first check
even at high confidence. Both versions can stop at a top
first grade. Either can change the result. Keep
`sparse.run` as the reference when testing an unfamiliar source.

`accent.run` changes only the final estimate. It checks
the coverage of each weak feature and how consistently
it appears in the chosen examples. It asks exactly the
same questions as `sparse.run` on identical inputs.

Check for `paid.common is None` before training. This
means the run failed to collect the required pairs. To
try the 16-pair comparison, pass `rule=few_pairs.REFERENCE`.
The returned filter already includes its strength adjustment.
Use `paid.readiness(reviews)` for a separate review of the
purchased subjects. It requires 12 confirmed pairs for this
policy and 16 for the reference. The few targeted grades
in `review.answers` do not confirm every chosen pair.
Use the [same training call](#teach-a-filter-on-adaptive-textures)
on the new arrays. The demonstration method assumes our
specific 13 features and a shared filter. Twelve examples
alone would still fail the older 16-pair requirement.

The second call pays for eight pairs. It also changes how
the filter is estimated. It removes feature rows with RGB
length below half the largest and adjusts the size on the
paid inputs. This assumes the features expose individual
parts of the edit. Check the [change of basis](SPARSE.md)
before using it with another representation.

## Ask up to five questions

Use [modes.run](modes.py) only for an edit where exactly **two**
locations compete and you can distinguish the requested one.
Both images use `grade=-1` because the location review comes
later. Supply the same intensity estimate for an edit of either
region if they are equally strong. The collector first chooses
16 examples using intensity and quality. It then separates their
fitted changes into two groups by angle. The callback receives a
paid subject and action and returns a boolean. A no vote supports
the other group. That assumption breaks when neither location
is right, the pair mixes both, or a third change is possible.

Here a subject has two pixels. One edit lights the first and the
other lights the second. Only every third subject has the wanted
change. The example keeps the correct minority eligible.

```python
import numpy as np
from research.probes.teacher_hillclimb.generation import collect, modes


def start(i):
    return collect.Neutral(i % 4, 0, -1, np.eye(2))


def edit(i, action):
    delta = np.zeros((2, 3))
    delta[int(i % 3 == 0), 0] = 1
    return collect.Edit(0.8, -1, 0.9, 0.9, delta)


def check(i, action):
    return i % 3 == 0


run = modes.run(start, edit, check, seed=81, protect_minority=True)
assert run.collection.renders == 48
assert 3 <= len(run.answers) <= 5
assert len(run.collection.chosen) == 16
assert 1 <= len(run.collection.direction) <= 6
assert all(i % 3 == 0 for i, _ in run.collection.direction)
assert run.collection.common[1, 0] > 0.9
```

With the original ranking (`protect_minority=False`, the default)
all eight correct examples disappear from this particular selection.
The remaining changes point the same way. When no distinct groups
can be formed the collector asks **zero** questions and falls back
to six coarse examples. Check `run.answers` before trusting that
fallback. If the set is short, `run.collection.common` is missing.
The example assumes truthful answers. See [the location results](STREAM.md)
for the effect of correlated mistakes.

The [extended budget](PROTOCOL.md#should-we-buy-more-votes-if-the-first-three-disagree)
is optional. Add `limit=9` to the same call to continue until
one group leads by three or has five votes. This never changes
which two groups compete. Repeating a question with someone
who systematically misreads the request supplies little new
evidence. Rotate independent readers where available.

## Try the three prices on a new collection

[collect.run](collect.py) asks for one render at a time. Use it for a
research task in which one linear edit could plausibly work across scenes.
Its inputs are 32 measured neutrals and two possible actions per neutral,
drawn from six wordings using a reproducible schedule. A callback costs
one render even when it rejects an edit. Keep the underlying images, scores
and noise seeds under the same keys for later comparison.

This example uses a made-up global color change. The first four scenes
cannot produce a valid edit. The collector never sees the other options
until it pays for them.

```python
import numpy as np
from research.probes.teacher_hillclimb.generation import collect

features = {}
calls = []


def start(i):
    rgb = np.random.default_rng(10 + i).uniform(0.15, 0.85, (256, 3))
    features[i] = np.column_stack([rgb, np.ones(len(rgb))])
    return collect.Neutral(i % 4, 0.05, 0, features[i])


def edit(i, k):
    calls.append((i, k))
    if i < 4:
        return None
    change = np.tile([0.07, 0.01, -0.08], (256, 1))
    return collect.Edit(0.8, 2, 0.95, 0.90, change)


run = collect.run(start, edit, seed=81, plan="middle")
assert len(run.chosen) == 16 and run.renders == 74
assert tuple(calls) == run.bought
assert run.common is not None
assert run.readiness()["unreviewed_scenes"] == 28
# Suppose a reviewer checked each eligible edit and found the change
# clearly present on only three scenes.
reviews = {key: key[0] in (4, 5, 6) for key in run.eligible}
report = run.readiness(reviews)
assert report["confirmed_scenes"] == report["possible_scenes"] == 3
assert report["action"] == "collect"
# The proposed filter still exists. The report does not run a fit.
for i, k in run.chosen:
    target_change = features[i] @ run.common
    assert target_change.shape == (256, 3)
```

- A `Neutral` carries its framing group, OFF score, visible effect grade
  and a matrix of neutral features, one row per pixel. Use the same
  feature columns, scale and pixel count in every scene. For example,
  take linear RGB as three floating-point channels on a 0–1 scale and
  append a column of ones. When a hard OFF check such as structure
  rules out all edits of a neutral, set `admitted=False`. The
  collector always skips edits with OFF above 0.35. Keep those
  neutral features in the bank for comparing the other changes.
- An `Edit` carries the ON score, visible grade, quality, match and the
  measured RGB change at those pixels. Convert both images to floating
  point **before** subtracting ON minus OFF. Unsigned subtraction can
  turn a darkening into a large increase. Grades run from 0 absent to
  2 clear, or −1 unknown. Scores run from 0 to 1. Return `None` on
  any failed admission check. The collector accepts only OFF ≤0.35,
  ON > OFF, quality ≥0.5 and match ≥0.5. The caller must also check
  structure. A malformed accepted edit raises an error.
- `minimum` starts with one edit per admitted scene. If needed, it buys second
  attempts on failed scenes until 16 qualify or none remain.
  `middle` tops this up to 42 edits when enough options remain.
  With 32 eligible starts this gives ten second attempts.
  When deciding which optional retries to buy, it gives priority
  to the weakest **valid** first edits, then to failed attempts.
  Once chosen, that final batch runs in scene order.
  `full` buys both edits of all eligible starts. The plans share the same rank,
  one teacher per scene and a common filter. A short collection has
  `common=None`. Do not treat it as a fitted slider.
- `run.chosen` gives ordered (scene, action) keys. For the direct
  baseline, use the measured RGB change at each chosen key. For the
  shared target, use `features[i] @ run.common` at that scene. On these
  linear toys you can also apply the filter itself without a second fit.

### Check before spending on training

Use `run.readiness(reviews)` with a dictionary keyed by the
`(scene, action)` pairs in `run.eligible`. Review the neutral
and the proposed edit together. Mark `True` only when the change
is clear, the subject and shot match, and the result looks intact.
Use `False` for a failed check, `None` for an inconclusive check
and omit pairs you haven't reviewed. The automated scores alone
never promote a pair to confirmed.

Each eligible scene counts once. One useful pair confirms it.
Otherwise any uninspected candidate puts it in the unreviewed
count. If all have been seen, a remaining unknown makes it
inconclusive. Count a failure only after ruling out every eligible
candidate. The possible count includes confirmed, unreviewed and
inconclusive scenes.

| Action | Meaning for a collection of 16 |
| --- | --- |
| `collect` | Even a perfect result on every unresolved pair cannot fill all 16. Try a different cue or source of examples. |
| `review` | Enough scenes could still work. Inspect the remaining candidates. |
| `reselect` | At least 16 scenes have useful pairs, but some current choices lack confirmation. |
| `confirmed` | The 16 chosen pairs have passed the visual check. Check the trained output separately. |

These are recommendations about the available pairs. The report
does not spend renders, replace examples or change a target.
It distinguishes a complete collection from a useful one. In the
[archive](ANIMA.md#where-do-we-lose-useful-examples), even the
rejected pairs could only bring the irises to three useful scenes.

**Strength.** The common filter defaults to the median response
length. Pass `upper_quartile=True` to `collect.run` to use the
75th percentile instead. Both options keep the same choices,
median direction and bounded rescaling. This changes the targets
before the single training run. It leaves the dial at 1×.

**Strict budget.** The tested ten-retry rule can use more than 74 renders
if it needs more attempts to reach 16 qualifying scenes. To cap it,
call `collect.run(start, edit, seed=81, plan="middle", max_renders=74)`.
The argument includes the 32 neutrals. Its allowed range starts at
64 for minimum, 74 for middle or 96 for full and ends at 96. The
collector checks the limit before calling either function. If the
budget runs out early, keep `run.common=None` as a failure. See
[how often the cap mattered](SEARCH.md#what-if-74-is-a-hard-limit).

**Wording.** By default, `seed` determines the two actions at each
start. To try a description after the subject and then before it,
pass `actions=(2, 5)` for the [photographic prompts](render.py).
This overrides the seeded order. In that experiment, take the
selected keys and [average other palettes](marginal.py) to form
the teaching targets. The common RGB filter in `run.common` is a
separate approach to target construction.

Keep the scores under stable keys for any rerun. A workflow that
replaces rejected neutrals has an additional cost.

## Use the fallback on a new collection

[rescue.run](rescue.py) accepts two callbacks. It asks for one image at
a time. `start(i)` returns whether neutral scene `i` permits edits.
`edit(i, k)` returns whether the new pair for action `k` clears all hard
checks. Each call costs one render. The caller should store the images
and scores under stable keys. Seed each render from its key so moving a
retry does not change its result. Keep the original rank and tie order.

This example has 15 qualifying scenes in the first 24. Scene 25 supplies
the missing pair. It runs on CPU with no weights.

```python
from research.probes.teacher_hillclimb.generation import rescue, retry

order = retry.schedule(32, seed=81)
records = []


def start(i):
    records.append((i, None))
    return True


def edit(i, k):
    records.append((i, k))
    return (i < 15 or i == 24) and k == order[i, 0]


run = rescue.run(order, 3, width=6, budget=96, start=start, edit=edit)
assert run.scheduled_starts == 24 and run.starts == 25
assert run.eligible.any(axis=1).sum() == 16
assert len(records) == len(set(records)) == 96
```

Use `run.paid` and `run.eligible` to rank only the purchased candidates.
`run.scheduled` describes the original fixed schedule and can include
actions that were replaced. The three-attempt plan needs enough starts
to spend its budget including rejections. The two-attempt version
assumes 32 admitted scenes, with the third action available on the
first 24. A complete original collection always gets the full original
menu. A short collection can change. There is no guarantee about
time-to-result, policies that train on short sets, or order-dependent
renderers.

## Use the exact review order on a new collection

[inspect_pairs.inspect](inspect_pairs.py) accepts one already-gated
pool and a callback. Each option needs a request ID (`vibe`), integer
scene and option IDs, its original ON score (`boss`), and boolean
`valid` and `kept` flags. Keep the original input order for ties.
Exactly 16 incumbents must occupy different scenes. The callback
gets only the anonymous key of the pair to inspect. Return a Python
boolean. Cache the answer for that pair in a live integration.

This small example adds a single strong alternative. It takes two
answers to confirm a swap. The first 15 slots stay in order.

```python
from research.probes.teacher_hillclimb.generation import inspect_pairs

pool = [
    dict(
        vibe="scene edit", scene=i, option=1, kept=i < 16, valid=True, boss=1 - i / 100
    )
    for i in range(17)
]


def inspect_pair(key):
    request, scene, option = key
    return scene != 15


choices, inspected = inspect_pairs.inspect(pool, inspect_pair)
assert len(inspected) == 2
assert [scene for _, scene, _ in choices] == [*range(15), 16]
```

The new teacher must have a readable neutral below clear, a clear
positive, a matching subject and shot, and an intact positive. The
[limited variant](limited.py) adds an optional maximum number of
inspections and retains uninspected incumbents. It can miss worthwhile
changes. Neither function changes a hard check or needs hidden votes.

## Search on CPU

The first three modules vary the choice of prompt, where to retry and
how many distinct starts to buy. Next, keep 32 × 2 paid candidates
fixed and vary the ranking of the valid pairs. The cost studies ask
when a second attempt can be skipped. A separate fallback postpones
extra attempts on eligible scenes until it knows whether the original
plan would have filled. See [the conditions and decision gates](PROTOCOL.md).

```sh
for module in simulate retry breadth agreement saving trim flex consensus middle; do
  python -m "$m.$module" dev "$out"
  python -m "$m.$module" test "$out"
done
python -m "$m.agreement" coarse "$out"
python -m "$m.ablate" "$out"
python -m "$m.rescue_toy" test "$out"
python -m "$m.backtest" predict "$out"
```

Use development requests for new designs. The confirmation sets are
public now. Reserve a different seed range and publish the proposed
rule, baselines and failure criteria before opening new outcomes.
Coordinate ascent uses raw successes first and passing scenes second.
Check a new winner against the originals on the **same draws**.
Running `dev` reproduces a lock. Evaluation reads the committed lock
even when development wrote another file to `$out`.

### When to stop a paired comparison

To screen a **single** new comparison, record the cheap predictions
first. The [partial audit](stopping.py) accepts 160 or 320 paired
requests when using [the original allocator](sample.py). Each row
contains two pass counts from 24 simulations per plan. A game callback
trains both plans on the same request and seed. It returns 1 if only
the new plan works, −1 if only the old one works, or 0 for a tie.
Short collections count as failures of their respective plans.

This example makes every prediction and fit a tie. Even when all
observed outcomes agree, the program needs to allow for the ones
it has yet to buy. With the two planned looks and this interval,
the first possible stop is at three quarters on either panel.

```python
import numpy as np
from research.probes.teacher_hillclimb.generation import sample, stopping

hits = np.zeros((160, 2), dtype=int)
priority = sample.allocation(hits, seed=81)[0]
stage = stopping.batches(priority, seed=82)
paid = []


def compare(i):
    paid.append(i)
    return 0


audit = stopping.audit(hits[:, 0] - hits[:, 1], stage, compare)
assert len(set(paid)) == len(paid) == audit["pairs"] == 120
assert audit["saved"] == 40
assert audit["looks"][-1]["interval_pp"] == [-1.875, 1.875]
```

Freeze the two independent random seeds and the predictions before
reading outcomes. Keep the proposed schedule. Save callback results
under stable keys. The [95% interval](SEARCH.md#when-is-it-safe-to-stop)
concerns the mean over this panel. It allows for the two planned
looks at this single contrast. It does not cover picking a winner
from many such comparisons, any unobserved safety check or the cost
of the forecasts. Use all pairs to confirm a finalist.

**A second way to stop** can check fewer fits when changes are sparse.
It [bounds the number of unobserved changes](SEARCH.md#can-we-stop-sooner-when-few-pairs-change)
after each purchase. Use it for a single prespecified comparison.
In the following example the first 20 pairs will be wins. The rest
will be ties. In a real search, run both fits in `compare`, keep
the outputs and count the net win only after the two are scored.

```python
import numpy as np
from research.probes.teacher_hillclimb.generation import remaining

hits = np.zeros((160, 2), dtype=int)
hits[:20, 0] = 24
paid = []


def compare(i):
    paid.append(i)
    return int(i < 20)


result = remaining.screen(hits, seed=4437, acquire=compare)
assert result["pairs"] == len(set(paid)) == len(paid)
assert result["estimate_pp"] == 12.5
```

Use a fresh random seed independent of the game and forecasts. Commit
the predictions, request keys in row order, training seeds, sampling
seed and choice of method in advance. Each method has its own 95%
guarantee on a fixed panel. Choosing whichever result looks best
after running both invalidates that guarantee.

### Check individual fits when the prediction expects many changes

[Sampling individual fits](RECOVERY.md#can-we-buy-just-enough-training-to-check-the-gain)
allows either plan to succeed without having to run its
counterpart. Use a 2 × n array, proposed plan first. Predict 1
for success, 0 for failure and −1 to buy that fit immediately.
Supply an optional boolean `complete` array of the same shape.
Use `False` only when a short collection already guarantees a
miss. In this example a cheap check expects all proposed fits
and no control fits to pass. There are a few exceptions.

```python
import numpy as np
from research.probes.teacher_hillclimb.generation import corrections

p = np.zeros((2, 320), dtype=int)
p[0] = 1
p[:, :4] = -1
calls = []


def acquire(arm, i):
    calls.append((arm, i))
    # In a live comparison, run only this fit and return its binary score.
    return int(i >= 3) if arm == 0 else int(i == 30)


result = corrections.screen(p, seed=911, acquire=acquire)
assert result["priority"] == 8
assert result["fits"] == len(calls) == len(set(calls))
assert result["fits"] < 640
assert result["interval_pp"][0] <= 100 * 316 / 320 <= result["interval_pp"][1]
```

Record the population, per-fit seeds, predictions and a fresh
independent random seed before looking at any of the outcomes.
Use one inspection design per comparison. The returned interval
accounts for early stopping. Its uncertainty is about which
fits to inspect within this fixed set of requests. Retain the
full tests for conditions, wrong edits and final selection.

### Repeat the released image game

Use the [packaged training environment](../README.md#repeat-the-released-game-runs).
Keep all other variables as in the fast path. Use a separate working
directory so the files from independent shards do not mix.

```sh
parts=$(mktemp -d)
for i in $(seq 0 19); do
  python -m "$m.forecast" fit "$parts" --shard "$i"
  python -m "$m.stock" fit "$parts" --shard "$i"
  python -m "$m.stock" fit "$parts" --supplement --shard "$i"
  python -m "$m.economize" fit "$parts" --shard "$i"
  python -m "$m.rescue_game" fit "$parts" --shard "$i"
  python -m "$m.consensus_game" fit "$parts" --shard "$i"
  python -m "$m.middle_game" fit "$parts" --shard "$i"
  python -m "$m.factorial" fit "$parts" --shard "$i"
done
python -m "$m.stock" evaluate "$parts" --source "$parts" --combine --supplement
python -m "$m.forecast" verify "$parts" --source "$parts"
python -m "$m.economize" evaluate "$parts" --source "$parts" --combine
python -m "$m.forecast" evaluate "$parts" --source "$parts"
python -m "$m.rescue_game" evaluate "$parts" --combine --controls "$parts"
python -m "$m.consensus_game" evaluate "$parts" --combine --source "$parts"
python -m "$m.middle_game" evaluate "$parts" --combine --source "$parts"
python -m "$m.factorial" evaluate "$parts" --combine --source "$parts"
```

Each pair of shards covers one of ten cells. The first shard in each
pair also runs the coarse check for the ranking comparison. `game` contains the controls and breadth trial.
`ranking` adds the selectors and coarse readings, `budget` adds the
cheaper plans and `rescue-game` adds only the newly filled requests.
`rescue-game-all.csv` includes complete baseline fits reused without
retraining. Do not add the sample sizes of these files together.
Each export binds the paid mask, ordered teacher IDs, training images and
framing groups. The exact-teacher control has no proposed render budget.

The fresh 160 draws use separate exports. `consensus-game` has
1,200 rows for the original plans, controls and minimum prices.
`middle-game` adds 480 attempts on those same draws. Combine the
first file before the second. They include a wrong-effect check at
1× in addition to the original calibrated control. The cost files
include the outcome of applying each estimated common filter directly,
without a second fit.

A separate [four-way comparison](factorial.py) holds the render count
fixed on each draw. It reuses the 240 ten-retry median results and
adds 720 attempts. The [locked table](results/factorial-plan.csv)
has one line per selection and target. Repeated selection digests
mean the same ordered pairs were used for a different target.
In this comparison both optional retry placements get the same
number of extra attempts after the minimum plan.

[The retrospective check](backtest.py) revisits the 240 earlier
requests. Its `predict` command rebuilds all 15 sets of probabilities
from the original 48 training draws. The [prediction file](results/backtest.csv)
contains success counts out of 24. Its `evaluate` command uses the
published file and game receipts. For each condition, the other four
conditions determine which model to use. We repeat the choice within
each bootstrap resample. This check was designed after seeing the
missed forecasts. The next comparison has separate, later trials.

[The probability check](uncertainty.py) uses the first 48 published RGB
draws as a library of training errors. It chooses how to use those errors
on 720 earlier attempts on 240 requests. A frequency table for complete
collections gives a simpler baseline. Run `uncertainty dev` and
`uncertainty predict` before opening new game results. Read
[predictions.csv](results/predictions.csv) as a list of raw 1× forecasts.
Evaluation checks the table against the
[recorded predictions](https://github.com/HyperGAN/particle-sliders/commit/c8f1140da7c4155eb376dbae8b74e141fc535697)
and reports observed success in four quarter-width probability bands.
Each starts at its lower endpoint and the last includes 1.
A lower mean squared error on individual probabilities need not imply
a better estimate of the difference between two plans.

[The random audit](sample.py) asks how well **80 of those 160 pairs**
could estimate the full difference. [The locked sample](https://github.com/HyperGAN/particle-sliders/commit/8fc1563f92011c269b4e5d183b574cda2d352c00)
lists each plan’s predicted passes among 24 simulated training errors.
For `priority_weight`, run both full fits on every row with weight 1 or
5. The 60 most uncertain requests have weight 1. Twenty requests drawn
uniformly from the other 100 have weight 5. The two equal-budget
random designs give their selected rows weight 2. Zero means skip
the request in that design.

For a sample, start with the mean predicted change on all 160.
In [the estimate](sample.py), each paid pair contributes the actual
change minus the predicted change, multiplied by its weight and
divided by 160. For the uncorrected designs set all predictions to
zero. Only the 80 responses are required to estimate the change.
We ran all 160 to check the estimate and compute the exact sampling
error of each design for this particular panel. Evaluate the
[error calculation](results/sample.json) separately from the
bootstrap over requests.

For a matched CPU cost, time just the twenty `forecast fit` processes
and the twenty `stock fit` processes without `--supplement`. Use GNU
`/usr/bin/time -f '%U %S'` with each invocation and sum user and system
seconds, including interpreter startup. The synthetic fast fit uses
sufficient statistics. Generating diffusion images and evaluating
the held-out trials are separate work. `forecast verify` must reproduce
all 960 fast predictions from the timed exports, including missing fits.

### Replay the version comparison

The [0.20.1 pin](https://github.com/HyperGAN/particle-sliders/blob/14e01df6880af0bc8c24a8ee133a3bffb3b647f8/packages/particle-sliders-core/pyproject.toml)
appeared after the main experiments began. Repeat the [matched release check](release.py)
in a separate CPU environment with the same fast-path dependencies.
The original run commands above still require 0.20.0. The
`release fit` command requires core and ParticleGAN 0.20.1 and
HyperGAN 2.10.1. The public replay with no new training works
without either stack.

```sh
python -m pip install 'particle-sliders-core[test,serialization] @ git+https://github.com/HyperGAN/particle-sliders.git@14e01df6880af0bc8c24a8ee133a3bffb3b647f8#subdirectory=packages/particle-sliders-core' particlegan==0.20.1 torch==2.13.0
parts=$(mktemp -d)
for i in $(seq 0 19); do
  python -m "$m.release" fit "$parts" --shard "$i"
done
python -m "$m.release" evaluate "$parts" --parts "$parts"
cmp "$parts/release-weights.csv" "$p/results/release-weights.csv"
```

Every file has 48 original comparison rows and 56 price rows.
The analysis matches all 2,080 receipts to the earlier parameters
and scores both releases from the weights. An incomplete collection
contributes a failed decision but cannot count as an identical
export. These are repeat measurements on the same 400 requests.

### Repeat the 320-request strength comparison

Use the 0.20.1 environment above. The two ten-retry arms share
the exact pairs, order and cost. The [purchase ledger](results/amplitude-plan.csv)
also includes the target digests and fast answers. The
[strength forecasts](results/strength-forecast.csv) reuse errors
measured on 480 earlier game fits on 0.20.0. No new model enters
these forecasts. Simulated filters are scored on the new test bank
only after the training targets are fixed.

```sh
parts=$(mktemp -d)
python -m "$m.amplitude" predict "$parts"
python -m "$m.strength_forecast" predict "$parts"
python -m "$m.upgrade" plan "$parts"
for name in amplitude-plan strength-forecast strength-sample upgrade-plan; do
  cmp "$parts/$name.csv" "$p/results/$name.csv" || exit 1
done
for i in $(seq 0 19); do
  python -m "$m.amplitude" fit "$parts" --shard "$i"
done
python -m "$m.amplitude" evaluate "$parts" --parts "$parts"
cmp "$parts/amplitude-weights.csv" "$p/results/amplitude-weights.csv"
cmp "$parts/amplitude.csv" "$p/results/amplitude.csv"
python -m "$m.strength_forecast" evaluate "$parts" --source "$parts"
cmp "$parts/strength-forecast.json" "$p/results/strength-forecast.json"
```

Seven plans on each of the 320 requests and four more on the first
eight per cell give 2,560 attempted fits. Even shards have 144 rows,
odd shards 112. The [forecast check](results/strength-forecast.json)
compares raw predictions, unmatched errors and strength-matched
errors. It repeats the half-sample test on the new panel.

The [40 upgrade decisions](results/upgrade-plan.csv) forecast an
additional purchase using only the ten-retry teachers and the older
0.20.0 outcomes. The two net columns are sums of signed changes on
the 24 closest historical requests and all 80 for the same operator.
Divide each by its own count for the expected gain. The forecast
needs no test image. The assessment uses every paired training
outcome, including those left at the lower price in the replay.

The [sensitivity check](results/geometry.json) applies the learned
drawing filters to the geometry of two sets of neutral photographs
with the same two mathematically defined edits as in the drawings.
Only per-image products of the 13 features are needed. The new
images have interleaved framing groups, so the scorer reorders
them before checking the four group floors. The procedure for
extracting these products is in the fresh print test below.

### Change only the neutral fields used for teaching

This paired comparison takes each exact or estimated common
filter in the ten-retry study and applies it to 16 gray textures.
The paid scene selections, the estimated strengths and the final
drawing and photographic tests stay fixed. The [search](textures.py)
uses the feature products of the training drawings and 16
development neutrals. It can be repeated without the original
images. The [design record](results/texture-design.json) includes
the index of every field and the successive replacements.

Use the 0.20.1 training environment. Each of 20 independent
shards has 48 attempts on the final textures and 32 on the
starting textures. The two designs use the same 320 requests and
training seeds as above. The starting bank omits the median arm.

```sh
parts=$(mktemp -d)
python -m "$m.textures" "$parts"
cmp "$parts/texture-design.json" "$p/results/texture-design.json"
python -m "$m.texture_forecast" predict "$parts"
cmp "$parts/texture-predictions.json" "$p/results/texture-predictions.json"
for i in $(seq 0 19); do
  python -m "$m.texture_game" fit "$parts" --shard "$i"
  python -m "$m.texture_game" fit "$parts" --shard "$i" --initial
done
python -m "$m.texture_game" evaluate "$parts" --parts "$parts"
python -m "$m.texture_game" evaluate "$parts" --parts "$parts" --initial
for name in texture.csv texture-weights.csv texture.json unoptimized.csv unoptimized-weights.csv unoptimized.json; do
  cmp "$parts/$name" "$p/results/$name" || exit 1
done
```

### Repeat the 24-start test

Use the 0.20.1 environment above. The
[plan](results/stream-plan.csv) lists each purchase count and the
indices used to estimate direction. Divide each index by six.
The quotient gives the zero-based scene and the remainder gives
the action. The forecast in the final two columns uses the first
photographs. Final evaluation uses the second photographs.

```sh
python -m "$m.stream" "$parts"
cmp "$parts/stream-dev.json" "$p/results/stream-dev.json"
python -m "$m.stream_game" predict "$parts"
cmp "$parts/stream-plan.csv" "$p/results/stream-plan.csv"
for i in $(seq 0 19); do
  python -m "$m.stream_game" fit "$parts" --shard "$i" || exit 1
done
python -m "$m.stream_readout" "$parts" --parts "$parts"
for name in stream.csv stream-weights.csv stream.json; do
  cmp "$parts/$name" "$p/results/$name" || exit 1
done
```

To inspect one request, run `python -m "$m.stream_example" "$parts"
--seed 930001` with any request ID in the plan. It writes
`direction.png` with the 16 selected pairs and the two game
outputs. Without a seed it also writes `direction-cyanotype.png`.
For each effect it takes the first request where the top six
turned a drawing-bank miss into a pass, or the first request if
there were no wins. It shows the first drawing that changed
status, falling back to the first drawing if none did. The
denominators in [the report](STREAM.md) cover the entire panel.

### Repeat the 40-fit prediction

These pilot fits use only the first four upper-quartile targets per
group from the earlier texture experiment. They are repeated here so
that a timing run includes their cost. The forecast needs the first
photographic bank and excludes the new game exports. Evaluation
checks that all 40 pilots match the earlier experiment, then tests
the predictions against the 1,280 recorded game attempts.

```sh
small=$(mktemp -d)
python -m "$m.pilot" fit "$small"
cmp "$small/pilot-0.csv" "$p/results/pilot-0.csv"
python -m "$m.pilot" predict "$small"
cmp "$small/pilot-forecast.csv" "$p/results/pilot-forecast.csv"
python -m "$m.pilot" evaluate "$small"
cmp "$small/pilot.json" "$p/results/pilot.json"
```

### Test four new edits and check the original two again

The [location test](region.py) uses the unedited photographic
inputs only. The published [feature products](results/region-photos.json)
suffice for the purchases and game fits. To verify them against
the original 128 neutral renders use `python -m "$m.region" "$parts"
--cache "$cache"` and compare `region-photos.json`.
With the same cache, `python -m "$m.region_replay" "$parts"
--cache "$cache"` runs the public collector 800 times using
full pixel changes and writes `region-callbacks.json`. It checks
the paid set, the chosen and preferred IDs and the estimated
filter against the results from the feature products.

To see how the saved fits place color on the same shape run
`python -m "$m.region_replay" "$parts" --condition rare --index 0`.
It draws `regions.png` and rechecks the counts on both banks.
Try `rare` or `common` and any index from 0 through 19.

Use the same 0.20.1 environment as for the shorter collections.
The [plan](results/region-plan.csv) lists the paid, selected and
preferred indices using the same six actions per subject. The
last six columns contain the predictions and scene counts. The
[second plan](results/six-plan.csv) retains the original 320
targeted and 80 coarse selections. Its last two columns refer
to joint success of the fast fits on drawings and the second
photographic bank.

```sh
python -m "$m.region_game" predict "$parts"
python -m "$m.six" predict "$parts"
for tag in region six; do
  cmp "$parts/$tag-plan.csv" "$p/results/$tag-plan.csv" || exit 1
done
for i in $(seq 0 19); do
  python -m "$m.region_game" fit "$parts" --shard "$i" || exit 1
  python -m "$m.six" fit "$parts" --shard "$i" || exit 1
done
python -m "$m.region_readout" "$parts" --parts "$parts"
python -m "$m.six_readout" "$parts" --parts "$parts"
for name in region.csv region-weights.csv region.json six.csv six-weights.csv six.json; do
  cmp "$parts/$name" "$p/results/$name" || exit 1
done
```

### Repeat the five-question test

Use the same 0.20.1 environment, cache and training directory as
above. The [development screen](results/modes-dev.json) picks a
rule on 256 requests. The [new plan](results/modes-plan.csv) lists
all 1,600 attempts on 320 further requests. Each row records the
review order and answers. Its predictions use the first photographic
bank. The actual game and the separate check with the cheap solver
use the second. Each numbered training shard handles 16 requests.

```sh
python -m "$m.mode_search" "$parts"
cmp "$parts/modes-dev.json" "$p/results/modes-dev.json"
python -m "$m.mode_game" predict "$parts"
cmp "$parts/modes-plan.csv" "$p/results/modes-plan.csv" || exit 1
for i in $(seq 0 19); do
  python -m "$m.mode_game" fit "$parts" --shard "$i" || exit 1
done
python -m "$m.mode_readout" "$parts" --parts "$parts"
for name in modes.csv modes-weights.csv modes.json; do
  cmp "$parts/$name" "$p/results/$name" || exit 1
done
```

With the private neutral images available, `python -m "$m.mode_replay"
"$parts" --cache "$cache"` also verifies the live callback. Both
versions of the grouped rule made the same purchases and obtained
the same answers as their corresponding plans across 640 runs.
The maximum absolute difference in any map coefficient was below
4.2 × 10⁻¹². See [the receipt](results/modes-callbacks.json).

### Check all disputed votes

This [analysis](dispute_readout.py) uses the 320 original
`minority` fits and the group not taken in each case. It
checks that the initial questions, answers and choices replay
exactly before training. Use the same 0.20.1 environment.

```sh
python -m "$m.dispute" predict "$parts"
cmp "$parts/dispute-plan.csv" "$p/results/dispute-plan.csv" || exit 1
for i in $(seq 0 19); do
  python -m "$m.dispute" fit "$parts" --shard "$i" || exit 1
done
python -m "$m.dispute_readout" "$parts" --parts "$parts"
for name in dispute.csv dispute-weights.csv dispute.json; do
  cmp "$parts/$name" "$p/results/$name" || exit 1
done
```

In the [output](results/dispute.json), `9/90` means up to
nine distinct readers with 90% accuracy, one per question.
`1/90` means one reader with a persistent interpretation of
the requested location. For `3/90` three readers take turns.
Each result includes both five- and nine-question limits.

### Test extra votes with adaptive training

The original demonstrations failed the exact control.
For a [second check](STREAM.md#does-the-same-vote-help-with-adaptive-training),
keep the 24-start choices from two later panels. Together
they already supply 320 adaptive results and their exact
controls. On 0.20.1 train the other choice for each of the
320. Check each outcome on drawings and the third bank of
photographic shapes used for the original adaptive tests.
Both the original answers and the complete distribution of
votes are in the [results](results/reconsider.json).

```sh
other=$(mktemp -d)
python -m "$m.reconsider" plan "$other"
cmp "$other/reconsider-plan.csv" "$p/results/reconsider-plan.csv" || exit 1
for i in $(seq 0 19); do
  python -m "$m.reconsider" fit "$other" --shard "$i" || exit 1
done
python -m "$m.reconsider_readout" "$other" --parts "$other"
for f in reconsider.csv reconsider-weights.csv reconsider-estimates.csv reconsider.json; do
  cmp "$other/$f" "$p/results/$f" || exit 1
done
```

### Inspect two estimates on the same drawing

The [blind comparison](STREAM.md#can-one-preview-replace-the-location-questions)
uses both possible location estimates. Each reader sees
one drawing with OFF on the left and two possible edits.
No model download, photos or new fits are required.
The two commands below reproduce the [index](results/preview-index.csv)
and [decision](results/preview.json) from the public
products and [recorded votes](results/preview-votes.csv).

```sh
compare=$(mktemp -d)
python -m "$m.preview" prepare "$compare"
python -m "$m.preview_readout" "$compare"
for f in preview-index.csv preview.json; do
  cmp "$compare/$f" "$p/results/$f" || exit 1
done
```

To inspect the cards, install Pillow and run the following
in the same shell. Only the image packs are additional.
Keep each reader in their own folder. Put `left` (middle
panel), `right` (last panel), `tie` or `unreadable` in each
choice field in the three ratings sheets before collection.

```sh
python -m "$m.preview" prepare "$compare" --packs "$compare/pack"
python -m "$m.preview" examples "$compare"
# Pause for independent decisions.
python -m "$m.preview" collect "$compare" --packs "$compare/pack"
cp -R "$p/results" "$compare/new"
cp "$compare/preview-votes.csv" "$compare/new/"
python -m "$m.preview_readout" "$compare" --source "$compare/new"
```

The previews are 64 × 64 displays enlarged threefold.
Each choice costs two output inspections, regardless of
which branch wins. This accounting excludes the diagnostics
used to check reader accuracy. Record any change in the
reader instructions or model separately.

### Repeat the adaptive texture test

Use [the 0.20.1 environment](#replay-the-version-comparison).
The first three searches cost 60, 12 and 36 fits. The
[additional check](results/relative-validation.json) costs 24
more. Each command takes any earlier locked inputs from
`results/`. Compare them before proceeding. The 20 new shards
have 152 scheduled attempts each.

We ran the new shards on a second CPU with PyTorch 2.13.0+cpu.
We used one thread and the following settings on that machine.
The [controls](PROTOCOL.md#portability-check-before-starting-the-3040-new-attempts)
include six exact matches to the original machine before training.

```sh
export ATEN_CPU_CAPABILITY=avx2 MKL_ENABLE_INSTRUCTIONS=AVX2 ONEDNN_MAX_CPU_ISA=AVX2
export NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR OPENBLAS_CORETYPE=Haswell
```

```sh
for a in units band relative; do
  python -m "$m.$a" fit "$parts" || exit 1
  cmp "$parts/$a-development.json" "$p/results/$a-development.json" || exit 1
  python -m "$m.$a" choose "$parts" || exit 1
  cmp "$parts/$a-choice.json" "$p/results/$a-choice.json" || exit 1
done
python -m "$m.relative" check "$parts"
cmp "$parts/relative-check.json" "$p/results/relative-check.json" || exit 1
python -m "$m.relative" verify "$parts"
cmp "$parts/relative-validation.json" "$p/results/relative-validation.json" || exit 1
python -m "$m.recovery_game" plan "$parts"
cmp "$parts/recovery-plan.csv" "$p/results/recovery-plan.csv" || exit 1
python -m "$m.length_forecast" predict "$parts"
cmp "$parts/length-forecast.csv" "$p/results/length-forecast.csv" || exit 1
python -m "$m.correction_study" plan "$parts"
cmp "$parts/corrections-plan.json" "$p/results/corrections-plan.json" || exit 1
for i in $(seq 0 19); do
  python -m "$m.recovery_game" fit "$parts" --shard "$i" || exit 1
done
python -m "$m.recovery_readout" "$parts" --parts "$parts"
python -m "$m.length_forecast" evaluate "$parts"
python -m "$m.correction_study" evaluate "$parts"
for name in recovery.csv recovery-estimates.csv recovery-weights.csv recovery.json length-forecast.json corrections.json; do
  cmp "$parts/$name" "$p/results/$name" || exit 1
done
```

To draw the [six examples](results/recovery.png) from the
saved fits, run `python -m "$m.recovery_view" "$parts"`.
Add `--index 1` through `--index 19` to change the draw
within the first condition for every edit.

The [purchase replay](results/recovery-callbacks.json)
uses pixel arrays from the original 128 collection neutrals.
The [new evaluations](results/recovery-photos.json) use a
further [64 neutral images](#check-the-prints-on-64-new-subjects).
To rebuild both files with the original cache, run

```sh
python -m "$m.recovery_callbacks" "$parts" --cache "$cache"
python -m "$m.recovery_readout" "$parts" --cache "$cache"
for name in recovery-callbacks.json recovery-photos.json; do
  cmp "$parts/$name" "$p/results/$name" || exit 1
done
```

### Check training length on the original fields

Use the [same release](#repeat-the-adaptive-texture-test). The
first step fits the two development seeds on each of six
exact filters at length 13. The remaining 960 attempts use
the stopped collections and matching exact controls from
the adaptive comparison. Each shard contains 48 attempts.

```sh
python -m "$m.normalized" pilot "$parts"
cmp "$parts/normalized-pilot.json" "$p/results/normalized-pilot.json" || exit 1
python -m "$m.normalized" plan "$parts"
cmp "$parts/normalized-plan.csv" "$p/results/normalized-plan.csv" || exit 1
for i in $(seq 0 19); do
  python -m "$m.normalized" fit "$parts" --shard "$i" || exit 1
done
python -m "$m.normalized" evaluate "$parts" --parts "$parts"
for name in normalized.csv normalized-estimates.csv normalized-weights.csv normalized.json; do
  cmp "$parts/$name" "$p/results/$name" || exit 1
done
```

### Repeat the test at 95% teaching strength

Use the [same training environment](#repeat-the-adaptive-texture-test).
Keep the user setting at 1×. Apply the reduction only to the
estimated map before preparing the training pairs. The exact
control always receives the unaltered filter.

```sh
python -m "$m.strength_search" "$parts"
cmp "$parts/strength-search.json" "$p/results/strength-search.json" || exit 1
python -m "$m.strength_trial" plan "$parts"
cmp "$parts/strength-trial-plan.csv" "$p/results/strength-trial-plan.csv" || exit 1
python -m "$m.scale_check" inputs "$parts"
cmp "$parts/scaling-inputs.csv" "$p/results/scaling-inputs.csv" || exit 1
for i in $(seq 0 19); do
  python -m "$m.strength_trial" fit "$parts" --shard "$i" || exit 1
done
python -m "$m.strength_trial" evaluate "$parts" --parts "$parts"
python -m "$m.scale_check" evaluate "$parts"
for name in scaling.csv scaling.json; do
  cmp "$parts/$name" "$p/results/$name" || exit 1
done
for name in strength-trial.csv strength-trial-estimates.csv strength-trial-weights.csv strength-trial.json; do
  cmp "$parts/$name" "$p/results/$name" || exit 1
done
```

### Repeat the four-grade test

Use the same environment, inputs, two strengths and training
seeds as in the preceding test. These 960 attempts share the
stored exact and targeted controls from that test. The first
five commands repeat the search and check the complete plan,
live callbacks and stopping orders without training. The
`grade_readout` command also works on its own without
`--parts` to replay all the saved games.

```sh
grades=$(mktemp -d)
python -m "$m.grade_search" "$grades"
python -m "$m.grade_game" plan "$grades"
python -m "$m.grade_game" verify "$grades"
python -m "$m.grade_order" "$grades"
python -m "$m.grade_order" "$grades" --test
for name in grade-search.json graded-plan.csv graded-callbacks.json grade-order.json grade-stopping.json; do
  cmp "$grades/$name" "$p/results/$name" || exit 1
done
for i in $(seq 0 19); do
  python -m "$m.grade_game" fit "$grades" --shard "$i" || exit 1
done
python -m "$m.grade_readout" "$grades" --parts "$grades"
for name in graded.csv graded-estimates.csv graded-weights.csv graded.json; do
  cmp "$grades/$name" "$p/results/$name" || exit 1
done
```

### Repeat the minimum-start test

Use the same 0.20.1 environment as the adaptive test. The
calibration sample contains 144 earlier fitted matrices.
Regenerate it from the public exports, then reproduce the
new estimates, prices and pilot predictions. Checking the
live callbacks requires the neutral image cache from the
[location test](#ask-up-to-five-questions). Skip the two
callback lines to work from the saved feature products alone.

```sh
early=$(mktemp -d)
python -m "$m.minimum_game" sample "$early"
cmp "$early/minimum-sample.csv" "$p/results/minimum-sample.csv"
python -m "$m.minimum_game" plan "$early"
cmp "$early/minimum-plan.csv" "$p/results/minimum-plan.csv"
python -m "$m.minimum_callbacks" "$early" --cache "$cache"
cmp "$early/minimum-callbacks.json" "$p/results/minimum-callbacks.json"
for i in $(seq 0 19); do
  python -m "$m.minimum_game" fit "$early" --shard "$i" || exit 1
done
python -m "$m.minimum_readout" "$early" --parts "$early"
for name in minimum.csv minimum-estimates.csv minimum-weights.csv minimum.json; do
  cmp "$early/$name" "$p/results/$name" || exit 1
done
```

### Predict from an early snapshot

Use the 0.20.1 environment. Preserve the 128-step horizon
even when stopping after only part of the trajectory.
Repeat 144 old trajectories and verify their final weights,
then apply the chosen stopping time to 1,440 fresh starts.
The last command checks the saved full runs from the
minimum-start test. The training commands only use those
requests and their planned examples.

```sh
snap=$(mktemp -d)
for tag in prefix-dev prefix; do
  if [ "$tag" = prefix-dev ]; then
    last=3
    task=choose
    result=prefix-choice.json
  else
    last=19
    task=predict
    result=prefix-forecast.csv
  fi
  python -m "$m.prefix" plan "$tag" "$snap" || exit 1
  cmp "$snap/$tag-plan.csv" "$p/results/$tag-plan.csv" || exit 1
  for i in $(seq 0 "$last"); do
    python -m "$m.prefix" fit "$tag" "$snap" --shard "$i" || exit 1
  done
  python -m "$m.prefix" "$task" "$tag" "$snap" --parts "$snap" || exit 1
  cmp "$snap/$tag-weights.csv" "$p/results/$tag-weights.csv" || exit 1
  cmp "$snap/$result" "$p/results/$result" || exit 1
done
python -m "$m.prefix_readout" "$snap"
cmp "$snap/prefix.json" "$p/results/prefix.json"
```

### Repeat the 12-pair test

The [search](results/few-search.json) counts eligible pairs
purchased. Every complete game still learns from 16 synthetic
demonstrations. Check the plan and callbacks before training.
The extra two arms in the second run isolate the contribution
of shrinking the filter. Both use the 0.20.1 environment.
The checks on displayed RGB also need the neutral image
cache from the [location test](#ask-up-to-five-questions).
To repeat the original arithmetic on one candidate at a
time, add `--original` to the search command. Both versions
reproduce the same search tables.

```sh
small=$(mktemp -d)
python -m "$m.few_search" "$small"
cmp "$small/few-search.json" "$p/results/few-search.json"
cmp "$small/few-search.csv" "$p/results/few-search.csv"
for tag in few shrink; do
  module=few_game
  if [ "$tag" = shrink ]; then module=shrink; fi
  python -m "$m.$module" plan "$small" || exit 1
  python -m "$m.$module" verify "$small" || exit 1
  for f in "$tag-plan.csv" "$tag-callbacks.json"; do
    cmp "$small/$f" "$p/results/$f" || exit 1
  done
  for i in $(seq 0 19); do
    python -m "$m.$module" fit "$small" --shard "$i" || exit 1
  done
  if [ "$tag" = few ]; then
    python -m "$m.few_readout" "$small" --parts "$small" || exit 1
  else
    python -m "$m.shrink" evaluate "$small" --parts "$small" || exit 1
  fi
  for f in "$tag.csv" "$tag-weights.csv" "$tag-estimates.csv" "$tag.json"; do
    cmp "$small/$f" "$p/results/$f" || exit 1
  done
done
python -m "$m.few_display" "$small" --cache "$cache"
python -m "$m.few_display" "$small"
for f in few-display.csv few-scaled-display.csv few-display.json; do
  cmp "$small/$f" "$p/results/$f" || exit 1
done
```

### Compare the original and final teachers on the same requests

Use the 0.20.1 trainer with the original 96-render collections
and the same training seeds as in the 12-pair test. The readout
joins each original fit to its matching final fits from that
test. It reads the saved final exports and checks every raw
decision again on the same drawings and photo shapes.

```sh
matched=$(mktemp -d)
python -m "$m.combined" plan "$matched"
cmp "$matched/combined-plan.csv" "$p/results/combined-plan.csv"
for i in $(seq 0 19); do
  python -m "$m.combined" fit "$matched" --shard "$i" || exit 1
done
python -m "$m.combined_readout" "$matched" --parts "$matched"
for f in combined.csv combined-weights.csv combined.json; do
  cmp "$matched/$f" "$p/results/$f" || exit 1
done
```

### Carry over the old prediction errors

Once the new purchases are fixed, the archived correction
uses only earlier 0.20.1 weights and the new cheap estimates.
The first two commands do not need the 1,000 new game results.
The last command scores all nine changes, resampling the old
and new requests separately. All commands use the checked-in
inputs at each step.

```sh
prior=$(mktemp -d)
python -m "$m.correction" history "$prior"
cmp "$prior/correction-history.csv" "$p/results/correction-history.csv"
python -m "$m.correction" predict "$prior"
cmp "$prior/correction-forecast.json" "$p/results/correction-forecast.json"
python -m "$m.correction_readout" "$prior"
cmp "$prior/correction.json" "$p/results/correction.json"
```

### Keep the teaching method fixed across rankings

To use an earlier set of 16 pairs, supply one neutral feature
matrix per image and the RGB changes in the same order. This
example shows a single estimated map. In the experiment the
maps in the different examples can disagree.

```python
import numpy as np
from research.probes.teacher_hillclimb import pixels
from research.probes.teacher_hillclimb.generation import retaught, teaching

features = np.stack([pixels.drawing(0, i % 4, i)[1] for i in range(16)])
edits = features[:, :, :1] * [0.02, 0.07, 0.13]
estimate = retaught.ridge(features, edits)
inputs, targets, scale = teaching.demonstrate(estimate)
np.testing.assert_allclose(inputs @ estimate, targets, atol=1e-12, rtol=0)
```

The test uses exactly the original 96-render receipts.
It estimates a single filter from each selection, then
teaches it using the same adaptive fields as the finalists.
The verification step reconstructs every selected pair with
complete RGB pixels. The readout also checks against applying
the estimated filters directly. Use 0.20.1 for the 3,000 attempts.

```sh
same=$(mktemp -d)
python -m "$m.retaught" plan "$same"
cmp "$same/retaught-plan.csv" "$p/results/retaught-plan.csv"
python -m "$m.retaught" verify "$same"
cmp "$same/retaught-rgb.json" "$p/results/retaught-rgb.json"
for i in $(seq 0 19); do
  python -m "$m.retaught" fit "$same" --shard "$i" || exit 1
done
python -m "$m.retaught_readout" "$same" --parts "$same"
for f in retaught.csv retaught-weights.csv retaught-estimates.csv retaught.json; do
  cmp "$same/$f" "$p/results/$f" || exit 1
done
```

### Repeat the eight-pair test

Use 0.20.1 again. This test [fixes the proposed estimator](results/sparse-dev.json)
on 1,280 older requests. It checks 6,000 purchases on
another 1,000 requests. The records also include 1,000 exact
controls. The fit step can reuse the graded answer at eight
only after checking equality of the actual inputs, seed and
training settings. The [score](SPARSE.md) includes both
members of every such tie.

```sh
eight=$(mktemp -d)
python -m "$m.sparse" "$eight"
python -m "$m.sparse_game" plan "$eight"
python -m "$m.sparse_game" verify "$eight"
for f in sparse-dev.json sparse-plan.csv sparse-callbacks.json; do
  cmp "$eight/$f" "$p/results/$f" || exit 1
done
for i in $(seq 0 19); do
  python -m "$m.sparse_game" fit "$eight" --shard "$i" || exit 1
done
python -m "$m.sparse_readout" "$eight" --parts "$eight"
for f in sparse.csv sparse-weights.csv sparse-estimates.csv sparse.json; do
  cmp "$eight/$f" "$p/results/$f" || exit 1
done
```

### Repeat the selective review test

Use the inputs and first fits of the eight-pair study above.
The first command repeats the final development sweep. It
also checks for changed filters on 10,000 fresh requests
with ordinary and reversed match scores. This step needs
no new training. The plan replays the two live collectors
on RGB inputs. Evaluation uses the verified outcomes in
this checkout and charges only for questions actually asked.

```sh
reviews=$(mktemp -d)
python -m "$m.selective" "$reviews"
python -m "$m.selective_readout" plan "$reviews"
python -m "$m.selective_readout" evaluate "$reviews"
for f in selective-dev.json selective-risk.json selective-plan.csv selective-callbacks.json selective.json; do
  cmp "$reviews/$f" "$p/results/$f" || exit 1
done
```

### Repeat the faint tint test

Use the same checkout and environment as the eight-pair
study. The comparison reuses its exact, plain and pruned
outcomes on ordinary requests. It adds one protected fit
on each of those requests and four fits with a secondary
tint in the requested answer. The grades still concern the
primary edit. Every comparison within a request uses the
same subjects and questions. The control receives the exact
map for free.

```sh
tint=$(mktemp -d)
python -m "$m.accent" "$tint"
python -m "$m.accent_pilot" "$tint" --fit
python -m "$m.accent_game" plan "$tint"
python -m "$m.accent_game" verify "$tint"
python -m "$m.accent_view" "$tint"
for f in accent-dev.json accent-pilot.json accent-plan.csv accent-callbacks.json accent.png; do
  cmp "$tint/$f" "$p/results/$f" || exit 1
done
for i in $(seq 0 19); do
  python -m "$m.accent_game" fit "$tint" --shard "$i" || exit 1
done
python -m "$m.accent_readout" "$tint" --parts "$tint"
python -m "$m.accent_parts" "$tint"
python -m "$m.accent_parts" "$tint" --trained
for f in accent.csv accent-weights.csv accent-estimates.csv accent.json \
    accent-parts-direct.json accent-parts-game.json; do
  cmp "$tint/$f" "$p/results/$f" || exit 1
done
```

The [separate strength check](accent_parts.py) reads the
archived weights on the last call. The preceding readout
regenerates them from the fitted shards. Compare them as
well as the resulting summaries.

### Teach with only the active inputs

The [two-strength test](SUPPORT.md) keeps all eight
purchased examples and every answer. Call `support.run`
with the same start, edit, ask and seed as `accent.run`
in the [collector example](#buy-12-pairs-and-teach-on-16).
For a complete collection, `review.collection.common`
holds the weighted estimate. On **either** estimate,
`support.demonstrate(w)` returns the features and RGB
targets with inactive features disabled. Apply no
correction to the exported weights.

```python
import numpy as np
from research.probes.teacher_hillclimb.generation import support, teaching

w = np.zeros((13, 3))
w[0] = (0.06, 0.04, 0.01)
w[7] = (0.1, 0.5, 0.3)
x, target, scale = support.demonstrate(w)
assert not x[:, :, ~support.active(w)].any()
assert np.array_equal(target, teaching.demonstrate(w)[1])
assert np.allclose(x @ w, target)
```

Use the same environment as for the tinted requests.
This adds four sets of first fits, then reads the
two earlier alternatives from the committed results.

```sh
active=$(mktemp -d)
python -m "$m.support_search" "$active"
python -m "$m.support_pilot" "$active" --fit
python -m "$m.support_game" plan "$active"
python -m "$m.support_game" verify "$active"
for f in support-dev.json support-pilot.json support-plan.csv support-callbacks.json; do
  cmp "$active/$f" "$p/results/$f" || exit 1
done
for i in $(seq 0 19); do
  python -m "$m.support_game" fit "$active" --shard "$i" || exit 1
done
python -m "$m.support_readout" "$active" --parts "$active"
for f in support.csv support-weights.csv support-estimates.csv support.json; do
  cmp "$active/$f" "$p/results/$f" || exit 1
done
```

The separate [development check](support_units.py) reuses the
20 exact masked controls and fits them at five other training
scales. It keeps the original settings on the large panel.

```sh
python -m "$m.support_units" "$active" --fit
cmp "$active/support-units.json" "$p/results/support-units.json"
```

### Repeat the adaptive purchase test

This extension uses the same requests as the eight-pair
test. It adds one fit at four pairs for every request.
The plan links to the earlier six, eight and twelve when
the rule spends more. Its replay checks both the fixed
four and the adaptive choice with full RGB purchases.
The final command reads the earlier outcomes from this
checkout after the comparison above verifies them.

```sh
adaptive=$(mktemp -d)
python -m "$m.staged" "$adaptive"
python -m "$m.staged_game" plan "$adaptive"
python -m "$m.staged_game" verify "$adaptive"
for f in staged-dev.json staged-plan.csv staged-callbacks.json; do
  cmp "$adaptive/$f" "$p/results/$f" || exit 1
done
for i in $(seq 0 19); do
  python -m "$m.staged_game" fit "$adaptive" --shard "$i" || exit 1
done
python -m "$m.staged_readout" "$adaptive" --parts "$adaptive"
for f in staged.csv staged-weights.csv staged-estimates.csv staged.json; do
  cmp "$adaptive/$f" "$p/results/$f" || exit 1
done
```

### Give sixteen pairs the same improvements

The [additional comparison](SPARSE.md#can-we-preserve-a-stronger-sixteen)
uses the 1,000 requests from the eight-pair study. It
reuses the smaller purchases and the exact control.
The two extra fits per request use the same 16 paid
pairs when the menu can supply them. The forecast and
callback replay need no trainer. The fit needs the
[0.20.1 environment](#replay-the-version-comparison).

```sh
large=$(mktemp -d)
python -m "$m.sixteen" plan "$large"
python -m "$m.sixteen" verify "$large"
for f in sixteen-plan.csv sixteen-callbacks.json; do
  cmp "$large/$f" "$p/results/$f" || exit 1
done
for i in $(seq 0 19); do
  python -m "$m.sixteen" fit "$large" --shard "$i" || exit 1
done
python -m "$m.sixteen_readout" "$large" --parts "$large"
for f in sixteen.csv sixteen-weights.csv sixteen-estimates.csv sixteen.json; do
  cmp "$large/$f" "$p/results/$f" || exit 1
done
```

### Repeat the two-part forecast

This [forecast](FORECAST.md) rebuilds the two estimates on
the eight-pair receipts and scores two earlier clean fits
per edit and teaching method. It also makes a separate
prediction on the original rankings. The first two commands
only need NumPy and the study files. Recreating the eight
fits and training the fixed alternatives requires the
[0.20.1 environment](#replay-the-version-comparison). The
second run of a pair uses the first run only if the seed,
configuration, training arrays and demonstrations match.

```sh
predict=$(mktemp -d)
python -m "$m.product" plan "$predict"
python -m "$m.product" stress "$predict"
python -m "$m.product" calibrate "$predict"
for f in product-plan.csv product-stress.csv product-calibration.json; do
  cmp "$predict/$f" "$p/results/$f" || exit 1
done
for i in $(seq 0 19); do
  python -m "$m.product" fit "$predict" --shard "$i" || exit 1
done
python -m "$m.product_readout" "$predict" --parts "$predict"
for f in product.csv product-weights.csv product-estimates.csv product.json; do
  cmp "$predict/$f" "$p/results/$f" || exit 1
done
```

### Stop when both locations are clear

Use this when there are **two competing locations** and
each eligible example shows one. The collector treats a
negative answer as a vote for the other location. If a
teacher can show neither, that assumption can fail.

Pass the [same callbacks](#ask-up-to-five-questions)
for one neutral, a proposed edit and a location check.
The change is a signed RGB difference. Both are on
64 × 64 fields with the same 13 features. Keep all
targeted answers hidden until asked.

```python
from research.probes.teacher_hillclimb.generation import placement


def estimate_location(start, edit, review, seed):
    result = placement.run(start, edit, review, seed=seed)
    pairs = result.collection
    return pairs.common, pairs.renders, result.answers
```

This asks up to nine questions, only on eligible paid
pairs. If `common` is `None`, the purchase fell short.
Otherwise you can apply this map directly or [make
16 demonstrations](#teach-a-filter-on-adaptive-textures).
Pass `plan="sixteen"` to keep the larger purchase,
`plan="earlier"` for its original estimator or
`plan="eight"` to start at eight and extend only
in case of disagreement.

The [price and forecast trial](FORECAST.md#how-much-does-it-cost-to-find-two-locations)
reuses the four placement tasks on 1,000 fresh draws.
The development comparison uses votes truncated at
five, seven or nine. The new plans allow up to nine
for each purchase. For full reproduction, use the
[0.20.1 environment](#replay-the-version-comparison).
Only the two lines for the independent callback check
require the [cached photographs](#repeat-the-five-question-test).

```sh
place=$(mktemp -d)
python -m "$m.placement_search" "$place"
python -m "$m.placement_game" plan "$place"
python -m "$m.placement_game" calibrate "$place"
for f in placement-dev.json placement-plan.csv placement-calibration.json; do
  cmp "$place/$f" "$p/results/$f" || exit 1
done
python -m "$m.placement_replay" "$place" --cache "$cache"
cmp "$place/placement-callbacks.json" "$p/results/placement-callbacks.json" || exit 1
for i in $(seq 0 19); do
  python -m "$m.placement_game" fit "$place" --shard "$i" || exit 1
done
python -m "$m.placement_readout" "$place" --parts "$place"
for f in placement.csv placement-weights.csv placement-estimates.csv placement.json; do
  cmp "$place/$f" "$p/results/$f" || exit 1
done
```

### Try other calibration seeds

The [sensitivity check](FORECAST.md#did-the-choice-of-seeds-matter)
needs no trainer. It replays all 960 exact fits from the
earlier teaching study. It also verifies that scoring the
two original seeds this way reproduces each forecast.

```sh
seeds=$(mktemp -d)
python -m "$m.calibration" "$seeds"
python -m "$m.calibration_readout" "$seeds"
for f in calibration.csv calibration.json; do
  cmp "$seeds/$f" "$p/results/$f" || exit 1
done
```

Read the two rightmost fields in [the plan](results/calibration.csv)
as strings. They give one bit per earlier seed for the
product and additive error forecasts. Read them left to
right in ascending seed order within each effect. Each
seed applies to the entire group of requests for that
effect. The original predictions are counts out of two.

### Check uncertainty without simulation noise

The [sensitivity check](results/precision.json) reads only
completed results and the decisions joining the different
purchase sizes. It calculates the bootstrap distribution
for each paired difference of proportions on the 1,000
requests. For one resampled request the difference is
−1, 0 or +1, with probability given by the observed
fraction of losses, ties and wins within that cell.
Convolve these three probabilities 100 times per cell
and combine all ten cells. Read the 2.5th and 97.5th
percentiles from the cumulative probabilities.

This removes Monte Carlo variation from resampling. It
still conditions on the same two edits and image banks.
We keep the original 10,000-resample decisions. The
nonlinear mixture optimization still needs its own
resamples.

```sh
python -m "$m.precision" "$out"
cmp "$out/precision.json" "$p/results/precision.json"
```

### Measure a paired change with fewer fits

Under the same deterministic recipe, two identical training
inputs with the same seed have zero paired difference. Keep
those ties in the sample. The next commands train just the
different inputs and measure the change without reading the
full game results. The last command also checks the fitted
weights and every skipped tie against the full run.

```sh
partial=$(mktemp -d)
python -m "$m.changed" fit graded "$partial"
python -m "$m.changed" evaluate graded "$partial" --parts "$partial"
cmp "$partial/graded-changed.json" "$p/results/graded-changed.json"
python -m "$m.changed" check graded "$partial" --parts "$partial"
```

Replace `graded` with `minimum` throughout to compare 16
with 24 starts. For that second comparison the reported
replay uses the subset of full exports. These commands
cannot recover the separate success rates without results
on the ties. Small differences between inputs still require
both fits.

### Check the rounded results on both banks

The [new subject images](#check-the-prints-on-64-new-subjects)
are needed to regenerate the displayed results. In each bank the
program separately clips and rounds the neutral, target, competing
target, estimate and trained image. The public replay above
starts with the two sets of resulting per-request indicators.

```sh
for tag in recovery strength-trial; do
  python -m "$m.display_check" "$tag" "$parts" --cache "$cache" || exit 1
  cmp "$parts/$tag-display.csv" "$p/results/$tag-display.csv" || exit 1
  python -m "$m.display_check" "$tag" "$parts" || exit 1
  cmp "$parts/$tag-display.json" "$p/results/$tag-display.json" || exit 1
done
```

### Try the intermediate packed training task

The packed experiment uses the released game on 16 rows of response
coordinates per scene. The neutral features and full RGB training
differences are constructed before reduction. The reported timings
include checking the saved clean pilot in each shard. Use the same
environment as the released image game.

```sh
python -m "$m.packed" "$parts"
cmp "$parts/packed-pilot.json" "$p/results/packed-pilot.json"
for i in $(seq 0 19); do
  python -m "$m.bridge" fit "$parts" --shard "$i"
  python -m "$m.bridge" fit "$parts" --shard "$i" --supplement
done
python -m "$m.bridge" evaluate "$parts" --parts "$parts"
```

The last command reads the full-game outcomes and original CPU
measurements from `results/`. To compare timings on a different
system, time both learners on the first 20 shards each. Pass a copy
of the data with your own `timing.json` and `packed-time.json` via
`--source`. Compare the nominal outcomes for each matched draw.
The QR calculation preserves within-scene inner products. A per-scene
basis changes distances between scenes, noise draws and the input
geometry seen by the trainer. Identical weights are not expected.

## When were the decisions made?

The [protocol](PROTOCOL.md) grew in stages. These revisions identify
the choices in the Git history. The ranking comparison began while
the first full fits were running, before scoring them. The separate
160 requests came after the first breadth result. The retrospective
forecast check came after all eight original effects were known.

| Comparison | Decision records |
| --- | --- |
| Original 240 full RGB requests | [Breadth comparison](https://github.com/HyperGAN/particle-sliders/commit/d0acb080343d29f4db587eeba129b3e67efb50c7), [rank choices](https://github.com/HyperGAN/particle-sliders/commit/7febde14fdfd0f3fcb25fb0f131ae1602a6f7112), [matched ablation](https://github.com/HyperGAN/particle-sliders/commit/46d2e62af1cbe8309f0f33a7162313b6b78c59c0) |
| Cheaper direct fits | [Fixed cut](https://github.com/HyperGAN/particle-sliders/commit/a45a925a891cdbdb2a599dbf9dccd38ae26f1c2a), [variable cut](https://github.com/HyperGAN/particle-sliders/commit/993584b8b477054afe213bc2f52806f3b44edfee), [paired fits](https://github.com/HyperGAN/particle-sliders/commit/3a66f405f79ba873a8926cd98fc08493a90d9ad1) |
| Accuracy of the surrogate | [Effect size](https://github.com/HyperGAN/particle-sliders/commit/9fe33d08874cbfdeb7086e1c42d70aabafd53488), [compact game](https://github.com/HyperGAN/particle-sliders/commit/f5fdf4d225b75d5d8759d9368557ee8fb9360e5a), [later retrospective analysis](https://github.com/HyperGAN/particle-sliders/commit/fdf54ae8f332e979406a13c6e481b58b74129a90) |
| Fresh 160 full RGB requests | [Common edit](https://github.com/HyperGAN/particle-sliders/commit/3af472c08d2194f46fdaba79920507f242abb381), [ten retries](https://github.com/HyperGAN/particle-sliders/commit/7cb09c0f01ebef302fd4575b31f8e1752c71c1cb), [price comparison](https://github.com/HyperGAN/particle-sliders/commit/47c489c98a3faf9152335345b6cd87ae84b16b5c) |
| Same-cost comparison | [Two-by-two test](https://github.com/HyperGAN/particle-sliders/commit/ee45ce8e64d7f7f8f431d8c1c9fdf537c73a8569), [ordered teacher lists and costs](https://github.com/HyperGAN/particle-sliders/commit/4f67dd1b6da75bf5fa446399fd3d5b767c4a6726) |
| Anima examples | [Selection](https://github.com/HyperGAN/particle-sliders/commit/4b3037eb4daccb3eb43fadb573c9a3ca0d78fbb6), [full-menu audit](https://github.com/HyperGAN/particle-sliders/commit/9fb14a48247b33c0bf7c9f3cabfc46757d274ea1), [review budget](https://github.com/HyperGAN/particle-sliders/commit/8a80e87e743e51a919e456310fb9e4e1b0b24188) |
| SD-Turbo photographs | [Scene panels](https://github.com/HyperGAN/particle-sliders/commit/e67414961be21e359cf975678c9a18b048ecd317), [prompt triples](https://github.com/HyperGAN/particle-sliders/commit/df8ecd76cef1eb1b020780fbb53b09f05eecf01c), [training budget](https://github.com/HyperGAN/particle-sliders/commit/7f7edcf5d5b96b68d0d65a2174e5dc73700596dd), [new targets](https://github.com/HyperGAN/particle-sliders/commit/67157df7645880d747f43a597d909dd78800701e) |
| Additional prompts | [Drawing comparison](https://github.com/HyperGAN/particle-sliders/commit/5178422443f44f4515fbfdec67481a054da72129), [eye detail](https://github.com/HyperGAN/particle-sliders/commit/6d927405a067e94b92805d55df4af6d8db6fa52a) |
| Paired inspection on prints | [First inspection](https://github.com/HyperGAN/particle-sliders/commit/8e566fddb9476bcdc5ebbf17e5998ac463dc865a), [follow-up design](https://github.com/HyperGAN/particle-sliders/commit/46c54097130f8696a2e4d08f780b220a0a1efffb), [frozen inspection rule](https://github.com/HyperGAN/particle-sliders/commit/2323f86763d1c32e69d03afa7ff5b700d796b47b) |
| Alternative inspection order | [Protected decisions](https://github.com/HyperGAN/particle-sliders/commit/f4b5e55ad2177bba0680f2295c3cd5c52d1b6bd9), [why try a different order](https://github.com/HyperGAN/particle-sliders/commit/c2807a312af80a2a089afab4b32bca2630c750e1), [choices before reference](https://github.com/HyperGAN/particle-sliders/commit/4f554caf11dc9491e20b231ced0cac7b17ee213f) |
| ParticleGAN 0.20.1 | [Matched release plan](https://github.com/HyperGAN/particle-sliders/commit/971873370889ab754ebbe4636b002026532e3e73) |
| Stronger targets | [Proposed strength](https://github.com/HyperGAN/particle-sliders/commit/13ba3aaaab9751856a99a4278b48496a86bd84de), [pre-training forecasts](https://github.com/HyperGAN/particle-sliders/commit/7131e13903c04c25a1029c400502e7289782af78) |
| Additional tests on the new panel | [Geometric transfer](https://github.com/HyperGAN/particle-sliders/commit/032299af6e242f69d586e735eeb691616346d5ce), [40 purchase decisions](https://github.com/HyperGAN/particle-sliders/commit/5000c51dd8a4e4e679a48abce3a7e34eed5dd565) |
| Neutral textures | [Texture choices](https://github.com/HyperGAN/particle-sliders/commit/668d3ab6edd6863848d1cd8b3d850b9ab3374446), [paired comparison](https://github.com/HyperGAN/particle-sliders/commit/43e96eb17ca602f8c903c8c450afc93de18ff66b) |
| Does the search help? | [Starting field control](https://github.com/HyperGAN/particle-sliders/commit/eea093b8cfa9eb4d9d8e422cbcd4f1d4b8534df9) |
| Transfer of the fast forecast | [Pre-training predictions on the first bank](https://github.com/HyperGAN/particle-sliders/commit/76013cec9225389d1d2f9df6a3959093a7386727) |
| Shorter collection | [Development rule](https://github.com/HyperGAN/particle-sliders/commit/389fb961569a2e071cdac5f7b52e95e4b3df6034), [24-start minimum](https://github.com/HyperGAN/particle-sliders/commit/38664ed8bf0e027a6093a6ffa7e943a4e55c5767), [fresh test and thresholds](https://github.com/HyperGAN/particle-sliders/commit/2faec1f2ad07e0bd63ce70c05aec0c859f2a7f08), [3,200 frozen trials](https://github.com/HyperGAN/particle-sliders/commit/708fb946334562995b3b6f448f45ac8871f9283f) |
| Fresh tint evaluation | [Initial screen](https://github.com/HyperGAN/particle-sliders/commit/59a5d9733010efa28e3e48062a703731631b23b5), [new captions and criteria](https://github.com/HyperGAN/particle-sliders/commit/691b6664cd660a1c8e6a8725c35bc24f50d9c69a) |
| Capped tint comparison | [Budget choice](https://github.com/HyperGAN/particle-sliders/commit/b12e95fbeb4484f8508b1d61258dea4aa25752ad), [training plan](https://github.com/HyperGAN/particle-sliders/commit/4ca47058688b49269c0787aef63841e0e4ee92fe) |
| Sampling before the 320 | [Two looks](https://github.com/HyperGAN/particle-sliders/commit/ba383ab7e003d536d603f2f1098c67de7df3fc7d), [bound remaining changes](https://github.com/HyperGAN/particle-sliders/commit/a12bc5d986d485a4cff48903261ac580d103e114) |
| Archived Moonprint pairs | [Fixed comparison](https://github.com/HyperGAN/particle-sliders/commit/66dfc8298abb15e045ddc73eec8b5cd460645308), [scene positions](https://github.com/HyperGAN/particle-sliders/commit/d099284976d62f9906229f49f75d9967f074c108) |
| Print teaching on color charts | [Decision and controls](https://github.com/HyperGAN/particle-sliders/commit/218223f23baedd2892a82a3531b67e1a7dda9a1c) |
| Teach estimates from positives to the game | [Matched charts and seeds](https://github.com/HyperGAN/particle-sliders/commit/99fcc0169e256b6c70716a590d6ed4f16a1183d9) |
| Balance the two color directions | [Grayscale calibration](https://github.com/HyperGAN/particle-sliders/commit/9faac42cb16fde5c32d16d84374a8942408f0afe), [fresh tint seeds](https://github.com/HyperGAN/particle-sliders/commit/1497fcabf782d28a3ab130402dbaba85e48750fe) |
| Predict four rules from 40 texture fits | [Pilot selection and two-part bootstrap](https://github.com/HyperGAN/particle-sliders/commit/0b163dd5a2fc689a3801a842e4e44d25a44b34f7) |
| Same hue on the wrong region | [Four new edits](https://github.com/HyperGAN/particle-sliders/commit/7e136bf90595ae342fc760a68d76a5eb972cb4be), [1,120 planned trials](https://github.com/HyperGAN/particle-sliders/commit/c17023b2f5b6990f3c5f67b2088e06abf08aa5fe) |
| Limit the review budget | [Five questions](https://github.com/HyperGAN/particle-sliders/commit/15574ff110de5b19e1a7b4b12aa42de5fe091c81), [development result](https://github.com/HyperGAN/particle-sliders/commit/7d9ab00fdb2362b61c8eb370e3be9160bef46798), [preserve a minority](https://github.com/HyperGAN/particle-sliders/commit/ed5e7099db1a38aa6b7c2a74fac8d4c1ac574ebb), [1,600 planned trials](https://github.com/HyperGAN/particle-sliders/commit/0c647ceb9bc08bb149f652d15fe29e77df161657) |
| Adaptive demonstrations | [Units](https://github.com/HyperGAN/particle-sliders/commit/51979b41ef6e0f8561305dfa46f6197b843a6268), [new tests](https://github.com/HyperGAN/particle-sliders/commit/930a250ed0ff9bbe2a3962a4d9b897af5e7c872b), [forecasts](https://github.com/HyperGAN/particle-sliders/commit/b50212f7362dd86837d5405e7010f3d0b91bc1b9), [relative error](https://github.com/HyperGAN/particle-sliders/commit/7701ce15a8ae4a5e89e7e288fe267490f7dcd573), [choice](https://github.com/HyperGAN/particle-sliders/commit/74e8fdbe75db89030ddb27b480a9e570344d1518), [3,040 attempts](https://github.com/HyperGAN/particle-sliders/commit/05c8a242e16ca6ccf02dc68660a8a1afbcf8ae50), [length forecast](https://github.com/HyperGAN/particle-sliders/commit/8554431d42c2a781d2a12e712442ae099ff43c9b) |
| Inspect individual fits | [Cost and coverage rules](https://github.com/HyperGAN/particle-sliders/commit/cbed3af26fb5d3a4084fecf7793a9e39c84abe1c), [saved inspection plans](https://github.com/HyperGAN/particle-sliders/commit/031fc5452612943f95125428f2915ed87bb74be3) |
| Strength at two prices | [Search rule](https://github.com/HyperGAN/particle-sliders/commit/c6179ea9793c31be8f5808163420667ffec30212), [choice](https://github.com/HyperGAN/particle-sliders/commit/319eefbc558f18060de8b010587ec92446855148), [decision rules](https://github.com/HyperGAN/particle-sliders/commit/8a2cfe5038a7053b7ecb334a51f3d2e6added572), [application without training](https://github.com/HyperGAN/particle-sliders/commit/768aff6dc1855e332de285acf97857cecf9fb86d) |
| Targeted grades | [Cost and quality decisions](https://github.com/HyperGAN/particle-sliders/commit/7e8d391794bea2989ad13d7229f0931b5805a3b6), [development choice](https://github.com/HyperGAN/particle-sliders/commit/e6ab7bb09f721b57b14e9fe0a8b61afe67197f66), [960 games](https://github.com/HyperGAN/particle-sliders/commit/739bf2648e7e17120194b2f9f7061675789ca78f) |
| Fresh print collections | [256 descriptions and test](https://github.com/HyperGAN/particle-sliders/commit/79b773bcee75aa8f69f08685b35282d437ac1d4d), [chosen estimator](https://github.com/HyperGAN/particle-sliders/commit/3486832e3e0c578ea26b26abb426a558c6e7645e) |
| Additional checks | [Both strengths](https://github.com/HyperGAN/particle-sliders/commit/c4f01ab0883d954e3a337c7dcd373dd5a7cad5cc), [8-bit displays](https://github.com/HyperGAN/particle-sliders/commit/520c6c783240e5b2c2bad615d46f44f7eaa0a072), [scaling a fit](https://github.com/HyperGAN/particle-sliders/commit/75b3e3f562e3848dae2bf75d8f933f53accc84d7), [length alone](https://github.com/HyperGAN/particle-sliders/commit/4c3c84d046da2d2aed1b59ce895a12bf61db3b84), [960 matching controls](https://github.com/HyperGAN/particle-sliders/commit/b254f272fd542949c5af727e4f645adff0c37b4f) |
| Reconsider disputed choices | [Extra votes](https://github.com/HyperGAN/particle-sliders/commit/b5d821b2e45529d97ac81dff2d3f44edfa1ed68f), [320 alternative fits](https://github.com/HyperGAN/particle-sliders/commit/80fbf79571f0290f2ae6035a2d958237bc44b40e) |
| Vary every inspected print subject | [64 new descriptions and a fixed comparison](https://github.com/HyperGAN/particle-sliders/commit/2d430a3b7049d07c2092bb73b3f0deb2a8b20fcc) |
| Strength on the original tasks | [Transfer check](https://github.com/HyperGAN/particle-sliders/commit/1da6333babcd501995abe9bc0fdc7d8d6631bb9c), [400 matched attempts](https://github.com/HyperGAN/particle-sliders/commit/3f6ed5b147e3c7c3f47cc2fc26f162cb1554427f) |
| Use only colors from approved images | [New comparison](https://github.com/HyperGAN/particle-sliders/commit/7346fea94b1ffe71fb83f8765cb4845ab2e3995f), [locked colors](https://github.com/HyperGAN/particle-sliders/commit/2582f1f96c2429b5e76d5697b426a47c900fdc35) |
| Positive images alone | [Two smaller budgets](https://github.com/HyperGAN/particle-sliders/commit/d8f759968897bdf48b3aed4bdf253a077c12fc24) |
| Stop a print collection early | [Development search](https://github.com/HyperGAN/particle-sliders/commit/ef40fc910852c05a7def31566d042a79b3ec9eb4) |
| When to stop asking | [Answer limits](https://github.com/HyperGAN/particle-sliders/commit/4c5664c192df634e66e212df9987939616c4cf7f), [Question order](https://github.com/HyperGAN/particle-sliders/commit/2970d6898e26c2b71ff96ff345f46b8ef6a77696) |
| When to stop buying | [Minimum purchase](https://github.com/HyperGAN/particle-sliders/commit/7944e36020e4885c9cd9d526a56cf04bf2f80d7f), [Both prices](https://github.com/HyperGAN/particle-sliders/commit/ba1569df6f3da3ce91ad9129f2e52318dbfb76ce), [Forecast correction](https://github.com/HyperGAN/particle-sliders/commit/748c22ab2d7dfef811066a883e3fc79f53a5317e) |
| Reuse identical fits | [Matching rules](https://github.com/HyperGAN/particle-sliders/commit/2cd64f76ef760082717433cac5f5faa6bce44280), [Audit of fewer questions](https://github.com/HyperGAN/particle-sliders/commit/1f9e3ba515256f00bbd7713836fc6038a67757ae), [Audit of fewer purchases](https://github.com/HyperGAN/particle-sliders/commit/efadf3a819d6dc18c0f7c7d5580eb15d3a5434b9) |
| Early snapshots | [Decision](https://github.com/HyperGAN/particle-sliders/commit/0b2ee115b0b504315d662cf7d25bb165123f6381), [Frozen prediction rule](https://github.com/HyperGAN/particle-sliders/commit/187f790973805e82c191c3204b4c9215340af9eb), [All 1,440 predictions](https://github.com/HyperGAN/particle-sliders/commit/7635914c0262189bb1d4d1a6670fb40feed66d45) |
| Twelve paid pairs | [Price decision](https://github.com/HyperGAN/particle-sliders/commit/8cd17fce493a04599af36e1b1d4642e0acf89d55), [Development search](https://github.com/HyperGAN/particle-sliders/commit/1429d5583305f0e6577317a80ca18c2ccd44a81b), [First 4,200 attempts](https://github.com/HyperGAN/particle-sliders/commit/35ccb001cd1ee6adc9d0998e62214194c18ab410) |
| Shrinkage at two prices | [Matched test](https://github.com/HyperGAN/particle-sliders/commit/d39ecd0cdf74ec6122e3410cac0f9734b8c312bc), [Two more controls](https://github.com/HyperGAN/particle-sliders/commit/36a60d4a7a9e34f121b44672c71b200563fd2ea7) |
| Whole collection change | [Design](https://github.com/HyperGAN/particle-sliders/commit/7f04d5e1d80232d5bf406b650da0581bd3d546bd), [4,000 matches](https://github.com/HyperGAN/particle-sliders/commit/86ec9d961de0ee248f310885d3ef5ee5584aecf1), [Historical check](https://github.com/HyperGAN/particle-sliders/commit/34ff93b4dec266a0a206d5973624ec224974da48) |
| Keep teaching fixed | [Isolate selection](https://github.com/HyperGAN/particle-sliders/commit/3e58b3f14e6edb609d0af2c2251cc86d0f522f3a), [Three earlier rankings](https://github.com/HyperGAN/particle-sliders/commit/547bdf855a569928fd61e7a4ca630035b300dc02) |
| One grade or more | [Location questions](https://github.com/HyperGAN/particle-sliders/commit/3fa143eb4bb27886db61ff4e84fca829d970e5be), [Adaptive examples](https://github.com/HyperGAN/particle-sliders/commit/24de7c3539f3e3141e6338b43a7677acdf614262), [Visual alternative](https://github.com/HyperGAN/particle-sliders/commit/190ee140acde6b93644167f5be835a0ef9faeee2), [Randomized previews](https://github.com/HyperGAN/particle-sliders/commit/2c7518c84809735cc99ca0e1d0883e2ac7f73d2f) |
| Print shades | [New shades](https://github.com/HyperGAN/particle-sliders/commit/5168f2ac54fc02df0681b17607e6dea47074acc5), [Eight requests](https://github.com/HyperGAN/particle-sliders/commit/70d3cdf846ff6c4322fef107d1623668d7cd3a5b), [Update count](https://github.com/HyperGAN/particle-sliders/commit/ad76062466ac6528a5c405fada330144914056cd), [Matched 128 steps](https://github.com/HyperGAN/particle-sliders/commit/cb53678b6120848741988f843691f14b0897932a) |
| Ink and paper | [Colors and controls](https://github.com/HyperGAN/particle-sliders/commit/a3264d3ffbe6d77348a9866767730110fda09c34), [Brightness adjustment](https://github.com/HyperGAN/particle-sliders/commit/4e8bb99511d8074471fb29d645bb80bb099740cf), [New gray chart](https://github.com/HyperGAN/particle-sliders/commit/35df2a8b12cc57194647991c1fe1b8f44b2a0e86), [Additional colors](https://github.com/HyperGAN/particle-sliders/commit/4186c714725afed63a0eeb9be9f833a7c83fab63) |
| Eight paid pairs | [Weak features](https://github.com/HyperGAN/particle-sliders/commit/bcb83a06510d44da6167d00094b8edc538d603d6), [Seven choices](https://github.com/HyperGAN/particle-sliders/commit/7e7e20bae19068ecf2b812acbc60322400afdc1f), [Early stopping](https://github.com/HyperGAN/particle-sliders/commit/6b7d7649aa0c4f81b3044a93f6354acfd70287b5), [Adaptive prices](https://github.com/HyperGAN/particle-sliders/commit/eed54112fca22e9c6190fd540b3269b6faab95d5) |
| Stronger comparisons | [Sixteen with both estimators](https://github.com/HyperGAN/particle-sliders/commit/d6969b153e4612279c110761cb4ac1df81b913b8), [2,000 controls](https://github.com/HyperGAN/particle-sliders/commit/6f48b800405daad534c06a84f5fe5d7d5e7b4959) |
| Pen drawings | [Development and final test](https://github.com/HyperGAN/particle-sliders/commit/fe9cd3e8151e966ca52f5563d5baf3ab11151c9f), [First collection](https://github.com/HyperGAN/particle-sliders/commit/463467db4f9c2451f25e33ef459d86600c6efd29), [Selected method](https://github.com/HyperGAN/particle-sliders/commit/81e6e25a07ffb0f74b10ba2d2fa202493b55f500), [Second collection](https://github.com/HyperGAN/particle-sliders/commit/47f1c4eb9fbdcab480df33b6c253fb5f29d71cbd) |
| Forecasting a teaching gain | [Prediction rule](https://github.com/HyperGAN/particle-sliders/commit/64279f8de72a301b73c8b5d8ee56d2595ea4ac98), [Eight-pair forecasts](https://github.com/HyperGAN/particle-sliders/commit/319e3dbca33a2085ce4ed73c2bc3cdc25f0152d7), [Four locations](https://github.com/HyperGAN/particle-sliders/commit/58e4fb168e6a42093778ecd96b46ea50cecffee5), [Placement forecasts](https://github.com/HyperGAN/particle-sliders/commit/ddc4c1d47e17eceb4fba2771a92e9a6c413c4d1e) |
| Sepia correction | [Color adjustment](https://github.com/HyperGAN/particle-sliders/commit/2ee1532f25d3b26c5e8bf96c2723a0468ae1bff7), [Search on older collections](https://github.com/HyperGAN/particle-sliders/commit/5476ca47245efe9745c74e11be72a2d4df25dad5), [New renders](https://github.com/HyperGAN/particle-sliders/commit/da42cc79b0efb55477fe02d645c0f051f098b6e4), [Forecasts](https://github.com/HyperGAN/particle-sliders/commit/50887a127c1e2963deba44053709c69b2f3d5f24) |
| Identify a single print | [Decision](https://github.com/HyperGAN/particle-sliders/commit/ca4115584e20ad5084020de29e1b99188ac08a12), [Four positives per shade](https://github.com/HyperGAN/particle-sliders/commit/43cb5d1d51ec67c8c9c9cc930a431eac4c82346d), [Blinded pictures](https://github.com/HyperGAN/particle-sliders/commit/486a3f4445457822106361480dd5dbba08e7f8e7) |
| Selective questions | [Skip some grades](https://github.com/HyperGAN/particle-sliders/commit/b803241f9a06a8b9c3a46e30f402aee2a8654680), [Frozen choices and new risk check](https://github.com/HyperGAN/particle-sliders/commit/d6a4f150c20230c339b9b93b4864382e38e709d6) |
| Faint tints | [Test a second instruction](https://github.com/HyperGAN/particle-sliders/commit/92b07d480718e5909426f540895af59acb208ff7), [Development choices](https://github.com/HyperGAN/particle-sliders/commit/f17f7ccd8c3032feb89f963fb684bc57662d7800), [Matched requests](https://github.com/HyperGAN/particle-sliders/commit/98c3c4068034b8419b4053649568da088d39fcec), [Extra omission analysis](https://github.com/HyperGAN/particle-sliders/commit/7f75be88a384f3d91be983e0fbe86c45057326d6) |
| Calibration sensitivity | [Check all earlier clean fits](https://github.com/HyperGAN/particle-sliders/commit/7d70ca2134113d02acd87d51dd099a42ac8e745a), [Predictions and edit breakdown](https://github.com/HyperGAN/particle-sliders/commit/b362ec31eef678404ef9d67c2c9344458c580310) |
| Separate strengths | [Two coefficients](https://github.com/HyperGAN/particle-sliders/commit/ad830fc1cd8c2616f985d23daaf1d639f53ba0a3), [Direct check](https://github.com/HyperGAN/particle-sliders/commit/a69875eb6b48e66e02c0eacfe4751266a8632759) |
| Inactive inputs | [Matched test](https://github.com/HyperGAN/particle-sliders/commit/e091c7b354decb40e473c5c3789e68990cabee17), [Direction search](https://github.com/HyperGAN/particle-sliders/commit/ca160a253a134862475f1618896e6a6d4ba97f06), [Pilot](https://github.com/HyperGAN/particle-sliders/commit/6dea29ccf239bd341682f087ee22f53223b7dcc3), [Frozen forecasts](https://github.com/HyperGAN/particle-sliders/commit/c00b88ae30c4529ef8fb03bebcc3777caf52c4cb), [Both strengths](https://github.com/HyperGAN/particle-sliders/commit/2dfff9317fc9f3a01313cdfd0bec78dfc1f817a6) |
| Units after masking | [Development check](https://github.com/HyperGAN/particle-sliders/commit/5808c86edb809870ed5a22c68b0f80038320d88d), [Alternate lengths](https://github.com/HyperGAN/particle-sliders/commit/6c538973585bb7f900a322f70e7499bfe879459a) |
| At most 24 renders | [Matched price test](https://github.com/HyperGAN/particle-sliders/commit/e936721ac54d723839c595970a86c26c1e96bbca), [Prompt draws](https://github.com/HyperGAN/particle-sliders/commit/f8325ab6b91582cb625488dc4c377722112a4cec), [Development results](https://github.com/HyperGAN/particle-sliders/commit/d88777e02b94f08c9666ba7b24254ad9c60a403e), [Frozen forecasts](https://github.com/HyperGAN/particle-sliders/commit/37312b3616d394ec8468a1c3f391acd8b54d34fe), [Matched results](https://github.com/HyperGAN/particle-sliders/commit/33ce2c4b3419bc638aa456f972c3c3f609eb737c) |
| Frozen feature transfer | [Registered comparison](https://github.com/HyperGAN/particle-sliders/commit/3834368d62cccc3398747c5f5c7eb79250a86618), [Training loop](https://github.com/HyperGAN/particle-sliders/commit/0ee541fde9272525d762d9d5f1dd33c2c40770d1), [Visual check](https://github.com/HyperGAN/particle-sliders/commit/aa58aaf1e8cb5cac438dc6d8177b4e2c45e2ec79), [Primary result](https://github.com/HyperGAN/particle-sliders/commit/2fee30ada226be77605bb902764e7ea3f01fb294), [Visual result](https://github.com/HyperGAN/particle-sliders/commit/68081bba759eb2fc1d092dbf7cfc0f8504b728db) |
| Same-subject grayscale | [Control plan](https://github.com/HyperGAN/particle-sliders/commit/8a831fc9d0a13296cb9262304593f1dd3ec1060d), [Matched training](https://github.com/HyperGAN/particle-sliders/commit/3f28baa3e58ac4a8fa174ed27ea74fbf78bd22da), [Both fits](https://github.com/HyperGAN/particle-sliders/commit/dd553ba3fb7259c57ec46dc1dccc33eb207388b4) |

## Repeat the local generator experiment

Use a separate environment for diffusion inference. The study used
PyTorch 2.13.0 CPU, [Diffusers at 7db8167](https://github.com/huggingface/diffusers/tree/7db8167bea15e9ee2db2dc23d0436ddfa6f719a8),
Transformers 5.27, Safetensors 0.8.0 and NumPy 2.5.5. Set `turbo` to
that environment's Python executable and `model` to a local copy of
[SD-Turbo at c6e32bc](https://huggingface.co/stabilityai/sd-turbo/tree/c6e32bc7d06218c06c7b893ff91f82ddf487e1e5).
[The manifest](model.json) pins the twelve files used. Keep the private
cache outside the checkout. Run the other commands with the packaged
training environment. All commands expect single-threaded CPU settings.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cache=$(mktemp -d)
work=$(mktemp -d)
"$turbo" -m "$m.render" "$model" "$cache" dev --effects off silver sepia cyan
"$turbo" -m "$m.render" "$model" "$cache" cal
python -m "$m.prints" dev "$work" --cache "$cache"
python -m "$m.standards" reference "$work" --cache "$cache"
python -m "$m.standards" pilot "$work" --cache "$cache"
for fold in first second; do
  "$turbo" -m "$m.render" "$model" "$cache" "$fold" --effects off silver sepia cyan
done
"$turbo" -m "$m.prints" extra "$work" --cache "$cache" --model "$model"
"$turbo" -m "$m.render" "$model" "$cache" test
"$turbo" -m "$m.ink" render "$work" --cache "$cache" --model "$model"
python -m "$m.prints" extract "$work" --cache "$cache"
python -m "$m.prints" select "$work" --source "$work"
python -m "$m.ink" select "$work" --cache "$cache"
python -m "$m.rescue_ink" select "$work"
"$turbo" -m "$m.iris" render "$work" --cache "$cache" --model "$model"
python -m "$m.iris" select "$work" --cache "$cache"
```

For collection, use 384 px, the same initial noise across variants of
a scene and one denoising step. The 24 calibration and 64 held-out OFFs
are at 512 px. The candidate pool uses 304 development images, 1,093
confirmation images for the photographic styles and an additional 176
ink edits, for **1,661 unique renders** including both evaluation folds.
A separate portrait test adds **384 renders**. It has its own
[scripted subjects and crops](portrait.py), paired seeds and ratings.
The [fresh tint comparison](#repeat-the-fresh-print-test) adds
640 collection and 64 test images. A [final inspection](#check-the-prints-on-64-new-subjects)
adds 64 more test images. The total is 2,813 distinct renders
plus the excluded setup checks.
This is the cost of observing multiple alternative schedules. Each
policy's comparison charges its own neutrals and only its purchased
edits. A rejected or visually deficient image still costs one render.

Before repeating the fits, check the new source receipts, locks,
measurements and ordered choices against the originals. A changed
render is a new experiment. The following replay compares with the
published decisions. It uses `$work` for new outputs and the committed
results for verified inputs. Identical ordered teachers with the same
target and training seed reuse one computation.

```sh
for i in $(seq 0 5); do
  python -m "$m.decoder" fit "$work" --cache "$cache" --shard "$i"
done
python -m "$m.decoder" combine "$work"
cmp "$work/color-parameters.csv" "$p/results/color-parameters.csv"
for i in $(seq 0 5); do
  python -m "$m.readout" measure "$work" --cache "$cache" --shard "$i"
done
python -m "$m.readout" evaluate "$work" --parts "$work"
"$turbo" -m "$m.readout" fuse "$work" --cache "$cache" --model "$model"
python -m "$m.output_votes" prepare "$work" --cache "$cache"
# Separate follow-up on the same images with 16 paired inspections
python -m "$m.review_fit" fit "$work" --cache "$cache"
cmp "$work/review-parameters.csv" "$p/results/review-parameters.csv"
python -m "$m.review_fit" measure "$work" --cache "$cache"
cmp "$work/review-test.json" "$p/results/review-test.json"
cmp "$work/review-visible.csv" "$p/results/review-visible.csv"
python -m "$m.review_fit" evaluate "$work"
```

### Repeat the fresh print test

First replay the [four-collection screen](marginal.py) with the
original cache. For the fresh images use a new working directory
for scores so that the two sets of display measurements stay
separate. Use the same 0.20.0 game environment as the other prints.
The `confirm_readout` steps reuse the committed weights after
checking they match the new run.

```sh
python -m "$m.marginal" measure "$work" --cache "$cache"
cmp "$work/marginal-test.json" "$p/results/marginal-test.json"
python -m "$m.marginal" evaluate "$work" --measurement "$work/marginal-test.json"
python -m "$m.discount" measure "$work" --cache "$cache"
cmp "$work/discount-test.json" "$p/results/discount-test.json"
python -m "$m.discount" evaluate "$work" --measurement "$work/discount-test.json"

fresh=$(mktemp -d)
"$turbo" -m "$m.render" "$model" "$cache" confirmation --effects off sepia cyan
"$turbo" -m "$m.render" "$model" "$cache" heldout
python -m "$m.textures" "$fresh" --extract "$cache"
cmp "$fresh/texture-development.json" "$p/results/texture-development.json"
python -m "$m.texture_forecast" predict "$fresh" --cache "$cache"
cmp "$fresh/texture-predictions.json" "$p/results/texture-predictions.json"
python -m "$m.geometry" "$fresh" --extract "$cache"
cmp "$fresh/geometry-banks.json" "$p/results/geometry-banks.json"
python -m "$m.confirm" extract "$fresh" --cache "$cache"
python -m "$m.confirm" select "$fresh" --source "$fresh"
cmp "$fresh/confirm-choices.json" "$p/results/confirm-choices.json"
for i in $(seq 0 7); do
  python -m "$m.confirm" fit "$fresh" --cache "$cache" --shard "$i"
done
python -m "$m.confirm" combine "$fresh" --parts "$fresh"
cmp "$fresh/confirm-parameters.csv" "$p/results/confirm-parameters.csv"
for i in $(seq 0 7); do
  python -m "$m.confirm_readout" measure "$fresh" --cache "$cache" --shard "$i"
done
python -m "$m.confirm_readout" evaluate "$fresh" --parts "$fresh"
"$turbo" -m "$m.confirm_readout" fuse "$fresh" --cache "$cache" --model "$model"
python -m "$m.confirm_readout" prepare "$fresh" --cache "$cache"
```

### Repeat the color chart comparison

Use the same cache and training environment as for the fresh
prints. This adds 144 paired training attempts. Each complete
case reuses a map estimated on the original subjects. The
training command recomputes each estimate independently before
using it. The comparison includes 64 previous results, comprising
48 game attempts and 16 direct applications of the fitted maps.

```sh
charts=$(mktemp -d)
for i in $(seq 0 7); do
  python -m "$m.charts" fit "$charts" --cache "$cache" --shard "$i"
done
python -m "$m.charts" combine "$charts" --parts "$charts"
cmp "$charts/charts-parameters.csv" "$p/results/charts-parameters.csv"
for i in $(seq 0 7); do
  python -m "$m.chart_readout" measure "$charts" --cache "$cache" --shard "$i"
done
python -m "$m.chart_readout" evaluate "$charts" --parts "$charts"
"$turbo" -m "$m.chart_readout" fuse "$charts" --cache "$cache" --model "$model"
python -m "$m.chart_readout" prepare "$charts" --cache "$cache"
```

### Repeat the direct estimate

Use the images already in the same cache. The replay checks
every image against the original manifest, including the neutrals
used in the control. Only the measured positives bought by the
current schedule enter a positive estimate. The direct results
and those of the earlier game and ridge comparators are scored
on the same test inputs.

```sh
direct=$(mktemp -d)
python -m "$m.positive" extract "$direct" --cache "$cache" --dev
cmp "$direct/positive-dev-bands.json" "$p/results/positive-dev-bands.json"
python -m "$m.positive_readout" dev-images "$direct" --cache "$cache"
cmp "$direct/positive-dev-measurements.json" "$p/results/positive-dev-measurements.json"
python -m "$m.positive" extract "$direct" --cache "$cache"
cmp "$direct/positive-bands.json" "$p/results/positive-bands.json"
python -m "$m.positive" estimate "$direct"
cmp "$direct/positive-parameters.csv" "$p/results/positive-parameters.csv"
for i in $(seq 0 7); do
  python -m "$m.positive_readout" measure "$direct" --cache "$cache" --shard "$i"
done
python -m "$m.positive_readout" evaluate "$direct" --parts "$direct"
"$turbo" -m "$m.positive_readout" fuse "$direct" --cache "$cache" --model "$model"
python -m "$m.positive_readout" prepare "$direct" --cache "$cache"
```

### Train a game on the positive estimates

The game fits use the public measurements, 16 fixed charts and
the 0.20.0 print environment. Measurement, folding and review
also require the local image cache. Each shard has four methods
and three training seeds. Reuse the earlier chart and paired
filters for comparisons.

```sh
distill=$(mktemp -d)
for i in $(seq 0 7); do
  python -m "$m.positive_game" fit "$distill" --shard "$i" || exit 1
done
python -m "$m.positive_game" combine "$distill" --parts "$distill"
cmp "$distill/distill-parameters.csv" "$p/results/distill-parameters.csv"
for i in $(seq 0 7); do
  python -m "$m.distill_readout" measure "$distill" --cache "$cache" --shard "$i"
done
python -m "$m.distill_readout" evaluate "$distill" --parts "$distill"
"$turbo" -m "$m.distill_readout" fuse "$distill" --cache "$cache" --model "$model"
python -m "$m.distill_readout" prepare "$distill" --cache "$cache"
```

### Teach the same maps on balanced swatches

Use the same 0.20.0 print setup. The first step fits 39 games on
untinted charts, using the existing 24-image calibration summary to
pick one strength. The second uses the three selected silver filters
to forecast new colors. The new 144 paired fits cover the original
and balanced charts on a separate seed range. Only the last
measurement loop needs the private held-out images.

```sh
swatches=$(mktemp -d)
python -m "$m.equalize" pilot "$swatches"
cmp "$swatches/equalize-pilot.json" "$p/results/equalize-pilot.json"
python -m "$m.equalize" select "$swatches"
cmp "$swatches/equalize-lock.json" "$p/results/equalize-lock.json"
python -m "$m.chroma_chart" forecast "$swatches"
cmp "$swatches/chroma-forecast.csv" "$p/results/chroma-forecast.csv"
for i in $(seq 0 7); do
  python -m "$m.chroma_chart" fit "$swatches" --shard "$i"
done
python -m "$m.chroma_chart" combine "$swatches" --parts "$swatches"
cmp "$swatches/chroma-parameters.csv" "$p/results/chroma-parameters.csv"
for i in $(seq 0 7); do
  python -m "$m.chroma_readout" measure "$swatches" --cache "$cache" --shard "$i"
done
python -m "$m.chroma_readout" evaluate "$swatches" --parts "$swatches"
cmp "$swatches/chroma.json" "$p/results/chroma.json"
```

### Check the prints on 64 new subjects

The [new subject test](subjects.py) keeps the original training
examples, direct maps and first game seeds frozen. It uses
the same cache and model as the other print tests. No additional
positive images or game fits are needed. The last two commands
prepare and check reader assignments against the original
measurements. To run a new review, use the
[ballot instructions](#visual-inspection-and-archive-integrity).

```sh
portraits=$(mktemp -d)
"$turbo" -m "$m.render" "$model" "$cache" subjects
python -m "$m.subjects" lock "$portraits"
cmp "$portraits/subjects-parameters.csv" "$p/results/subjects-parameters.csv" || exit 1
for i in $(seq 0 7); do
  python -m "$m.subjects" measure "$portraits" --cache "$cache" --shard "$i" || exit 1
done
python -m "$m.subjects" evaluate "$portraits" --parts "$portraits"
cmp "$portraits/subjects-test.json" "$p/results/subjects-test.json" || exit 1
python -m "$m.subjects" prepare "$portraits" --cache "$cache"
cmp "$portraits/subjects-inspect.csv" "$p/results/subjects-inspect.csv"
```

### Repeat the test on eight fresh collections per tint

First choose one challenger from the six older collections per
tint. The two photographic banks from the
[fresh print test](#repeat-the-fresh-print-test) and
[new subjects](#check-the-prints-on-64-new-subjects)
are used only after training. Generate 512 new positives from
[256 descriptions](print-collections.txt). Archive the clear
readings, each filter and its fast forecast on the original bank.
Use the same game environment as for the balanced chart comparison.
The 16 jobs each fit one game on the exact reference and one on
each complete estimate, using the same seed across the three.
Both evaluation banks use the **same** exported weights.

```sh
batches=$(mktemp -d)
python -m "$m.collection_search" "$batches"
cmp "$batches/collection-search.json" "$p/results/collection-search.json" || exit 1
"$turbo" -m "$m.render" "$model" "$cache" collections --effects sepia cyan
python -m "$m.collections_trial" extract "$batches" --cache "$cache"
cmp "$batches/collections-bands.json" "$p/results/collections-bands.json" || exit 1
python -m "$m.collections_trial" plan "$batches"
cmp "$batches/collections-plan.json" "$p/results/collections-plan.json" || exit 1
for i in $(seq 0 15); do
  python -m "$m.collections_trial" fit "$batches" --shard "$i" || exit 1
done
python -m "$m.collections_trial" combine "$batches" --parts "$batches"
cmp "$batches/collections-parameters.csv" "$p/results/collections-parameters.csv" || exit 1
for fold in heldout subjects; do
  for i in $(seq 0 15); do
    python -m "$m.collections_review" measure "$batches" \
      --fold "$fold" --cache "$cache" --shard "$i" || exit 1
  done
done
python -m "$m.collections_review" evaluate "$batches" --parts "$batches"
cmp "$batches/collections.json" "$p/results/collections.json"
```

### Repeat the sepia correction

The [search](results/sepia-search.json) reuses the 14
earlier sepia collections and three sets of 64 evaluation
photos. The [new prompts](print-sepia.txt) supply only
teachers. Use the same model, cache of evaluation images
and 0.20.0 game environment as for the previous comparison.
The displayed checks require the two 512 px neutral banks.
To try the recipe on a separate set of 32 positive renders,
pass a function returning one floating point RGB array per
zero-based index to `sepia.collect`. Set `method="median"`
for the earlier rule. Read the [limits of this correction](PRINTS.md#can-we-correct-the-color-on-new-teachers)
before using it for another tint.

```sh
brown=$(mktemp -d)
python -m "$m.sepia" sweep "$brown"
cmp "$brown/sepia-search.json" "$p/results/sepia-search.json" || exit 1
"$turbo" -m "$m.render" "$model" "$cache" sepia --effects sepia
python -m "$m.sepia" extract "$brown" --cache "$cache"
cmp "$brown/sepia-bands.json" "$p/results/sepia-bands.json" || exit 1
python -m "$m.sepia" plan "$brown"
cmp "$brown/sepia-plan.json" "$p/results/sepia-plan.json" || exit 1
for i in $(seq 0 15); do
  python -m "$m.sepia" fit "$brown" --shard "$i" || exit 1
done
python -m "$m.sepia" combine "$brown" --parts "$brown"
cmp "$brown/sepia-parameters.csv" "$p/results/sepia-parameters.csv" || exit 1
for fold in heldout subjects; do
  for i in $(seq 0 15); do
    python -m "$m.sepia_readout" measure "$brown" --fold "$fold" --cache "$cache" --shard "$i" || exit 1
  done
done
python -m "$m.sepia_readout" evaluate "$brown" --parts "$brown"
cmp "$brown/sepia.json" "$p/results/sepia.json"
```

### Compare only the 24-render rules

Use the same environments and the same two evaluation
banks as above. This [separate test](PROTOCOL.md#does-the-sepia-correction-help-at-the-same-lower-price)
uses 48 new collections. The [caption draw](render.py)
reuses subjects from the previous 512. Every image has
a new noise seed. To try the same two rules on incoming
renders use `sepia.collect` with `method="short_median"` or
`method="short_corrected"`. Each consumes 24 attempts.

```sh
cap=$(mktemp -d)
python -m "$m.capped_sweep" "$cap"
cmp "$cap/capped-sweep.json" "$p/results/capped-sweep.json" || exit 1
"$turbo" -m "$m.render" "$model" "$cache" capped --effects sepia
python -m "$m.capped" extract "$cap" --cache "$cache"
cmp "$cap/capped-bands.json" "$p/results/capped-bands.json" || exit 1
python -m "$m.capped" plan "$cap"
cmp "$cap/capped-plan.json" "$p/results/capped-plan.json" || exit 1
for i in $(seq 0 47); do
  python -m "$m.capped" fit "$cap" --shard "$i" || exit 1
done
python -m "$m.capped" combine "$cap" --parts "$cap"
cmp "$cap/capped-parameters.csv" "$p/results/capped-parameters.csv" || exit 1
for fold in heldout subjects; do
  for i in $(seq 0 47); do
    python -m "$m.capped" measure "$cap" --fold "$fold" --cache "$cache" --shard "$i" || exit 1
  done
done
python -m "$m.capped" evaluate "$cap" --parts "$cap"
cmp "$cap/capped.json" "$p/results/capped.json"
```

### Reuse a print or teach a particular shade

The [preset comparison](results/presets.json) replays the
previous estimates and first game fits on the same two
sets of subjects. The [new requests](print-shades.txt)
use a separate collection of 16 positives per named shade
and 16 reference photographs. Every request uses the same
subject list and seeds. No fresh neutrals are required
beyond the previous two sets.

Use the CPU generator and the 0.20.0 game environment
from the previous test. The earlier measurements and
weights are inputs to the replay. Each step that uses
a saved intermediate file has a comparison with the
recomputed file.

```sh
shades=$(mktemp -d)
python -m "$m.presets" "$shades"
cmp "$shades/presets.json" "$p/results/presets.json"
"$turbo" -m "$m.render" "$model" "$cache" shades
for split in paid control; do
  if [ "$split" = paid ]; then
    measurements=shade-inputs.json
    plan=shade-plan.json
  else
    measurements=shade-reference.json
    plan=shade-controls.json
  fi
  python -m "$m.shade_trial" extract "$split" "$shades" --cache "$cache" || exit 1
  cmp "$shades/$measurements" "$p/results/$measurements" || exit 1
  python -m "$m.shade_trial" plan "$split" "$shades" || exit 1
  cmp "$shades/$plan" "$p/results/$plan" || exit 1
done
python -m "$m.shade_measure" fast "$shades"
cmp "$shades/shade-fast.json" "$p/results/shade-fast.json"
python -m "$m.shade_trial" fit paid "$shades"
python -m "$m.shade_trial" fit control "$shades"
for weights in shade-parameters.csv shade-ceiling.csv; do
  cmp "$shades/$weights" "$p/results/$weights" || exit 1
done
for bank in heldout subjects; do
  python -m "$m.shade_measure" "$bank" "$shades" --cache "$cache" || exit 1
  for suffix in test.json visible.csv; do
    file=shade-$bank-$suffix
    cmp "$shades/$file" "$p/results/$file" || exit 1
  done
done
python -m "$m.shade_readout" "$shades"
cmp "$shades/shade.json" "$p/results/shade.json"
```

Before observing the new scores we reserved the first
12 test subjects from the third bank and compared the
trained shade with the preset and the crossed teacher.
The three readers see separate orders of the same
comparisons. Each PNG shows OFF, left and right in that
order. The grade is the closer match to the supplied
description with subject and framing intact. Use
`left`, `right`, `tie`, `neither` or `unreadable`.

```sh
packs=$(mktemp -d)
python -m "$m.shade_review" prepare "$packs" --cache "$cache"
cmp "$packs/shade-inspect.csv" "$p/results/shade-inspect.csv"
# After independent readers fill each ratings.csv
python -m "$m.shade_review" collect "$shades" --private "$packs"
# Recalculate the published majority from the archived votes
python -m "$m.shade_review" evaluate "$shades"
cmp "$shades/shade-review.json" "$p/results/shade-review.json"
```

To score a new set of votes, supply a copy of the results
directory containing the new `shade-votes.csv` to
`evaluate` via `--source`.

### Check the 128-update shade trial

The preceding commands use 192 updates. The [protocol
clarification](PROTOCOL.md#resolve-the-update-count-for-the-named-shades)
keeps the 128-update result separate. Run the same
training environment with the earlier inputs.

```sh
limited=$(mktemp -d)
python -m "$m.shade_budget" paid "$limited"
python -m "$m.shade_budget" control "$limited"
for f in shade128-parameters.csv shade128-ceiling.csv; do
  cmp "$limited/$f" "$p/results/$f" || exit 1
done
for bank in heldout subjects; do
  python -m "$m.shade_budget" "$bank" "$limited" --cache "$cache" || exit 1
  for suffix in test.json visible.csv; do
    file=shade128-$bank-$suffix
    cmp "$limited/$file" "$p/results/$file" || exit 1
  done
done
python -m "$m.shade_budget" score "$limited"
cmp "$limited/shade128.json" "$p/results/shade128.json" || exit 1
pairs=$(mktemp -d)
python -m "$m.shade_budget" prepare "$pairs" --cache "$cache"
cmp "$pairs/shade128-inspect.csv" "$p/results/shade128-inspect.csv"
# After independent readers fill the ballots
python -m "$m.shade_budget" collect "$limited" --private "$pairs"
# Score the published ballots
python -m "$m.shade_budget" evaluate "$limited"
cmp "$limited/shade128-review.json" "$p/results/shade128-review.json"
```

### Match names to two images

For an independent check, give three other readers the
folders from this next command. Each row has two pigment
descriptions and a pair of pictures, with no OFF preview.
Use `left` or `right` for the image that fits the **first**
description better, `tie` if indistinguishable and `unreadable`
for a broken image. Each reader sees an independent order.
A match requires two correct assignments. The last command
uses the archived votes. To substitute new votes, give
`evaluate` a copy of the results with `shade-names-votes.csv`
replaced via `--source`.

```sh
names=$(mktemp -d)
python -m "$m.shade_names" prepare "$names" --cache "$cache"
cmp "$names/shade-names-index.csv" "$p/results/shade-names-index.csv"
# After each reader completes a separate ratings.csv
python -m "$m.shade_names" collect "$shades" --private "$names"
python -m "$m.shade_names" evaluate "$shades"
cmp "$shades/shade-names.json" "$p/results/shade-names.json"
```

### Choose ink and paper

For a simple duotone, supply two six-digit RGB colors.
The first is the requested ink. The brightness of that
endpoint is capped at 0.35. The second color specifies
the paper. The input is display RGB in the range 0 to 1.
The result at strength one interpolates from the ink at
black to the paper at white. This example uses the curve
directly. It needs neither generated pictures nor training.

```python
import numpy as np
from research.probes.teacher_hillclimb.generation import color, swatches

rgb = np.array([[0.0, 0.0, 0.0], [0.4, 0.2, 0.5], [1.0, 1.0, 1.0]])
curve = swatches.curve("#123EA6", "#FFFFFF")
result = color.edit(rgb, curve)
np.testing.assert_allclose(result[0], np.array([18, 62, 166]) / 255)
np.testing.assert_allclose(result[2], 1.0)
np.testing.assert_allclose(color.edit(rgb, curve, 0.5), (rgb + result) / 2)
np.testing.assert_array_equal(color.edit(rgb, curve, 0), rgb)
```

To reproduce the [trained comparison](SHADES.md), use the
0.20.0 print environment with the cached test images from
the previous experiment. It compares the learned color
curves with the specified ones. A separate blinded test
uses subjects 13–24 of the third bank, the same voting
rules as the shade comparison and three different readers.
Here too the last command uses the archived votes. For new
votes provide a copy of the results with `swatch-votes.csv`
replaced via `--source`.

```sh
inks=$(mktemp -d)
python -m "$m.swatches" plan "$inks"
cmp "$inks/swatch-plan.json" "$p/results/swatch-plan.json" || exit 1
python -m "$m.swatches" fit "$inks"
cmp "$inks/swatch-parameters.csv" "$p/results/swatch-parameters.csv" || exit 1
for bank in heldout subjects; do
  python -m "$m.swatches" "$bank" "$inks" --cache "$cache" || exit 1
  for f in "swatch-$bank-test.json" "swatch-$bank-visible.csv"; do
    cmp "$inks/$f" "$p/results/$f" || exit 1
  done
done
python -m "$m.swatches" evaluate "$inks"
cmp "$inks/swatch.json" "$p/results/swatch.json" || exit 1
inkpacks=$(mktemp -d)
python -m "$m.shade_review" prepare "$inkpacks" --cache "$cache" --swatches
cmp "$inkpacks/swatch-inspect.csv" "$p/results/swatch-inspect.csv" || exit 1
# After three readers have filled their ratings.csv files
python -m "$m.shade_review" collect "$inks" --private "$inkpacks" --swatches
python -m "$m.shade_review" evaluate "$inks" --swatches
cmp "$inks/swatch-review.json" "$p/results/swatch-review.json"
```

### Identify a single print

For each shade, try the first four positives in purchase
order. Use the original 192 updates. Test naming without
a comparison picture on subjects 25–32 of the third bank.
Give each reader one copy of each distinct image per
family, in a fresh order. Each gets four shuffled
descriptions. Keep every missing fit in the denominator.
The final command scores the archived votes. To score a
new panel, pass `--source` pointing to a copy of the
results with `identify-votes.csv` replaced.

```sh
single=$(mktemp -d)
python -m "$m.identify" plan "$single"
cmp "$single/identify-plan.json" "$p/results/identify-plan.json" || exit 1
python -m "$m.identify" fit "$single"
cmp "$single/identify-parameters.csv" "$p/results/identify-parameters.csv" || exit 1
cards=$(mktemp -d)
python -m "$m.identify" prepare "$cards" --cache "$cache"
cmp "$cards/identify-index.csv" "$p/results/identify-index.csv" || exit 1
# After each reader fills choice in their copy of ratings.csv
python -m "$m.identify" collect "$single" --private "$cards"
python -m "$m.identify_readout" "$single"
cmp "$single/identify.json" "$p/results/identify.json"
```

### Calibrate on seventeen gray patches

The [calibration trial](SHADES.md#can-17-gray-patches-fix-a-weak-fit)
compares a limited change to the exported strength with
changing the units of the training inputs and targets.
To get a candidate setting for another learned print,
pass the 4 × 3 residuals of the fit and the requested
curve to `ramp.adjust(fit, curve)`. Multiply the fit by
the returned factor. This operation needs no test photos.
A good gray match alone leaves room for large errors
on saturated colors.

Use 0.20.0 and the same photo cache. The 16 new requested
colors each use three seeds and two teaching methods. Check
the unadjusted and adjusted result of every fit on both
photo sets. The `fast` step uses none of these photographs.

```sh
grays=$(mktemp -d)
python -m "$m.ramp" plan "$grays"
cmp "$grays/ramp-plan.json" "$p/results/ramp-plan.json" || exit 1
for j in 0 1; do
  python -m "$m.ramp" fit "$grays" --shard "$j" || exit 1
done
python -m "$m.ramp" combine "$grays"
cmp "$grays/ramp-weights.csv" "$p/results/ramp-weights.csv" || exit 1
python -m "$m.ramp" fast "$grays"
cmp "$grays/ramp-fast.json" "$p/results/ramp-fast.json" || exit 1
for bank in heldout subjects; do
  python -m "$m.ramp" "$bank" "$grays" --cache "$cache" || exit 1
  for f in "ramp-$bank-test.json" "ramp-$bank-visible.csv"; do
    cmp "$grays/$f" "$p/results/$f" || exit 1
  done
done
python -m "$m.ramp_readout" "$grays"
cmp "$grays/ramp.json" "$p/results/ramp.json"
```

### Repeat the pen drawing test

Use the [0.20.1 environment](#replay-the-version-comparison),
with NumPy and Pillow as above. Reuse the final [ink
choices](results/ink-choices.csv), the cache of 240 original
renders for ink and the two earlier banks of 24 calibration
and 64 subject photographs. This step uses CPU only.
The ordinary replay near the top uses the recorded training
products and AI votes. These commands also reproduce the
actual pixels presented for scoring. They require the cache.

```sh
pen=$(mktemp -d)
for stage in development test; do
  if [ "$stage" = development ]; then tag=pen-dev; else tag=pen-test; fi
  python -m "$m.pen_trial" plan "$stage" "$pen" --cache "$cache" || exit 1
  python -m "$m.pen_trial" ridge "$stage" "$pen" || exit 1
  for f in "$tag-plan.json" "$tag-ridge.json"; do
    cmp "$pen/$f" "$p/results/$f" || exit 1
  done
  if [ "$stage" = test ]; then
    python -m "$m.pen_trial" fit test "$pen" --cache "$cache" || exit 1
    cmp "$pen/pen-weights.json" "$p/results/pen-weights.json" || exit 1
  fi
  python -m "$m.pen_review" prepare "$stage" "$pen/$stage" --cache "$cache" || exit 1
  cmp "$pen/$stage/$tag-index.csv" "$p/results/$tag-index.csv" || exit 1
done
python -m "$m.pen_review" select development "$pen"
cmp "$pen/pen-choice.json" "$p/results/pen-choice.json"
python -m "$m.pen_readout" "$pen"
cmp "$pen/pen.json" "$p/results/pen.json"
```

For independent ratings, give each reader only their own
folder. In `ratings.csv`, ink is 2 for a clear new ink
drawing, 1 for partial and 0 for absent. Require dark
pen contours on light paper. Reject desaturation, texture
noise, halos and posterization alone. Match and intact
are each 1 for yes or 0 for no. Use −1 for unreadable.
The left side is the original. The two development readers
and the three test readers see separately shuffled pairs.
Keep any new votes separate from the published ballots.

```sh
python -m "$m.pen_review" collect development "$pen" --private "$pen/development"
python -m "$m.pen_review" collect test "$pen" --private "$pen/test"
```

To apply the fitted filter, load `pen_trial.methods(source, "test")`.
Each entry contains a spatial feature choice and a 13 × 3 matrix.
For RGB values `base` in [0, 1], compute
`x = lines.fields(base, lines.ranks(base, tip))` and call
`lines.apply(base, x, w, strength)` before clipping. Use the
same pixel size and original display rounding as the test.
The filter depends on the spatial scale of the image.

### Fit color filters to the archived Moonprint examples

This requires the [original Anima archive](../README.md) in
`inputs` and the 0.20.0 print environment. It uses no diffusion
model and makes no new base images. The public replay above needs
only the recorded filters, pixel measurements and votes.

```sh
moon=$(mktemp -d)
python -m "$m.moonprint" select "$moon" --inputs "$inputs"
cmp "$moon/moonprint-plan.json" "$p/results/moonprint-plan.json"
python -m "$m.moonprint" fit "$moon" --inputs "$inputs"
cmp "$moon/moonprint-parameters.csv" "$p/results/moonprint-parameters.csv"
python -m "$m.moonprint_readout" measure "$moon" --inputs "$inputs"
cmp "$moon/moonprint-test.json" "$p/results/moonprint-test.json"
```

These steps pin the same published selection, three training
seeds, full images and displayed changes. The [test record](results/moonprint-test.json)
contains RGB sums and digests. It cannot supply the images.
To repeat the visual test use the ballot instructions below with
`moonprint-votes` and `--cache "$inputs"`. Keep the folders
private. The blind test uses the same 64 neutrals as the numerical
test. Every fourth scene belongs to the same source run.

### Repeat the donor comparison

Six of the 16 pairs passed the original selector's review. Check
the colors from those six donors against all positives and the
same six neutrals. The new test on the photographic inputs needs
the additional SD-Turbo test images. The same 12 new filters are
applied to both sets. Only aggregated color measurements, weights,
image digests and anonymous ratings are exported. The cheap comparison
of all 8,008 six-image choices needs only the public files.

```sh
python -m "$m.donors" extract "$moon" --inputs "$inputs"
cmp "$moon/donors-source.json" "$p/results/donors-source.json"
python -m "$m.donors" plan "$moon"
cmp "$moon/donors-plan.json" "$p/results/donors-plan.json"
python -m "$m.donors" fit "$moon" --inputs "$inputs"
cmp "$moon/donors-parameters.csv" "$p/results/donors-parameters.csv"
python -m "$m.donor_check" measure "$moon" --inputs "$inputs" --bank anima
python -m "$m.donor_check" measure "$moon" --inputs "$cache" --bank heldout
for bank in anima heldout; do
  cmp "$moon/donors-$bank-test.json" "$p/results/donors-$bank-test.json"
done
```

### Change which generator supplies the color

The [Anima transfer comparison](ANIMA.md#can-sd-turbo-supply-the-color)
reuses the chart game from each of the four cyan collections.
The [plan](results/transfer-plan.json) specifies two estimates
from Anima and a set of 16 positives from SD-Turbo per collection.
Training these three controls needs the 0.20.0 game, the public
measurements and no image files. The final measurement needs
the original Anima inputs. The public replay uses the saved
moments and votes.

```sh
cross=$(mktemp -d)
python -m "$m.transfer" plan "$cross"
cmp "$cross/transfer-plan.json" "$p/results/transfer-plan.json"
python -m "$m.transfer" fit "$cross"
cmp "$cross/transfer-parameters.csv" "$p/results/transfer-parameters.csv"
python -m "$m.transfer_readout" measure "$cross" --inputs "$inputs"
cmp "$cross/transfer-test.json" "$p/results/transfer-test.json"
```

## Visual inspection and archive integrity

Reviewers saw the two roles and concept rubric in independently
shuffled order, with selection, methods, scores and prompts hidden.
An effect grade is −1 unreadable, 0 absent, 1 partial or 2 clear.
A useful vote needs OFF 0 or 1, ON 2, match 1 and intact 1 **in one
reading**. A useful pair needs two complete useful votes out of three.
Readers are AI sessions in the same model family. The letter in a CSV
identifies its role for that group. A session reused for a separate
task could have seen the same subjects or concepts elsewhere. A
letter need not denote the same session on a different panel.
The independent unit for a slider result remains a request.

When a session was interrupted we asked it to continue at the
first ungraded pair. On the archived six-color test, two sessions
could not finish. We set aside their partial ballots before reading
the grades and reassigned each entire folder. We retained only
complete panels, checking the exact image bytes after decoding
and the completeness and range of the ratings. Repeated images
and closely related readers limit the independence of the
judgments. [See how a repeated control changed](ANIMA.md#did-the-same-reference-get-the-same-answer).

[ballot.py](ballot.py) prepares private folders for `print-votes`,
`ink-reader`, `ink-votes`, `iris-reader`, `iris-votes`, `color-votes`,
`review-reader`, `review-votes`, `confirm-votes`, `charts-votes`,
`positive-votes`, `distill-votes`, `moonprint-votes`, `donors-anima-votes`,
`donors-heldout-votes`, `transfer-votes` and `subjects-votes`. Run the following
in a fresh directory after freezing the print choices.

```sh
private=$(mktemp -d)
python -m "$m.ballot" print-votes "$private" --cache "$cache"
# After a separate inspection has filled ratings.csv in each folder
python -m "$m.ballot" print-votes "$private" --cache "$cache" --collect "$work"
```

The file header is `id,off,on,match,intact,reason`. Collection verifies
each displayed pixel and requires all grades exactly once. Only numeric
grades and anonymous keys are exported. If starting a new inspection,
freeze the ink and iris reader choices before opening those evaluations.
Publish the measured decoder parameters before evaluating outputs.
Archive the two `color-inspect` files before showing pairs. The
`color-votes.json` receipt ties the votes to this mapping, the
displayed pixel digests, the fitted weights and the test images.
For the eight new collections use `confirm-inspect` and `confirm-votes`
in the same order and archive the ratings before running
`confirm_readout audit`. The color charts use `charts-inspect` and
`charts-votes` followed by `chart_readout audit`. For direct print
estimation, use `positive-inspect` and `positive-votes` with
`positive_readout audit`. Repeat with `distill-inspect`, `distill-votes`
and `distill_readout audit` for the game fits on the same estimates.
Give the donor
comparison two separate directories. Use `--cache "$inputs"` for
`donors-anima-votes` and `--cache "$cache"` for `donors-heldout-votes`.
For the disjoint subject test, use `subjects-votes` with `--cache "$cache"`
and score with `subjects audit`.
For the transfer test use `transfer-votes` with `--cache "$inputs"`,
then `transfer_readout evaluate`. The first 16 Anima subjects use
the first SD-Turbo collection, the next 16 use the second, and
so on. This assignment affects the visual review alone.

For the follow-up, `review-reader` gets the 374 eligible pairs from
two paid menus. Use `print_review select` after collecting this
separate reading. Save `review-reader.csv` and `review-lock.json`
before preparing `review-votes` for a new three-reader majority.
Run `questions select` to freeze the alternative 16-question
orders and selections before starting that inspection.
Each sees all 643 distinct purchases in those menus, including
pairs that failed the eligibility checks. A session that reviewed
a print style in the original audit gets a different style here.
For a fresh run use `--source` to point to a copy of the inputs with
your local votes and locks in place of the published ones. Choices
on the primary description menu determine the 48 additional fits.
Keep the zero-check baseline with the original weights and images.

For the original private comparison archives, `anima extract OUT
--inputs ROOT` verifies the [earlier archive](../archive.py) before
calculating spatially pooled, non-image statistics. `evening --inputs
ROOT --qualification FILE` independently verifies the sixth request.
The old B and C file comparison uses individual images. In the valid-pool
paired audit, each of the three concept groups has four roles. S selects
and D, E and F evaluate. Only the single original choice of roles is
primary. The role rotations share both the images and grades.

The full-menu audit obtains a separate set of three votes on each
of 702 options. U and V had no prior images from that set of concepts.
W had inspected a subset of pairs in the earlier 87-pair comparison.
The audit reports the new majority and a separate result requiring both
U and V. Neither reference is used to change eligibility.
