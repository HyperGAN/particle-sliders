# How should I spend the next render?

## For current sliders

**Keep review optional.** Use [paired teacher review](../../research/probes/teacher_hillclimb/generation/RELEASE_REPLAY.md#try-it-on-a-new-slider)
in [Anima 0.6.0](https://github.com/HyperGAN/anima-particle-sliders/releases/tag/v0.6.0)
or [Illustrious XL 0.2.0](https://github.com/HyperGAN/illustrious-xl-particle-sliders/releases/tag/v0.2.0).
On five archived Anima requests, reviewing the original and edited
image together improved useful examples from **30 to 35 out of 80**.
A second panel found **20 to 24**. Both saw most of the improvement
on stained-glass sunlight. Review costs extra judgments.

On [SD-Turbo](../../research/probes/teacher_hillclimb/generation/FIELD.md), review raised useful examples from 33 to 44 of 96.
Clear, intact edits on the trained sliders went from **46 to 45 of 192**.
On 160 comparisons where the training lists differed, [blinded AI
readers](../../research/probes/teacher_hillclimb/generation/FIELD.md#which-pictures-did-the-readers-prefer) preferred
review 69 times, the original 16 times and neither 75 times. Both
outputs fell short on 58 of the 69 reviewed wins.

On Anima, inspect the gallery before fitting with the phrase trainer.
XL continues straight into training.
Check the slider on new subjects in both cases. We have yet to measure
the effect on trained Anima or XL images.

## For developing the trainer

**Separate the examples you buy from the examples you teach
with.** A teacher pairs a neutral subject with a proposed edit.
When the edit can be described by a filter, use the strongest
matching pairs to estimate it. Show that same estimate on a
variety of inputs. Changing only how we presented the estimate
to the trainer took first-try successes from **142 to 295 of
320** on [two controlled edits](../../research/probes/teacher_hillclimb/generation/RECOVERY.md).
The purchased examples stayed the same.

[Compare prices offline](../../research/probes/teacher_hillclimb/generation/results/costs.html) · [Try the code](../../research/probes/teacher_hillclimb/generation/README.md) · [See the experiments in order](../../research/probes/teacher_hillclimb/generation/TRIALS.md) · [Original study](teacher-construction.md)

## What counts as success?

One attempt at **raw strength 1×**. At least 52 of 64 new
images must show 75–125% of the requested change with no
more than 15% unwanted change. At least eight of 16 must pass
in every group. The main comparisons below require this on
**both** drawings and photographic shapes. Incomplete
collections count as failures. We keep the OFF image unchanged.

These are simulated purchases with known answers. The
trainer is the released ParticleGAN 0.20.1 game with Unified
v22, 128 updates and 16 demonstrations. Its 13 input features
can express these edits exactly. The counts are repeated
requests for particular effects. They cannot tell us how
many different ideas a customer could turn into working
sliders.

## Which change is worth the effort?

**Rerank the pairs you already paid for.** With 96 renders
we could buy 24 subjects with three edits each or 32 with
two each. Changing only that split took trained successes
from **551 to 580** of 1,000. Keeping the second pool and
changing the rank took them from **580 to 912**. The
[new rank](../../research/probes/teacher_hillclimb/generation/SEARCH.md) rewards subject match, a separate
grade for the requested effect and changes that agree across
different subjects.

![How many worked on both banks at each price](../../research/probes/teacher_hillclimb/generation/results/matched.png)

The [matched comparison](../../research/probes/teacher_hillclimb/generation/FEWER.md#how-much-does-selection-add-with-the-same-teaching-method)
keeps the estimator and training recipe fixed for those
first three rows. The first-to-third gain was **36.1
percentage points** with a paired 95% interval of 33.3–39.0.
An earlier comparison went from 179 to 962, but that changed
the whole procedure. Even perfect examples failed too often
with the original training images.

## Which costs can we cut?

**Ask about the strongest example in the best-matched group first.**
When the competing edits disagree, a top grade on that example can
settle the choice. On a new set of 1,000 simulated purchases, [changing
the question order](../../research/probes/teacher_hillclimb/generation/SPARSE.md#which-collections-need-a-second-opinion)
cut the targeted judgments from **2,579 to 1,696** and kept the same
974 successes. Skipping questions on apparently easy cases cut the bill
to 883 and lost four. At the same expected cost, deciding at random
which cases to inspect gave 903 successes. The targeted rule gave 970.

Keep the **16 teaching examples**. A [12-pair purchase](../../research/probes/teacher_hillclimb/generation/FEWER.md)
saved 25.2% of renders, with 971 successful fits against 969 for 16.
But the answer [depended on the estimator](../../research/probes/teacher_hillclimb/generation/SPARSE.md#can-we-preserve-a-stronger-sixteen).
Eight pairs nearly matched twelve overall and still lost six
successes in a single group of 100. Keep a strong 16-pair comparison
when testing a cheaper method on a new effect. The product releases
keep 16 selected pairs.

## When does a small detail need protection?

Removing the weakest parts of an estimated filter and restoring its
overall strength improved **915 to 974 successes in 1,000** at a fixed
eight-pair price. There is a catch. In this [controlled test](../../research/probes/teacher_hillclimb/generation/SPARSE.md)
the right change is exactly zero on many inputs. A small coefficient
can instead be the only thing keeping a requested tint.

**Check each part of the request.** In a [two-part test](../../research/probes/teacher_hillclimb/generation/SUPPORT.md),
the overall edit passed on 985 of 1,000 attempts, yet just 338 delivered
both the primary change and a faint tint at the requested strengths.
We kept the 16 training targets and disabled input channels that the
estimated filter never used. Both changes then worked on **618 of 1,000**
while the overall count fell to 980. Even with exact targets, the
restriction improved the count from 408 to 829. Some failures
come from training. We could identify unused inputs in this toy.
We have yet to show the same for a native image model.

## How can we tell whether the edit landed in the right place?

Apply two candidate estimates to the same drawing and ask
which [preview](../../research/probes/teacher_hillclimb/generation/STREAM.md#can-one-preview-replace-the-location-questions)
shows the right change. On four location requests, one AI
reader inspected **640 edited images instead of 1,076**.
That saved 40.5% of inspections. The choices changed three
times, taking trained successes from **302 to 305 of 320**
and wrong-location successes from three to zero. The
quality difference is uncertain. This also replaced the
simulated answers with AI judgments.

![A filled area versus its rim and a displaced copy versus the background](../../research/probes/teacher_hillclimb/generation/results/preview.png)

On 1,000 new simulated requests, [waiting for strong examples
of both locations](../../research/probes/teacher_hillclimb/generation/FORECAST.md#how-much-does-it-cost-to-find-two-locations)
used **47% fewer renders** and gave **982 vs 984** successes
with five wrong placements each. Starting at eight pairs with
no check for two strong groups gave 944 and 20 wrong placements.
All three methods taught on 16 examples. The cheap forecast
tracked these price effects but overestimated the gain from
changing the teaching method by 6.3 points.

## When should we trust the cheap experiment?

Use a cheap estimate to choose trials. To check that it captures the
**size** of the improvement, freeze its predictions first and compare
them with trained changes on the same subjects. We asked for the
paired 95% interval on the error to fit inside ±5 percentage points.

| Proposed change | What the cheap check told us |
| --- | --- |
| [Rerank a purchase](../../research/probes/teacher_hillclimb/generation/FEWER.md#could-the-cheap-test-show-the-full-gain-this-time) | A correction learned from clean fits forecast a 35.4-point gain. We measured 36.1. Opposing errors partly canceled. |
| [Change both teaching and grades](../../research/probes/teacher_hillclimb/generation/FORECAST.md) | Two checks took 57 CPU seconds. They forecast +55 points and we measured +58.2. They missed the separate teaching test where the error interval reached +5.7. |
| [Fit a pen drawing](../../research/probes/teacher_hillclimb/generation/PEN.md) | The fast fit got the whole 61-image gain on 64 photos. A hand-designed stroke rule alone already achieved 60. This comparison edits the decoded picture. |

Directly applying a filter can predict **zero gain** when two methods
teach the same estimate differently. Run a few fits from perfect
teachers. If those fail, check the choice of inputs and the scale of
the training targets before collecting more pairs.

## What carried over to generated images?

**For a fixed print, test a direct filter first.** On a
[sepia target](../../research/probes/teacher_hillclimb/generation/PRINTS.md#does-the-correction-help-if-we-can-only-afford-24),
we estimated colors from 24 generated photographs. Trimming
extreme colors and correcting a small blue error brought
trained successes from **28 to 37 of 48** fresh collections.
Applying the corrected filter directly worked on 40. This
changes the decoded picture. At 32 images the correction had
failed its earlier test.

**Before decoding, the challenge was different.** On
[SD-Turbo](../../research/probes/teacher_hillclimb/generation/FIELD.md), silver accounted for eight of the
eleven useful teachers gained. Neither version of the
silver slider produced a single qualifying black-and-white
print. Giving the same trainer a [grayscale copy of
each original](../../research/probes/teacher_hillclimb/generation/SILVER.md) instead produced one success
out of 32 per fit, on the same subject. Direct conversion
and the frozen encoder and decoder both passed on 24.
For silver, test the adapter's inputs and ability to learn
the edit before spending more on selection.

## What would I try in a real collection?

1. **Check the examples before spending more on ranking.**
   In the [Anima audit](../../research/probes/teacher_hillclimb/generation/ANIMA.md), even a perfect selection
   from the archived iris proposals would leave at least 13 of
   16 slots empty. Change what the generator is asked to do.
2. **Keep a known good pair.** Review challengers where the
   choice could change. Log the number of renders, questions
   and first attempts that fail. Use a small fully reviewed
   sample to check what the shortcut misses.
3. **Test the teaching method on an edit you know is achievable.**
   If perfect teachers fail, better collection scores alone
   cannot establish a fix. Check the actual trained results
   on fresh subjects and against a direct application when
   one exists.

[Reproduce the results](../../research/probes/teacher_hillclimb/generation/README.md#recalculate-from-the-public-data) · [Inspect the decision records](../../research/probes/teacher_hillclimb/generation/README.md#when-were-the-decisions-made) · [Browse the trial data](../../research/probes/teacher_hillclimb/generation/results/)
