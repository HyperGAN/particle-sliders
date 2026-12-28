# Did better examples improve the trained slider?

**Keep paired review optional.** Review improved the training examples
from 33 to 44 useful pairs out of 96. On the trained images the primary
count went from **46 to 45 clear, intact edits in 192 comparisons**.
The same 32 subjects were used six times. One result fell below the
threshold and none crossed it in the other direction. This is little
evidence of a difference in the chance of delivering a clear print.

The [blind comparison](#which-pictures-did-the-readers-prefer) found
a visible difference. On 160 comparisons with different training
lists, three AI readers preferred the reviewed result 69 times by
majority, the original 16 times and neither 75 times. **Both edits
fell short of a clear print in 58 of those 69 reviewed wins.**

We tested the [released review rule](RELEASE_REPLAY.md) on **SD-Turbo**.
It uses a different model, an experimental adapter and stored judgments.
The [test plan](FIELD_PLAN.md) fixes the primary measurement. The
[visual comparison](FIELD_VOTES.md) asks a different question. A print can
look better next to its alternative and still fail the requested effect.

![SD-Turbo review raised useful teachers from 33 to 44 of 96. Clear prints went from 46 to 45 of 192. AI readers preferred review 69 times, the original 16 times and tied 75.](results/field-review.svg)

## What reached the image?

The arrow goes from the original choices to reviewed choices. **Success**
requires a new, clear print and a readable image with similar layout.
Wins and losses count the subjects that crossed this threshold. The same
32 subjects appear in all six comparisons. Each block contributes 96
assignments. Treat the totals as descriptive.

| Request | Assigned | Success | Wins / losses | Valid | Mean gain |
| --- | --- | --- | --- | --- | --- |
| 1 silver | 32 | 0 → 0 | 0 / 0 | 17 → 18 | 0.0935 → 0.1127 |
| 1 sepia | 32 | 7 → 7 | 0 / 0 | 22 → 22 | 0.1743 → 0.1743 |
| 1 cyan | 32 | 15 → 15 | 0 / 0 | 31 → 31 | 0.3810 → 0.3816 |
| 2 silver | 32 | 0 → 0 | 0 / 0 | 17 → 16 | 0.0762 → 0.0907 |
| 2 sepia | 32 | 7 → 7 | 0 / 0 | 20 → 20 | 0.1762 → 0.1761 |
| 2 cyan | 32 | 17 → 16 | 0 / 1 | 31 → 31 | 0.3864 → 0.3855 |
| Block 1 | 96 | 22 → 22 | 0 / 0 | 70 → 71 | 0.2163 → 0.2229 |
| Block 2 | 96 | 24 → 23 | 0 / 1 | 68 → 67 | 0.2129 → 0.2175 |
| Total | 192 | 46 → 45 | 0 / 1 | 138 → 138 | 0.2146 → 0.2202 |

A valid pair passes contrast and clipping checks, starts at ≤0.35 on
the effect scale, moves toward the print and scores ≥0.5 on both layout
measures. The main count also needs a starting grade below clear and a
final grade of 2. The [print tests](palette.py) check for residual color
in silver and for coverage, purity and consistency of the tint in sepia
and cyan. They cannot detect every visual defect. Mean gain gives invalid
pairs zero and otherwise multiplies the increase in effect by the layout
quality score. A positive gain can fall far short of a clear print.

The one change came on subject 625, the frog, in the second cyan
comparison. Both edits passed the layout checks. The measured ON
score fell from 0.366 to 0.344, below the required 0.36. This is a
borderline change. The lists chosen for silver gained **eight useful
pairs** and the mean gain rose from 0.0849 to 0.1017. Yet neither set
of silver sliders produced a single qualifying result. Across the
other two requests the continuous scores barely moved.

Would a cleaner positive example fix silver? In a [separate check](SILVER.md),
each neutral supplied its own exact grayscale target. The encoder
and decoder could show a qualifying print on 24 subjects. Each
resulting slider qualified on just one. This follow-up used the
same subjects after we had seen the results above.

Every silver fit chose 1×. Every sepia and cyan fit chose 2×, the
largest setting we offered. Both versions of each slider therefore
ran at the **same strength**. We kept the four settings in the plan.
They leave open whether a different range or attachment would help.

Two checks put the totals in context. Among the 160 assignments where
the training list changed, the counts were 39 and 38. Separately, the
neutral images alone ruled out 16 silver and 16 sepia assignments
because they already showed too much of the requested effect. All
192 assignments stay in the main result.

## Which pictures did the readers prefer?

Three AI sessions each saw 192 cards in different orders. Each card
showed the neutral and both edits, without labels for the methods.
The two methods appeared equally often in each position per request.
A preference needs two votes for the same method. Three-way splits
count as ties. Unanimous includes unanimous ties.

| Request | Reviewed | Original | Tie | Unanimous | Three-way split |
| --- | --- | --- | --- | --- | --- |
| 1 silver | 24 | 8 | 0 | 27 | 0 |
| 1 sepia (identical) | 0 | 0 | 32 | 32 | 0 |
| 1 cyan | 0 | 0 | 32 | 31 | 0 |
| 2 silver | 27 | 3 | 2 | 25 | 0 |
| 2 sepia | 0 | 0 | 32 | 32 | 0 |
| 2 cyan | 18 | 5 | 9 | 13 | 2 |
| Changed lists only | 69 | 16 | 75 | 128 | 2 |

Block 1 sepia uses **the same fit twice**. Its 32 identical pairs check
whether readers invent a difference. The middle and right counts include
those controls. The last column excludes them.

| Reader | All 192, middle / right / tie | Identical 32, middle / right / tie | Remaining 160, reviewed / original / tie |
| --- | --- | --- | --- |
| A | 38 / 48 / 106 | 0 / 0 / 32 | 64 / 22 / 74 |
| B | 46 / 37 / 109 | 0 / 0 / 32 | 66 / 17 / 77 |
| C | 46 / 43 / 103 | 0 / 0 / 32 | 74 / 15 / 71 |

**Readers often preferred a change too small to count as success.**
Where the lists differed, the majority preferred review on **69 of
160** comparisons, the original on **16** and neither on **75**.
All three readers tied all 32 identical pairs. The readings were
consistent in direction even though the readers differed in how
often they preferred the original.

Silver accounted for 51 reviewed wins, 11 original wins and two ties.
Neither fit in either block met the full silver requirement on any
subject. The other 18 reviewed wins and five original wins came from
the second cyan comparison. The first cyan and both sepia comparisons
tied throughout by majority. This is evidence of a visual preference
in two particular effects. It leaves the primary count unchanged.

How often did a preference coincide with a successful print?
In this follow-up count, **58 of the 69** preferred reviewed edits
came from comparisons where both versions missed the threshold.
On the other 11, both passed. Of the 16 original wins, both missed
on 14 and passed on two. The frog, the only result that crossed
the cutoff, was a visual tie. [Repeat the count](RELEASE_REPLAY.md#reproduce-on-cpu).

The readers share a model family. Their preferences cannot establish
how often a person would choose the same output. No reader was dropped.

## What changed in training?

Each request starts from 32 subjects with two attempted edits apiece.
Vibe 0.5.0 revisited the [selected examples](results/field-menu.json)
using the measured ON score for priority and reader D's recorded yes
or no answers for decisions. A separate panel counted useful pairs by
majority. Of 96 slots, **16 changed**. Eleven went from unhelpful to
useful and none moved the other way. Eight gains came from silver.
All 191 checks reused answers. This comparison incurred no new judge
charges and no review-specific teacher renders.

The [earlier print study](PRINTS.md#could-a-paired-inspection-find-better-examples)
used a different ranking to order the checks. Its complete review got
45 useful pairs in 196 checks. Vibe orders alternatives by measured
effect here, giving 44 in 191. Both use the same second panel's
baseline of 33. The initial panel had counted 38 on these images.

| Request | Checks | Changed | Useful / 16 | Moved | Switched | Strength | Export |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 silver | 45 | 7 | 7 → 12 | 5 | 3 | 1× → 1× | identity → identity |
| 1 sepia | 23 | 0 | 0 → 0 | 0 | 0 | 2× → 2× | identity → identity |
| 1 cyan | 22 | 2 | 5 → 6 | 0 | 0 | 2× → 2× | identity → identity |
| 2 silver | 49 | 3 | 10 → 13 | 6 | 3 | 1× → 1× | identity → identity |
| 2 sepia | 20 | 1 | 5 → 5 | 0 | 0 | 2× → 2× | identity → identity |
| 2 cyan | 32 | 3 | 6 → 8 | 9 | 5 | 2× → 2× | identity → identity |

Both lists use scene and treatment order. Of the 80 retained pairs,
20 moved to a different position. Core reserves every fourth teacher
from the end for export validation. Eleven retained pairs switched
between calibration and validation. All 16 teachers enter training.
All 11 exports kept their original trained weights. The 19 tensors per
fit matched the last checkpoint exactly. Changing the export split
therefore had no effect through a weight adjustment. Reordering retained
examples can still change which training batches they enter. We measured
the combined effect of selection, training order and strength choice.
We cannot isolate the effect of one replacement.

## What did we verify?

* A single rank-16 Joint2 branch maps the 320 features entering the
  neutral U-Net's last convolution to a four-channel edit before
  decoding. The target is the edited clean sample at the same noise.
  Both paths share their only denoising input. Duplicating the row
  for both paths adds no evidence. There was no separate explicit cue.
* The Vibe trainer used 16 pairs at 384 pixels, seed 1 and 448 updates.
  All 11 distinct fits finished. Each chose its own strength from
  0.25×, 0.5×, 1× and 2× on scenes 64–67. Success count came first,
  then mean gain, then smaller strength. The 32 test subjects at 512
  pixels came from [the existing captions](print-subjects.txt), entries
  1–32. They were held out from these fits and strength choices but had
  appeared in earlier experiments.
* All 200 [captured states](results/field-capture.json) came from exact
  replays of the archived renders, including unrounded RGB. The standalone
  decoder uses a different Diffusers revision. At [zero strength](results/field-zero.json),
  36 of 36 arrays and 36 of 36 displayed images matched exactly.
* A fresh CPU environment reproduced the first silver control's exported
  weights, calibration report and all 16 development images exactly. We
  also rechecked 176 development and 352 test outputs against the saved
  render hashes and recomputed grades from the pixels. The experiment
  uses a single training seed. It cannot estimate training variability.

[Reproduce this comparison](FIELD_RUN.md) · [Fit receipts](results/field-fits.json) · [Individual grades](results/field-scores.csv) · [Paired totals](results/field.json) · [Ballots](results/field-votes.csv) · [Preferences](results/field-votes.json)
