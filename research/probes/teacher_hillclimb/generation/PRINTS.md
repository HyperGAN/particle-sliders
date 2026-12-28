# What transferred to a frozen image generator?

[Full study](../../../../docs/research/teacher-generation.md) · [Repeat locally](README.md#repeat-the-local-generator-experiment) · [Protocol](PROTOCOL.md#does-a-complete-print-slider-work-on-the-frozen-generator)

We used [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo) to
test two different claims. Do the prompts produce usable **teachers**?
Do those teachers yield **working sliders** when we train on them?
The answer to the first cannot establish the second.

**More choice helped fill the training sets.** It produced little
gain in the number of useful pairs. Asking for the appearance of
the print in two word orders filled all six sets. At fixed cost,
checking alternatives together with the originals could recover
nine additional useful pairs with up to 32 checks per collection.
A check is a judgment of an OFF and ON pair.

**Matching the print was harder than producing a visible change.**
None of the 19 collection plans delivered even one passing fit
when the game learned the full RGB difference. Separating color
from layout helped. A result on silver was sensitive to a missed
clean control. We followed up on the two tints with fresh images
and kept numerical fidelity and visual usefulness separate.

## How the menus worked

The [three photographic requests](render.py) were a black-and-white
photograph, a warm sepia print and a cyanotype with deep blue shadows.
Each has a short name, the name of a photographic process, and a
description of its appearance. Each phrase can precede or follow the
scene description, giving six actions. We reset to the same initial
noise for all variants of a scene. Every render costs one, even a
failed edit.

- We tried all six variants on 16 development scenes.
  [The best triples](results/print-lock.json) used the short name and
  description after the subject. Silver and sepia put the short name
  first for the third variant. Cyan put the description first instead.
- Each evaluation panel used 24 new scenes with all six variants,
  plus eight more scenes with just the options needed by the wider
  plans. A method buys a subset. We charge each method for its own
  neutrals and selected attempts, even when two methods can reuse
  a file. Three styles and two panels give six collections per method.
- The [selector](palette.py) checked strength, quality and resemblance
  between coarse brightness maps. The [agreement rank](agreement.py)
  compared the RGB change with changes on other scenes. We saved the
  [ordered choices](results/print-choices.csv) before showing any pair
  to the evaluators.

Three AI readers independently judged each distinct pair in their
style in random order, without knowing which plan picked it. Two
readers had to find a clear effect that was weaker or absent at OFF,
a similar subject and shot and an intact positive. Each method gets
16 slots per collection. Missing teachers score zero. We looked for
at least five additional useful teachers across 96 slots, without
losing more than two in any style. Readers are from one model family.
These are descriptive counts on six collections.

### How many choices were useful?

Neither [primary comparison](results/print-audit.json) crossed
the five-pair threshold. Using the first few successes to choose
the wording gave **41 vs 38** useful examples for a fixed triple.
The agreement rank on 32 × 2 gave **38 vs 37** for the original
24 × 3 rotation. The change in the latter comparison was −1 on
the first panel and +2 on the second.

| Prompt menu and selection | Mean renders | Full sets / 6 | Silver / 32 | Sepia / 32 | Cyan / 32 | Useful / 96 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All three phrases after subject | 96 | 4 | 14 | 16 | 12 | 42 |
| All three before subject | 96 | 4 | 15 | 16 | 10 | 41 |
| Original rotation, 24 × 3 | 96 | 4 | 12 | 18 | 7 | 37 |
| Fixed development triple | 96 | 4 | 13 | 14 | 11 | 38 |
| Misassigned feedback | 96 | 3 | 13 | 17 | 8 | 38 |
| Learn wording from two-grade gains | 96 | 3 | 15 | 17 | 9 | 41 |
| Reassign retries | 96 | 4 | 14 | 19 | 7 | 40 |
| Rotation, 32 × 2 | 96 | 5 | 15 | 19 | 7 | 41 |
| Same menu, scores only | 96 | 5 | 13 | 18 | 7 | 38 |
| Same menu, remove direction | 96 | 5 | 13 | 18 | 7 | 38 |
| Same menu, agreement | 96 | 5 | 13 | 18 | 7 | 38 |
| Description both ways | 96 | 6 | 12 | 14 | 11 | 37 |
| Description both ways, agreement | 96 | 6 | 13 | 15 | 10 | 38 |
| Skip ten repeats when possible | 86.33 | 5 | 11 | 17 | 6 | 34 |
| Vary the threshold | 84 | 5 | 10 | 17 | 7 | 34 |
| Minimum, agreement | 73 | 5 | 13 | 16 | 6 | 35 |
| Ten retries, agreement | 78 | 5 | 10 | 17 | 6 | 33 |
| Original rotation with fallback | 96 | 5 | 12 | 18 | 6 | 36 |
| Agreement with fallback | 96 | 5 | 13 | 18 | 6 | 37 |

The [1,050 judgments](results/print-votes.csv) covered 350 unique
pairs. A majority saw a clear change on 259. Only 214 had a matching
subject and shot. The full test passed 144, with 114 unanimous. The
three voters split on the overall verdict for 64 pairs. A failure to
match can disqualify a perfectly clear print.

**Filling slots and teaching the edit can move independently.** With
the original rank, using only the explicit description in both orders
added eight useful silvers and lost 11 against the rotated menu. It
added ten sepias and lost 15, and added seven cyanotypes and lost
three. Under the agreement rank those gains and losses were 12/12,
13/16 and 8/5. Overall, 33 useful pairs entered and 33 left.

The rotation could fill only 12 distinct scenes for the first
cyanotype. With explicit descriptions all 16 were filled. This
matters if training requires 16. At the minimum and ten-retry prices
both cyanotype collections on the rotating menu needed more than ten
second attempts. The ten-retry plan spent 88 and 84 renders on
them. It averaged **78** across the six requests and missed the
20% cost target of 76.8. The minimum plan averaged **73** and
kept the same five complete sets.

### Could a paired inspection find better examples?

After seeing the results above, we [kept the renders fixed](PROTOCOL.md#can-sixteen-paired-checks-improve-the-photographic-teachers)
and tried the [Anima inspection rule](ANIMA.md#how-many-pairs-must-someone-inspect)
on the two 32 × 2 menus with agreement. The primary menu uses the
description in both positions because it filled all six sets.
A new AI reader for each style judged the 374 distinct eligible
pairs. The rule can access only its own paid options and up to a
fixed number of those answers. It requires approval of an alternative
and rejection of the current choice before replacing it. A short
collection keeps all its existing pairs.

We froze the swaps and the inspection order. Three other readers
per style then judged the 643 distinct purchased pairs including
rejections, giving 1,929 reference votes. They had not inspected
these print pairs before. The new majority defines both the
starting point and the result below. This uses the same images as
the first audit. It measures the value of review on a fixed pool.

| [Review cost](results/review.json) | Descriptions, checks | Useful / 96 | Rotation, checks | Useful / 96 |
| --- | ---: | ---: | ---: | ---: |
| None | 0 | 33 | 0 | 39 |
| At most 8 per collection | 48 | 35 | 40 | 41 |
| At most 16 | 96 | 35 | 75 | 42 |
| At most 32 | 161 | 42 | 116 | 48 |
| Complete protected review | 196 | **45** | 140 | **51** |
| Best eligible choices in hindsight | — | 50 | — | 54 |
| Best even allowing rejected options | — | 66 | — | 71 |

At 16 checks per collection the gain was only **two** on descriptions
and **three** on rotation. Neither cleared the screen. At 32 the
rule gained **nine** in each menu, without losing any useful pairs
on this reading. The full procedure recovered another three per
menu. The last row ignores important eligibility checks and gives
an upper bound. It cannot justify admitting a rejected example.

The two reference panels agreed on 229 of 267 shared pairs. They
both accepted 87. The first alone accepted 22 and the second alone
16. Judging sepia was especially sensitive to the reading. Among
the 32 initial choices from descriptions, 25 had majority support
for a visible sepia change in the first inspection and only 11 in
the second. The corresponding useful counts were 15 and five.
This is why each row uses the same votes as its own control.

### When should one answer be enough?

The protected rule changed only four pairs on the description
menu with 16 checks in each collection. Even four perfect swaps
could not meet our five-pair screen. Before starting the new
reference inspection, we [fixed a second rule](results/questions-lock.json)
to try on these same images and these same selector answers.

Suppose two pictures of the same scene are both near the cutoff
for the last training slot. If either one gets a clear yes or no,
the best choice could change. Checking a picture that would be
chosen or dropped either way has less value.

We gave higher-ranked choices larger starting probabilities using
their rank alone, with the original choices first. The probabilities
express an ordering. They have no independent calibration. For each
available question, [try both answers](questions.py) and recompute
the best set of 16 distinct scenes in each case. Ask the question
with the highest expected sum of useful teachers. Set that pair's
value to one or zero from its answer. Repeat until the budget runs
out. This allows an uninspected candidate to replace a rejected
incumbent. Two controls use the same final selection after checking
the original 16 or a random 16, respectively.

| [With up to 16 answers](results/questions.json) | Descriptions / 96 | Rotation / 96 |
| --- | ---: | ---: |
| No answers | 33 | 39 |
| Confirm both sides of every swap | 35 | 42 |
| Check only current choices | 37 | 45 |
| Random questions | 40 | 41 |
| Choose each next question | **38** | **48** |

On descriptions, choosing each question gained five over zero
checks, but only three over the protected rule. Asking random
questions did better on this draw. On rotation the corresponding
gains were nine and six, with seven of the nine coming from silver.
Only three extra pairs separated adaptive review from checking
the current choices. **Neither menu supports a general advantage
for the adaptive ordering** over both controls. The adaptive and
static orders used 96 checks on descriptions and 80 on rotation.
The two complete procedures picked identical sets. In the
[Anima replay](ANIMA.md#does-it-help-to-decide-which-question-matters-most)
the adaptive order came within one useful pair of full review.

The planned additional training required gains of five against both
zero and protected checks on the primary description menu. The
adaptive rule missed the second requirement. The protected rule
had a separate, unconditional training check.

## What the slider could change

The intervention is an affine RGB edit at the final decoder
convolution. The fitted coefficients map [red, green, blue, 1] to the
change at each pixel. They can recolor a print. They cannot draw ink
strokes or change the direction of light. The denoiser and earlier
decoder are frozen.

We compared four ways to use the same paid data.

| Training target | How to obtain the desired change |
| --- | --- |
| Direct | Subtract the neutral RGB from the positive at each position. Any change in layout also enters this difference. |
| Palette | Fit a line from brightness to color in each image. Reapply the positive palette at the neutral brightness. Keep some of the original color variation according to the residual variation in the positive. |
| Shared palette | Use the median of the other 15 positive palette lines and the current neutral's brightness. Remove remaining brightness from the estimated tint. |
| Median of direct edits | As on the drawing task, combine the 16 separate estimates of the full RGB change by taking the median of each coefficient. Rescale to the median response magnitude. |

The [calculations](color.py) receive images without the name or sample
colors of the requested print. We also replaced the positives with
neutrals. This still conditions on the selected scenes, so it checks
what the positive images add **after selection**. A further palette
control shifts the positives by one slot. It retains the style while
breaking the scene correspondence.

### How we scored the result

Silver has an exact target. Replace each pixel by its brightness.
For sepia and cyan we estimated [reference tints](results/color-reference.json)
at two brightness levels on development images. We do not assume
these shades are the only correct ones. The references are reserved
for evaluating fits and checking that the learner can express them.

The [pilot](results/color-lock.json) trained on exact changes and
tested on 24 separate neutral images. At 128 updates it passed four
of nine fits. At 192 updates with step size 0.005 it passed nine,
with no wrong-style passes. We kept that setting for all three paired
training seeds on each of the six collections. No run was picked as
the best. The [full table](results/color.csv) includes incomplete
collections and repeated fits. The 1,368 rows cover 57 cases per
collection, once with least squares and three times with the game.
Identical inputs at the same seed share one computation.

The primary numerical test uses **silver at 1× on displayed pixels**.
We applied each fitted edit to the 64 new 512 px neutrals. Both
predictions and references undergo clipping and rounding to eight bits
before subtracting the displayed neutral. As on drawings, the fit
must pass at least 52 scenes and eight per group, each with 75–125%
of the requested change and at most 15% unwanted change. Tiny reference
changes count as misses. We also checked whether any learned edit
passed another style's reference before display conversion.

In a separate [blind inspection](results/color-audit.json), three
readers per style rated the first eight held-out scenes at the first
training seed for both panels. The same complete votes as for teachers
were required. That gives 16 visual slots per style and condition.
Equal displayed pairs received one set of votes. A missing fit
counts as zero of eight.

### What happened to the trained filters?

The [folded decoder](results/color-fusion.json) reproduced OFF
bit for bit on the first held-out scene. Among all 126 completed
first-seed filters in the check, the largest error at half or full
strength was 0.00000183 or less in pre-clamp RGB. We also retrained
the first completed fit for each of the 27 style and target
combinations. All coefficients agreed exactly.

On the [displayed test](results/color.json), the game trained on
exact examples passed **17 of 18** attempts. One silver control
passed just 51 of 64 scenes. That single miss **disqualifies the
primary silver comparison**. All six clean attempts passed for
both sepia and cyan. The cheap fit passed all six exact attempts.

None of the 19 collection plans had a single successful direct
game fit. On the original and 32 × 2 agreement plans, matching the
positive's palette to the neutral's brightness changed silver
from zero to four successes out of six on each plan. Switching
between those plans gained two and lost two. Even shifting the
positives one scene gave five successful silver fits under
agreement. Removing color is a poor test of whether training
learned the right tint from the positive.

**Inspection and final fidelity.** On the description menu,
using 16 protected checks per collection gained two useful pairs
but cost two successful game fits with palette targets. The
[paired fit comparison](results/review-fits.json) fell from
five to three of 18, losing one silver and one cyanotype.
Direct targets remained at zero. The ridge fit gave the same
pass counts before and after inspection. The two new reading
panels and the slider outcome each answer different questions.

The first three columns below count first fits passing the
numerical test over two collections and three training seeds.
The last three count useful outputs by majority vote on the
first seed only. Full here means the 32 × 2 rotation with the
agreement rank. Descriptions use the same rank on the alternative
menu. A dash indicates an untrained control.

| Selection and target | Silver / 6 | Sepia / 6 | Cyan / 6 | Silver / 16 | Sepia / 16 | Cyan / 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact teachers | 5 | 6 | 6 | 13 | 16 | 16 |
| No change | — | — | — | 0 | 0 | 0 |
| 24 × 3, direct | 0 | 0 | 0 | 9 | 14 | 0 |
| 24 × 3, palette | 4 | 0 | 0 | 9 | 12 | 0 |
| Descriptions, direct | 0 | 0 | 0 | 3 | 13 | 5 |
| Descriptions, palette | 3 | 0 | 2 | 4 | 9 | 0 |
| Full, shifted positives | 5 | 0 | 0 | 4 | 16 | 0 |
| Full, shifted neutrals | 0 | 0 | 0 | 0 | 0 | 0 |
| Full, direct | 0 | 0 | 0 | 7 | 13 | 2 |
| Full, palette | 4 | 0 | 0 | 2 | 11 | 0 |
| Full, shared palette | 4 | 0 | 0 | 8 | 12 | 8 |
| Full, shared, neutral only | 0 | 0 | 0 | 0 | 0 | 0 |
| Full, median filter | 0 | 0 | 0 | 4 | 4 | 0 |
| Full, median, neutral only | 0 | 0 | 0 | 0 | 0 | 0 |
| Ten retries, direct | 0 | 0 | 0 | 9 | 16 | 2 |
| Ten retries, palette | 0 | 0 | 0 | 1 | 13 | 0 |
| Ten retries, shared palette | 4 | 1 | 0 | 7 | 14 | 8 |
| Ten retries, shared, neutral only | 0 | 0 | 0 | 0 | 0 | 0 |
| Ten retries, median filter | 0 | 0 | 0 | 0 | 9 | 4 |
| Ten retries, median, neutral only | 0 | 0 | 0 | 0 | 0 | 0 |
| Minimum, direct | 0 | 0 | 0 | 13 | 16 | 2 |
| Minimum, palette | 0 | 0 | 0 | 0 | 13 | 0 |
| Minimum, shared palette | 6 | 1 | 0 | 10 | 13 | 8 |
| Minimum, shared, neutral only | 0 | 0 | 0 | 0 | 0 | 0 |
| Minimum, median filter | 0 | 0 | 0 | 0 | 10 | 4 |
| Minimum, median, neutral only | 0 | 0 | 0 | 0 | 0 | 0 |

**Where the readings disagree.** On the wider rotating menu,
the first-seed direct transformation made 13 of 16 outputs useful
to the readers for sepia. None of its six fits reproduced the
specific sepia curve on enough scenes. Conversely, for silver,
four of six fits using the matched palette met the numerical
standard, but readers accepted just two of 16 first-seed outputs.
The [936 distinct displays](results/color-votes.csv) drew 2,808
votes. All 48 unchanged slots scored zero. With exact teaching,
45 of the 48 slots passed. The visual check used eight scenes
and one seed per collection. It cannot score the other two seeds.

**Can we just share one palette?** At full price on the rotating
menu that yielded four working silver fits and no working sepia
or cyan fits. At minimum cost we got six, one and zero. Even
where all the exact controls worked, neither tint reached the
required four out of six. The corresponding shared palette made
entirely from neutrals got no passing fits and no useful votes
by majority. Learning the median of direct edits also gave no
working fits at any price. The [planned saving checks](results/shared.json)
required a method that worked on both tints before and after
the discount. They failed. In particular an unchanged count of
zero cannot establish a useful saving.

### Does matching actually help color transfer?

When the 16 positives are shifted one slot, a photograph receives
a palette from a different scene. This shift helped the game on
11 of 12 comparisons of passing scene counts across two tints,
two collections and three seeds. On the explicit description menu
we saw sepia go from **30 to 247** passing scenes out of 384, and
cyanotype from **253 to 329**. These are repeated evaluations
on 64 scenes. The counts of working fits went from zero to one
of six and from two to four, respectively.

One shift could have paired up images especially well by chance.
We followed up with a [small screen](results/marginal.json) on the
same collections. For each neutral transfer the color from each of
the other 15 positives separately, then average the 15 changes.
Apply the residual scale limit to each donor before averaging.
Hold the set of selected teachers fixed and use the cheap fit.

| Method on four familiar collections | Sepia scenes / 128 | Cyan scenes / 128 | Working fits / 4 |
| --- | ---: | ---: | ---: |
| Match scene | 94 | 70 | 1 |
| Shift by one | 106 | 110 | 2 |
| Average 15 other positives | **111** | 123 | **3** |
| Average 15 other neutrals | 0 | 0 | 0 |
| Shared median palette | 84 | **126** | **3** |

The average passed the screen. The shared palette tied its fit
count. The shift result and the average both involved images
we had seen, so we [specified a new comparison](PROTOCOL.md#does-averaging-the-other-scenes-work-on-new-photographs)
before collecting more images.

### Can we skip a render without changing the selection?

**Check the neutral first.** If the unedited scene already scores
over 0.35 or is unreadable, neither possible positive can qualify.
Two calls to the image generator would make no difference. Keep
the neutral in the bank for the ranking calculation, and skip the
two calls. On the six original collections this would have taken
**546 renders instead of 576**. All 96 ordered choices matched.
Sepia saved 28, silver two and cyan none. This is an exact replay
with fixed per-image seeds. We had already paid for all 576 slots.

**How much more can we cut?** We ran a [second screen](results/discount.json)
on the four familiar tinted collections using the same mean of 15
positive transfers. After paying for 32 neutrals, try a description
suffix on every admitted scene. Retry failed scenes with a prefix
until 16 qualify, up to the 74-render limit. Stop here or spend
the rest of the 74 on the ten-retry rule. It gives priority to
weak valid edits, then to failures. It submits the resulting batch
in scene order. Each skipped first attempt makes room for a retry.

| Schedule | Mean renders | Working fits / 4 | Passing scenes / 256 |
| --- | ---: | ---: | ---: |
| Both word orders | 96 | 3 | 234 |
| Both, cancel edits of rejected starts | 89 | 3 | 234 |
| Stop as soon as possible | 61.5 | 3 | 221 |
| Spend up to 74 | 74 | 3 | 232 |

Both cheaper plans passed for both cyan collections and one sepia.
The [screen](PROTOCOL.md#can-we-spend-less-on-the-same-photographic-prints)
allowed at most 12 fewer passing scenes. The minimum missed by one.
We chose **the 74-render cap** before looking at the new images.
Both screens reuse the original training and test banks. Each
fit is scored on different subjects from the ones that taught it.

### Four new collections per tint

Each of four new sets of 32 subjects got a neutral and both
positions of the explicit description, with a separate pair of
descriptions for sepia and cyan. Each request spent 96 renders.
Across eight requests the generator produced 640 training
images because the two tints shared neutrals. We saved the
[ranked choices](results/confirm-choices.json) and the
[training attempts](results/confirm-parameters.csv) including
the ridge solver. Of the 256 attempts, 192 were at full price and
64 used the capped average and its own neutral control. We applied
the original print standards to **64 new neutral photographs**.
The first eight
also received a separate blind inspection, using the first
training seed and three readers per tint. The capped examples
went into the same shuffle. Only the full-price conditions enter
the primary decision. The last two rows have their own check.

Count one [working print](results/confirm.json) per 64-photo test.
The first two numerical columns count three training seeds on
each of four requests. The ridge baseline gets one try per request
and pools the two tints. The final columns count
[visually useful displays](results/confirm-audit.json) on
eight of those photographs per request, using just the first
game seed. These are repeated measurements on **eight collections**.
We assigned a separate three-reader panel to each tint. The table keeps
unfilled slots in every denominator.

| Target | Sepia / 12 | Cyan / 12 | Ridge / 8 | Sepia / 32 | Cyan / 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact teachers | 9 | 12 | 8 | 27 | 24 |
| No change | — | — | — | 0 | 0 |
| Match scene | 0 | 1 | 0 | 8 | 12 |
| Shift by one | 0 | 8 | 3 | 10 | 18 |
| Average 15 positives | 0 | 6 | 2 | 11 | 19 |
| Average 15 neutrals | 0 | 0 | 0 | 0 | 0 |
| Shared palette | 0 | 2 | 1 | 12 | 9 |
| Capped average | 0 | 8 | 2 | 13 | 19 |
| Capped neutral control | 0 | 0 | 0 | 0 | 0 |

**The average did not hold up.** All six of its numerical
successes came from cyan. Rotating the palette to the next
subject gave eight. With the 74-render cap the average also
gave eight. Its support required the full plan to succeed.

Two sepia requests supplied only 11 eligible subjects. Those
failures account for six of the twelve attempts with the
average. On the two complete sepia requests the game got
16–23 and 19–37 of 64 scenes respectively, short of 52.
Even the exact teaching colors missed on three sepia fits.
The clean requirement was twelve of twelve per tint. The
exact color curve itself passed on all 64 subjects for
both tints and ridge recovered all eight exact fits. No fit
passed for the wrong style. The problem arose both in the
teaching examples and in how accurately the game learned
from them.

The blind readers still saw recognizable prints from the
average. Across the two tints, **30 of 64** outputs had a
useful majority, compared with 20 for matching the scene,
28 for shifting, and 51 for the clean control. Both neutral
controls and unchanged images received zero. Counts retain
all 32 slots per tint, so a missing collection costs eight
slots. The 74-render cap gave two more useful outputs on
sepia and the same count on cyan. These modest differences
need a check on the repeatability of the readings.

## Can a color chart teach the same print?

We already paid for the photographs. Can we make them easier
to learn from? Estimate one affine map on the 16 selected
photographs and their targets from the average of the other
15 positives. Keep this map fixed for three comparisons.

1. Apply it directly at the decoder.
2. Apply it to the 16 source images, then teach the game these
   new targets. This discards variation that a single affine map
   could never produce.
3. Apply it to 16 **color charts** and teach the game on those
   pairs. Only the inputs change from step 2.

Each chart contains the same 16 colors with randomly shuffled
positions. Each RGB channel mixes a shared black or white value
at 75% with its own independent black or white value at 25%.
We used all 16 combinations equally often. This covers a range
of colors while keeping the correlation between channels at 0.9.
The [design](PROTOCOL.md#can-a-color-chart-teach-a-print-to-the-frozen-generator)
also includes matched exact and neutral-only controls.

We tested the same two tints and four collections per tint,
including the [144 additional attempts](results/charts.json)
on the same 64 test photographs. Each game has three seeds,
each directly applied map has one attempt. The last two columns
are a [new blind inspection](results/charts-audit.json) on the
same eight photographs per request. They show the first game
seed or the directly applied map.

| How we taught the print | Sepia fits | Cyan fits | Sepia / 32 | Cyan / 32 |
| --- | ---: | ---: | ---: | ---: |
| Photos, exact | 7/12 | 6/12 | 27 | 19 |
| Charts, exact | 0/12 | 12/12 | 13 | 24 |
| No change | — | — | 0 | 0 |
| Original average | 0/12 | 6/12 | 11 | 20 |
| One map on photos | 0/12 | 6/12 | 11 | 17 |
| Same map on charts | 0/12 | 5/12 | 12 | 17 |
| Apply the map directly | 0/4 | 2/4 | 14 | 17 |
| Original neutral control | 0/12 | 0/12 | 0 | 0 |
| Neutral map on photos | 0/12 | 0/12 | 0 | 0 |
| Neutral map on charts | 0/12 | 0/12 | 0 | 0 |
| Apply neutral map directly | 0/4 | 0/4 | 0 | 0 |

**The first chart helped when the cyanotype curve was already known.**
When given the exact cyanotype, the game passed every time on
charts, up from six times on photographs. With the estimated
map it passed five times on charts, down from six on photographs.
Across the two tints the switch to charts caused one win and
two losses. Keeping photographs and replacing the original
targets with one common map changed **none** of the 24
numerical verdicts.

Sepia exposed a different limit. Even when given the exact
curve the chart-trained game failed **all 12** fits, compared
with five failures when trained on photographs. The first seed
also dropped from 27 useful sepia displays to 13. None of
the estimated sepia maps passed, even applied directly. We
needed to check both how we estimated the desired tint and
how accurately the game could reproduce it.

## Do we need matching photographs at all?

For these two prints, we can estimate the color of the ink
from positive examples alone. Measure tint in two brightness
bands, 20–40% and 60–80%, with at least 100 pixels in each
observation. Take the median within each subject and then
across subjects. Fit a line through those two colors.
This gives a single brightness-preserving map we can apply directly.
The [collector](README.md#estimate-a-print-directly-from-example-images)
needs no matching neutral, reference image or game fit. Each band
must have at least three contributing subjects.

This has a built-in advantage on our test. We defined the print
we were looking for with the same two-band estimator on **other**
development images. A good numerical score here means we can
reproduce that color consistently. The [blind check](results/positive-audit.json)
asks separately whether it looks like a useful print.

### Choosing how many examples to buy

Use the same 32 subjects. Ask for the description at both ends
of the prompt in separate calls, or only at the end. Keep just
images where the automatic style check reads a clear print.
Compare to using all 64 positives and to using the 32 neutral
images. Only the graded plans look at that check. Renders
include all rejected attempts.

On the [four earlier requests](results/positive-dev.json),
the two graded plans each worked on all four and passed **242
of 256 scenes**. Always using every positive gave three working
maps and using the neutrals gave zero. We tried
[stopping earlier](results/positive-stop.json) when each band
had three to ten usable subjects, shuffling the same 32 subjects
128 times per request. Even with ten, sepia worked on only
107 of 256 shuffles in the cheap test before clipping. Every
stopping rule missed the 90% requirement on sepia, so we
kept the original prices.

### The fresh comparison

We fixed the [estimates](results/positive-parameters.csv)
before scoring new outputs. The two graded rows pay for
either 64 or 32 renders in replay. The experiment itself had
already purchased all 96. The [fidelity test](results/positive.json)
uses one attempt per collection, including the first seed of the
game. Four collections of each tint give 512 scene tests. The
last two columns count useful outputs in a fresh shuffle of
the same eight images per request.

| Method | Renders | Sepia / 4 | Cyan / 4 | Scenes / 512 | Sepia / 32 | Cyan / 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact teachers | — | 3 | 4 | 449 | 27 | 25 |
| No change | — | — | — | — | 0 | 0 |
| Game, first seed | 96 | 0 | 2 | 225 | 10 | 18 |
| Paired map | 96 | 0 | 2 | 267 | 14 | 13 |
| Clear positives | 64 | 2 | 4 | 430 | 28 | 28 |
| All positives | 64 | 2 | 2 | 374 | 28 | 20 |
| Clear, suffix only | 32 | 2 | 3 | 414 | 28 | 28 |
| Neutral control | 32 | 0 | 0 | 5 | 14 | 0 |

**The 64 positives gave six working prints in eight requests.**
The paired average gave two with either a game or a direct
ridge fit. The gain includes filling both short sepia sets and
improving on sets that were already complete. On just the six
requests where the paired estimate was possible, the 64-render
estimate passed five, the first paired game passed two and the
32-render estimate passed three.

The direct estimate still missed the requirement of three
working fits in each tint. On sepia, the larger graded plan
passed 51, 54, 60 and 31 of 64 subjects, the smaller plan
52, 50, 52 and 44. The first miss was close. In the last
collection, **33 scenes** exceeded the limit on unwanted change
with 64 renders. Grading had little influence on these examples.
It kept 251 of 256 sepia proposals and
110 of 256 cyan proposals. Cyan accounted for both
additional working fits compared with always using every image.

The shorter plan lost one cyan collection. On both tints
combined, 64 graded positives passed **430 of 512** numerical
scene tests. With 32 the count was **414**. These are the prices
of the alternatives in replay. For both tints together the costs
per set of 32 subjects are 160 renders for the shared paired
menu, 128 for both full positive estimates and 64 for both
suffix estimates.

**Can someone see the difference?** Both graded plans produced
**28 useful prints of 32 per tint**. For both methods and both
tints a majority saw the requested style and the same shot in
all 32. The only failures were four repetitions of scene 529.
The same scene failed the integrity check even without editing.
Those failures still count. This is a test of four collections
on just **eight distinct subjects**.

The 32-render method lost a numerical cyan pass against 64.
The 64-render method missed the sepia minimum. Neither price
cleared the full decision rule. Grading improved cyan visibly,
from 20 useful outputs to 28. With the sepia failure we cannot
credit it on the combined test. Even estimating the color from
neutral images gave 14 useful sepia outputs. A warm-looking
result alone gives a weak test of how the color was learned.

## Can a game learn from those unpaired examples?

A direct map answers the question for a slider that can use it.
A trainer has a second hurdle. Can it reproduce that map using
the same number of updates as the paired method?

We kept the [four estimates](results/positive-parameters.csv)
unchanged. For each estimate, apply it to the 16 fixed color
charts. Teach those changes to the 192-step game using the same
three seeds as before. The only new expense is training and
evaluation. The [comparison](results/distill.json) includes
the earlier mean of 15 on charts, the original paired game
and the exact chart control. The first two columns of results
count working prints across four collections per tint and three
seeds. The final two columns are a [separate reading](results/distill-audit.json)
of the first seed on the same eight photographs per request.

| Training examples | Renders | Sepia / 12 | Cyan / 12 | Scenes / 1,536 | Sepia / 32 | Cyan / 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact chart targets | — | 0 | 12 | 1036 | 15 | 24 |
| No change | — | — | — | — | 0 | 0 |
| Paired, on photographs | 96 | 0 | 6 | 664 | 10 | 16 |
| Paired, on charts | 96 | 0 | 5 | 665 | 9 | 12 |
| Clear positives | 64 | 0 | 7 | 813 | 11 | 24 |
| All positives | 64 | 0 | 0 | 700 | 11 | 15 |
| Clear, suffix only | 32 | 0 | 5 | 726 | 18 | 24 |
| Neutral control | 32 | 0 | 0 | 9 | 7 | 0 |

**Training lost most of the gains.** Applying the two graded
estimates directly gave 11 successes in 16 requests. Counting
each three times to match the training seeds, that gives 33 of
48. Training retained 12 of the 33. It lost 12 sepia and nine
cyan passes and gained none. Only three cyan estimates worked
with all three training seeds.

The 64-render plan gave one more working cyan fit than the
original paired game at 96 renders. Neither attempt worked on
sepia. The exact chart control failed there as well, so this
comparison cannot identify how much of that failure belongs
to the estimated color.

On the same [blind panel](results/distill-audit.json) the 32-render
game produced **18 useful sepias and 24 cyanotypes**. The 64-render
game produced 11 and 24. Applying the estimates directly yielded
28 of each for either price. This confirms the earlier direct
counts in a different presentation. Even seven of the neutral
sepia controls were recognized, so some of that apparent effect
can arise without examples of the target. The first-seed
comparisons use 544 distinct pairs with three votes each.

### How often did judgments change on the very same image?

Across four panels we found 1,296 distinct displays by matching
the requested tint, the original scene and every pixel of both
images. Of these, [464 appeared at least twice](results/repeat-prints.json).
The first two readings gave the same majority on 448 of them.
**Twenty edited pairs** changed verdict at least once across
all readings.

| Repeated displays | Pairs | Useful twice | First only | Second only | Neither | Changed at any point |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sepia | 192 | 130 | 3 | 2 | 57 | 6 |
| Cyanotype | 256 | 148 | 9 | 2 | 97 | 14 |
| Unchanged, both tints | 16 | 0 | 0 | 0 | 16 | 0 |

Depending on the subject, between zero and three of its 24 sepias
and between zero and five of its 32 cyanotypes ever changed.
For the same 48 paired mean displays repeated in each panel,
the number useful went **30, 31, 28, 26** in order. Two
incomplete sepia collections left only 16 of these 48 for sepia.
The readers come from the same family of AI models. These are
repeat readings on eight subjects, so differences of a few
displays deserve a check on new subjects.

![The 1× effect of the first collection’s filters on gray and saturated colors. Counts show the first fit on each of four collections.](results/prints.svg)

## Can the chart itself fix the color error?

On the original chart, even the known sepia curve failed to
produce a working fit. The average fit overemphasized one
direction of color change by 21% and underemphasized the
second by 16%. We measured this along the two nonzero singular
directions of the intended correction after decorrelating the
chart inputs. A single strength adjustment cannot fix both.

We changed which colors appear on the cards. Choose two
brightness levels, 0.32 and 0.68. For each level the supplied
print gives a single desired color. Put four swatches around
it like the corners of a square. Keep brightness constant.
The task is to move the four corners to the center. The two
independent directions of change now have equal size. The
center comes from the supplied examples in the two graded
rows, and from the exact reference in the control.

We [selected the square size](results/equalize-lock.json)
using only a silver print and the 24 calibration images.
This gave us three trained silver filters. Could we reuse them
to predict what would happen on a tinted chart? Subtract the
desired tint from the input, ask the silver filter how to correct
this adjusted color, then add that correction to the original.
A perfect grayscale filter would give the desired print exactly.

We froze the [silver predictions](results/chroma-forecast.csv)
and then ran **144 games** on the two chart designs with fresh
seeds. These are the same four sets of examples and 64 test
photos as above. This follow-up checks the method on new seeds
and has no new visual panel.

All columns count passes out of 12 except Wrong, which counts
wrong-style passes across both tints. **Map** checks continuous
RGB against the supplied teaching curve. **Print** checks the
displayed 8-bit image against the requested shade. Each direct
map and reused filter is counted at the matched seed positions
to keep the same denominator. A direct map has only one actual
result per collection. The silver method reuses three actual
fits for every map.

| Supplied map | Teaching method | Map · sepia | Map · cyan | Print · sepia | Print · cyan | Wrong |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Exact | Original chart | 0 | 12 | 0 | 12 | 0 |
| Exact | Balanced chart | 12 | 12 | 12 | 12 | 0 |
| Exact | Reuse silver | 12 | 12 | 12 | 12 | 0 |
| Exact | Use map directly | 12 | 12 | 12 | 12 | 0 |
| 64 graded | Original chart | 0 | 12 | 0 | 5 | 0 |
| 64 graded | Balanced chart | 12 | 12 | 6 | 12 | 0 |
| 64 graded | Reuse silver | 12 | 12 | 4 | 12 | 0 |
| 64 graded | Use map directly | 12 | 12 | 6 | 12 | 0 |
| 32 graded | Original chart | 0 | 12 | 0 | 4 | 0 |
| 32 graded | Balanced chart | 12 | 12 | 6 | 9 | 0 |
| 32 graded | Reuse silver | 12 | 12 | 8 | 7 | 0 |
| 32 graded | Use map directly | 12 | 12 | 6 | 9 | 0 |

**The balanced chart fixed the teaching error.** At the
selected offset of 0.15, the exact sepia game went from
**0 to 12** working fits. All 12 cyanotypes still worked.
Only the unit reference dose passed. No game passed for
the wrong tint. All **72 of 72** balanced fits reproduced
the supplied map within tolerance on continuous RGB. The
original chart did this 36 times, all on cyanotypes.

**Choosing the shade is a separate problem.** On the two
estimated maps the balanced chart went from nine to **33
of 48** working fits against the requested print. Sepia
still gave only six of 12 at either price. The rule required
ten per tint and price. The 64-render and 32-render plans
use only four estimates per tint each. Applying them directly
worked on two and two of four sepias, four and three of four
cyanotypes. Repeating those answers for each training seed
also gives 33 of 48, with one win and one loss for the game
at each price on sepia. There were no differences on cyan.

**Reusing the silver fit came close.** On sepia it disagreed
with the balanced game on six of 36 decisions. The game alone
won twice at 64 renders, once at 32. The reused fit alone
won three at 32. The totals tied but the disagreement rate
exceeded 10%. On cyan the game alone won two at 32 renders.
That is a 5.56-point gap, over the five allowed. There were
no other disagreements, including on exact maps. The
[forecast](results/chroma.json) missed both tests. If the
slider accepts an affine correction directly, begin with
the supplied curve. If it needs to learn from examples,
balance the swatches around the desired color.

## Does the shortcut work beyond eight photographs?

We made **64 new SD-Turbo photographs** from
[64 further descriptions](print-subjects.txt). We kept every
photograph. We used the [same four sets of filters](results/subjects-parameters.csv)
with the original first training seed for both game comparisons.
The [fidelity check](results/subjects.json) tests every fit on
all 64 images. Each tint has four fits, including missing ones
as failures. The reference is the desired color itself.

For [the inspection](results/subjects-audit.json) each filter
sees 16 subjects, four objects, four animals, four landscapes
and four built environments. **Every subject counts once** in
each row and tint. Each row gets the same assignments. Three
AI readers per tint rate the shuffled pairs. The last two
columns count subjects where only the direct 32-render method
was useful, then subjects where only the row method was useful.
The exact shade and appearance have separate
[requirements](PROTOCOL.md#do-the-inexpensive-prints-look-useful-on-new-subjects).

| Method | Sepia fits | Cyan fits | Sepia useful | Cyan useful | 32 vs row, sepia | 32 vs row, cyan |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact reference | – | – | 59 | 62 | 1 / 0 | 0 / 1 |
| No change | – | – | 0 | 0 | 60 / 0 | 61 / 0 |
| Paired game | 0 | 2 | 25 | 36 | 35 / 0 | 26 / 1 |
| Neutral colors | 0 | 0 | 29 | 0 | 31 / 0 | 61 / 0 |
| 64 positives | 3 | 4 | 60 | 60 | 0 / 0 | 2 / 1 |
| 32 positives | 4 | 3 | 60 | 61 | – | – |
| Game on 32 | 4 | 3 | 60 | 62 | 0 / 0 | 0 / 1 |

**Sepia passed both appearance checks.** The 32-render
estimate, the 64-render estimate and the game taught with
32 renders each gave 60 useful prints. The same four
subjects missed all three times. The 32-render preview
matched the game on every majority decision. Individual
readers disagreed between preview and game on 1, 1 and
0 subjects respectively.

**The cyanotype missed both checks on one photograph.**
The 32-render version gained the mail van and the coral
reef over 64 renders. But it lost the [striped skunk](print-subjects.txt#L50).
One of three readers found the 32-render preview useful
there, compared with all three at 64 renders and two
after training on the 32. The other 63 preview and game
decisions agreed. The three individual readers disagreed
on 2, 2 and 1 subjects. With a single lost display, the
one-sided 95% upper bound rises from 4.57% to 7.20% under
independent subject sampling. Our test required **zero**
losses to claim either shortcut.

Both tints met the separate shade test on these fixed
filters. All four cheap sepia maps and three of four
cyanotypes passed on the new bank, with no wrong-tint
passes. The game on these estimates had the same totals.
Two missing paired sepia fits account for 32 unshown
displays. This left 864 distinct ballots, each with
three votes. These are [AI ratings](results/subjects-votes.csv)
on new subjects with the original teachers. They leave
open what a fresh set of teachers would produce.

## Where did the CPU time go?

Through the 64 new subjects, the [render log summary](results/print-time.json)
accounts for
**2,813 new images** and ten repeat checks. SD-Turbo generation
took 102,848 CPU seconds, about 28.6 CPU hours. The average of
36.6 seconds per new image includes setup and the repeated
controls. It depends on machine load. These are summed process
times on a shared CPU, so they do not quote a GPU price or
elapsed waiting time.

| Images | New renders | CPU seconds |
| --- | ---: | ---: |
| Development and calibration | 328 | 11,085 |
| First prints, ink and test inputs | 1,333 | 46,841 |
| Irises | 384 | 14,113 |
| Fresh print comparison | 704 | 26,267 |
| Further photographic inputs | 64 | 4,541 |

The positive-only calculation, including checking the original
menu and measuring both positives and the neutral at each
position, took **45.9 CPU seconds** across eight new collections.
The balanced color chart comparison took 2,797 CPU seconds for
144 attempts. Those are different workloads. They reuse the
same renders. Applying the resulting filters and measuring
displayed colors on the final 64 subjects took another 216
CPU seconds. These timings exclude grading, repeated verification
and independent display audits.

## Does the estimate survive new training images?

The earlier subject test reused four collections per tint.
This time we changed the **training** subjects and noise seeds.
We required the same trained filter to match the shade on both
64-image test sets at 1×. Each set separately requires 52
passing photographs including at least eight from each group
of 16. A lost result on either set fails the request.

### Pick one challenger on old collections

The original estimate uses the median color of the clear
positives at each of two brightness levels. We compared
[36 combinations](results/collection-search.json) of price,
aggregation and shrinking the difference between the two
colors. Each rule got the same 128 shuffles of each of six
old collections per tint. For each estimate we predicted
success on the very first 64 photographs, using continuous
color changes without clipping. This search took **5.63 CPU
seconds** with the measurements in hand.

| Renders | Best rule by weaker tint | Sepia / 768 | Cyan / 768 |
| ---: | --- | ---: | ---: |
| 16 | Drop outer tenths | 621 | 672 |
| 24 | Drop outer tenths | 711 | 757 |
| 32 | Original median | 640 | 640 |
| 32 | Mean of middle half | 768 | 768 |

We [kept the cheapest rule](PROTOCOL.md#search-older-collections-for-the-challenger)
within three percentage points of the best eligible score
on the worse tint. The best 24-render result missed by
7.4 points. The middle-half mean won on individual
scene count against two other 32-render estimates that
also passed every collection. It beat trimming 10% by
four of 768 scenes. We only test it against the median
on the next collections. At that price all shuffles use
the same 32 subjects. Each 768 represents just **six**
distinct collections.

### Test the two estimates and the reference on fresh draws

We used [256 more subjects](print-collections.txt), with
one suffix render per subject for each tint. Every render
counts even if the image failed the automatic grade. Use
all 32 in order and keep only clear examples. Within each
band and color channel the challenger drops a quarter of
the measurements from each end, rounding down, then averages
the rest. No standard color enters either estimate.

We [recorded the predicted successes](results/collections-plan.json)
before training. Fast uses the same earlier 64 images and
unrounded rule as the search. Direct uses the estimated
filter on both displayed test sets. Game uses the first
trained fit on the same two sets, with matched training
seeds and balanced charts. All three count out of **eight**
per tint. The exact reference checks whether the game
can teach the desired shade. This is a numerical test
without an additional visual review. The check for a
wrong print uses continuous RGB values, including the
untinted silver standard, as in the earlier study.

The two middle columns show how often a game worked
on each of the two banks. Both requires the same fit
to pass both tests. Wrong counts wrong prints across
the two banks. The last columns count disagreements
with the game's joint result out of eight.

| Tint and rule | Fast | Direct | Bank 2 | Bank 3 | Both | Wrong | Fast errors | Direct errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sepia · Exact | 8 | 8 | 8 | 8 | 8 | 0 | 0 | 0 |
| Sepia · Median | 7 | 4 | 3 | 7 | 3 | 0 | 4 | 1 |
| Sepia · Middle half | 7 | 3 | 3 | 7 | 3 | 0 | 4 | 0 |
| Cyan · Exact | 8 | 8 | 8 | 8 | 8 | 0 | 0 | 0 |
| Cyan · Median | 7 | 6 | 7 | 7 | 7 | 0 | 0 | 1 |
| Cyan · Middle half | 7 | 7 | 7 | 7 | 7 | 0 | 0 | 0 |

Count [one result per collection](results/collections.json).
To recommend changing the estimator, we required **two
more successful requests** with no net losses on either
tint. The reference and challenger also had to clear
the dose checks, avoid wrong prints and pass at least
six times out of eight for each tint. Neither rule
saves renders at the chosen price.

**No collection changed its trained verdict.** For sepia
both estimators passed on the same three of eight and
for cyan on the same seven. On the direct estimates the
middle-half mean lost one sepia and gained one cyan. No
wrong print appeared. Even zero observed losses on eight
requests gives a one-sided 95% upper bound of 31.2% on
the loss probability.

The cheap check predicted seven successes for each tint.
It missed **four failures on sepia**. The direct estimate
on the final images missed one for the median and none for
the middle-half mean. Access to the test images changes
what that agreement tells us. Both exact controls worked
on all eight collections and the dose checks passed.

[Inspecting the sepia fits](results/collections-heldout.csv)
points to the estimated color. Of 512 scene checks on bank
2, the trained median missed 110. On 109 of those the
change in an unwanted direction exceeded the limit.
Only seven were too faint and none too strong. These
counts overlap. Removing the display conversion still
gave three successes. Changing the photos made a bigger
difference. On [bank 3](results/collections-subjects.csv)
the same eight medians missed just 41 scenes.

## Can we correct the color on new teachers?

In each of the five missed collections, the estimated
light tone kept too much blue. On a gray input at 70%
brightness the reference removes about **35** blue levels
out of 255. Those five median estimates remove about
**29 to 31**. The three passing estimates remove about
33 to 34. We observed this on the [supplied estimates](results/collections-plan.json)
after seeing which trained filters passed.

We now count those eight and six earlier collections as
development. A [small search](results/sepia-search.json)
tried different numbers of positives and ways to combine
them. We used unrounded RGB on all three familiar banks.
At 32 renders, dropping the outer tenths and multiplying
the **blue departure from gray** by **1.05** in both
brightness bands passed on both final banks in all 14
collections. The original median passed in nine. The
search reuses the same 14 collections, regardless of the
number of orderings.

The [recipe](sepia.py) multiplies the signed blue difference
after estimating the color from clear positives. A negative
blue difference becomes a little more negative. It restores
brightness, then forms the same two-point color curve. This
is tuned to one specific reference. It would be a poor
reason to change a different print without testing it.

### Try 16 new collections

We [fixed the rule](PROTOCOL.md#can-a-small-color-correction-rescue-sepia)
before rendering [512 fresh prompts](print-sepia.txt) with
new seeds. Each collection uses the same 32 attempts for
all four variants. The shorter two use just the first 24.
All variants share the game seed within a collection.
We also fit one exact control per collection. Score the
same 64 photos per bank, as before. Only the teachers
and training seeds are new.

To credit a gain require at least 12 joint successes,
a net gain of four or more and a one-sided exact paired
sign probability of at most 0.05, with all exact controls,
dose checks and wrong-print checks passing. Test the
24-render alternative against the original 32 only if
the same-price improvement qualifies. Other comparisons
help explain the result.

Fast uses only bank 1. Continuous applies the same estimate
directly to both final banks. Direct adds display conversion.
Game uses the trained filter on those two displays. Wrong
counts game fits passing another print on a bank. The unit
in the four success columns is a collection out of 16.

| Method | Renders | Fast | Continuous | Direct | Game | Wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact | 0 | 16 | 16 | 16 | 15 | 0 |
| Median | 32 | 16 | 16 | 16 | 15 | 0 |
| Blue only | 32 | 16 | 16 | 16 | 15 | 0 |
| Trim only | 32 | 16 | 15 | 14 | 13 | 0 |
| Both | 32 | 16 | 16 | 16 | 14 | 0 |
| Median 24 | 24 | 15 | 12 | 11 | 10 | 0 |
| Both 24 | 24 | 16 | 15 | 15 | 14 | 0 |

[Paired changes](results/sepia.json) in first-fit success
after training. Intervals are in percentage points. The last
column gives the one-sided sign probability.

| Change | Gained | Lost | Gain | 95% interval | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both vs Median | 0 | 1 | −6.25 | [−18.75, 0] | 1.0000 |
| Both 24 vs Median | 0 | 1 | −6.25 | [−18.75, 0] | 1.0000 |
| Both 24 vs Both | 1 | 1 | 0 | [−18.75, +18.75] | 0.7500 |
| Blue only vs Median | 0 | 0 | 0 | [0, 0] | 1.0000 |
| Trim only vs Median | 0 | 2 | −12.50 | [−31.25, 0] | 1.0000 |
| Both vs Trim only | 2 | 1 | +6.25 | [−12.50, +25.00] | 0.5000 |
| Both vs Blue only | 0 | 1 | −6.25 | [−18.75, 0] | 1.0000 |
| Both 24 vs Median 24 | 5 | 1 | +25.00 | [0, +50.00] | 0.1094 |

**The correction failed its test.** At 32 attempts
the median worked on 15 of 16 collections, the
correction on 14. Applying either estimate directly
passed all 16. Even on the first bank the forecast
had predicted no gain. At 24 attempts the corrected
rule again passed on 14. The first comparison failed,
so the smaller purchase did not qualify as a saving.

On the fifth collection **even the exact control
failed after training**. On the [two displays](results/sepia-subjects.csv)
the exact fit passed just 32 and 34 of 64 photographs.
Unwanted change exceeded the limit on every miss.
No misses came from the strength being too high or
too low. All paid fits used that same training seed.
On the [sixteenth collection](results/sepia-heldout.csv)
only 51 of 64 images passed for the corrected estimate,
one below the required number. There were no wrong
prints, and all dose checks passed. Keep these failures
when measuring first-try success.

At the same 24-render budget, the uncorrected median
passed just ten times. The correction gained five cases
and lost one, with a one-sided probability of 0.1094.
We had not named this comparison
as the decision about whether to reduce the price.
We therefore repeated it on new draws below.

The [development sweep](results/sepia-time.json) on saved
statistics took 12.17 CPU seconds. Rendering the
512 teachers took 4.81 CPU hours. Measuring
the colors took 25.9 seconds and reconstructing the
seven estimates and forecasts for each of the 16 new requests
took 0.43 seconds. Fitting the 112 games took
1992.1 seconds. The independent repeat of every
fit gave identical coefficients. Checking direct and trained
displays on both banks took 1031.3 seconds.

## Does the correction help if we can only afford 24?

**Keep both methods at the same price.** The difference
between 10 and 14 wins at 24 images looked promising.
We saw that result when we chose this follow-up. We
treated all 30 previous collections as development and
[set a new test](PROTOCOL.md#does-the-sepia-correction-help-at-the-same-lower-price).

We tried 16 subsets per collection at each smaller
budget, replaying the original estimates on banks 2 and 3
without training or rounding. At 24 renders, the median
passed on **327 of 480** subsets. The correction passed
on 423. Those subsets overlap. They do not count as
480 independent requests.

For the next test we drew 48 collections of **24**
subjects from the 512 previous descriptions, six per
category. Subjects can recur across collections.
Each photograph has new initial noise. Both estimates
use exactly the same 24 photographs in each collection.
This tests a fresh draw from the same prompt library.
The numerical reference and evaluation images are fixed.

Use the [frozen forecasts](results/capped-plan.json)
from the first photo bank. Fast, Continuous and Direct
use the same definitions as above. Trained 2 and 3
are game results on the two displays, with **Trained
both** as the primary outcome. Wrong counts passes on
a different print across the two banks. Missing a
usable estimate counts as failure.

For a win we require at least 36 of 48 successes, at
least five net gains, a one-sided exact paired sign
probability of at most 0.05, all 48 exact controls,
the dose checks and no wrong print. Check direct
application separately. [Repeat the comparison](README.md#compare-only-the-24-render-rules).

| Arm | Missing | Fast | Continuous | Direct | Trained 2 | Trained 3 | Trained both | Wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact | 0 | 48 | 48 | 48 | 48 | 48 | 48 | 0 |
| Median | 0 | 40 | 29 | 28 | 28 | 40 | 28 | 0 |
| Corrected | 0 | 45 | 40 | 40 | 37 | 47 | 37 | 0 |

The [paired test](results/capped.json) counts the corrections that helped and hurt on both displays, relative to the median. Gains and intervals are in percentage points.

| Arm | Gained | Lost | Gain [95% interval] | One-sided p | Controls? | Qualified? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 14 | 2 | +25.00 [+10.42, +39.58] | 0.00209 | Yes | Yes |
| Trained | 11 | 2 | +18.75 [+6.25, +33.33] | 0.01123 | Yes | Yes |

**The correction helped at the fixed 24-render price.**
The game went from 28 to 37 successful collections. The
correction gained 11, lost two and left 35 unchanged.
The paired gain was 18.75 percentage points [6.25, 33.33].
It passed the rule we set before the new renders. All
48 exact controls worked, all dose checks passed and
there were no wrong prints. The direct test passed too.
Applying the corrected estimate directly succeeded on
40 collections, three more than fitting it.

**The fast check saw too little of the gain.** It
predicted five net successes instead of nine for
training and twelve for direct use. It identified the
trained results on 36 median and 40 corrected collections.
For the direct result it got 36 and 43. We required at
least 45 for each method and an error of at most three
on the gain.

Using the two evaluation banks instead of the first one
brought the direct estimates closer to the game. Before
rounding, their decisions differed from the trained
displays on three collections per method. After display
rounding, they differed on four median and three corrected
collections. The two median methods both got 28 passes
on display but missed different collections.

This is a result for **one specific sepia target**. We
kept the earlier failure at 32 attempts. We cannot tell
from this test whether buying 24 is better than buying
32 or how the correction would behave on a new shade.

The [development sweep](results/capped-sweep.json)
took 14.5 CPU seconds. Rendering the
1,152 new images took 9.47 CPU hours.
Extracting the colors took 33.6 seconds,
and computing the forecasts for all 48 collections took
0.20 seconds. The 144 first fits took
2044.0 seconds. Direct and trained checks on
the two display banks took 1343.1 seconds.
A fresh replay of the game reproduced all exported weights.
[CPU accounting](results/capped-time.json) excludes this repeat.

## When should we reuse a print?

A new set of teachers is not a new request when the desired
shade stays the same. We already knew the scores of these
earlier filters. We [checked the exact weights](results/presets.json)
and counted each filter once. Each entry below gives passes
out of 64 on the second and third photo banks. Passing both
requires at least 52 on each with the usual coverage,
wrong-print and control checks.

| Original 32 renders | Direct sepia | Trained sepia | Direct cyan | Trained cyan |
| --- | ---: | ---: | ---: | ---: |
| Set 1 | 52 / 61 | 52 / 60 | 62 / 62 | 59 / 62 |
| Set 2 | 50 / 61 | 54 / 61 | 39 / 37 | 48 / 48 |
| Set 3 | 52 / 62 | 52 / 62 | 63 / 63 | 62 / 63 |
| Set 4 | 44 / 53 | 45 / 55 | 52 / 53 | 54 / 56 |

**Keep a tested filter for a repeat request.** Both set 1
filters, direct and trained, worked on both banks. We can
pay 32 renders once per tint. Eight identical requests at
32 renders apiece would have cost 256. The saved filter
needs no additional rendering or training to build the
slider. Generating the output image still costs the same.

Replaying that filter eight times gives no further evidence.
Choosing one at random is a different bet. Five of eight
direct filters and six of eight game fits passed, with
no wrong-print successes. The third set also passed all
four times. These checks do not establish that the same
filter can cover different requested shades.

[Compare eight particular shades](SHADES.md) or [reproduce the
preset calculation](README.md#reuse-a-print-or-teach-a-particular-shade).

## Can we collect a change that a color filter cannot express?

These two tests measure teacher acquisition. A [separate ink trial](PEN.md) then compares trained spatial filters. A separate AI reader chose
among purchased candidates before three other readers evaluated the
options. One useful teacher still needs two complete votes and a
distinct scene. Missing choices and unreadable images get no credit.

**Ink drawing.** The drawing must have visible contours in dark ink
on a light ground. A photograph with the color removed fails. We
compared the same 24 × 3 and 32 × 2 schedules as on the prints, for
96 renders per plan per panel. The [176 distinct edits](results/ink.json)
reuse the neutral scenes from the prints. The wider plan gives up
the third edit on the shared scenes to try eight additional scenes.

| Method | Useful choices, first / 16 | Second / 16 | Shared scenes with an option | Extra scenes with an option |
| --- | ---: | ---: | ---: | ---: |
| 24 × 3 | 13 | 12 | 18 + 15 | — |
| 32 × 2 | 14 | 12 | 17 + 15 | 4 + 4 |

Trying more scenes yielded **40** distinct scenes with an option
against 33. Ten new useful pairs entered, nine left. The final
selection went from **25 to 26** across 32 slots. The tie on the
second panel missed the requirement to improve on both. The
[fallback](results/rescue-ink.json) never triggered because all
four sets were complete.

**Stained-glass irises.** The [archived Anima examples](ANIMA.md#where-do-we-lose-useful-examples)
rarely showed the effect. We tried changing how much space the eye
occupies in a new experiment on SD-Turbo. We used two panels of
24 [adult portrait descriptions](portrait.py). Each description got
a head-and-shoulders view and a close view of one eye, with matched
description, seed and three positive cues. Each view required one
neutral and three edits, for 384 renders in total.

The panes must be visible **inside the anatomical iris** and divided
by dark outlines. Glasses, a decorative frame or ordinary sparkle
are insufficient. The crop itself cannot be hidden. In close-up the
reviewers can check gaze and surrounding features, but they cannot
check full-face identity. We reserved a gain of four useful slots
out of 32, no panel loss and more scenes with a useful option on
each panel as the threshold for trying more crops. This experiment
cannot measure whether an edit learned on one crop would work on
another.

**Closer framing did not supply the missing examples.** Across all
[288 candidates](results/iris.json) none showed the specified
change to two of the three readers. The selector chose one close
view and no portraits. No reader judged even one pair useful in
the independent check.

| Framing | Candidates | Same shot | Intact | Unknown | Useful slots / 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Portrait | 144 | 98 | 133 | 6 | 0 |
| Single eye | 144 | 101 | 109 | 23 | 0 |

Each column counts a majority on that question. Unknowns include
unreadable eyes or uncertain judgments. Counts overlap. The closer
view preserved the shot about as often and produced fewer intact
positives. All three cues missed the visibility test. I would stop
buying variations of these prompts on this generator. The first
thing to check on a different generator or with a localized edit
is whether it can produce even a few clear pairs.
