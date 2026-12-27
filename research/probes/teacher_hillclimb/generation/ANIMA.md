# Which paired checks improve the archived Anima selections?

[Experiment summary](../../../../docs/research/teacher-generation.md) · [Original study](../../../../docs/research/teacher-construction.md) · [Reproduce the measurements](README.md#recalculate-from-the-public-data)

The first comparisons concern **the examples used for teaching**. There
are five requests with 16 slots each. Two separate inspections compare
the same selection strategies. Each uses the same judgments for every
candidate in a comparison. They disagree on some images. A sixth
lighting request and two tests of lower quality scores are separate.
The [Vibe release replay](RELEASE_REPLAY.md) checks the shipped selector
and asks how much room for improvement remains if scenes are fixed.
The [color check](#what-can-we-learn-from-the-16-moonprint-teachers)
then tests a filter on archived displays. No Anima model was trained.

| Decision | Evidence |
| --- | --- |
| Which examples to change | Protect a pair a reader would keep. Under one reading this improved 30 to 35 useful pairs. The second reading went from 20 to 24. |
| Which image to inspect first | Check strong alternatives before weak incumbents. This saved 138 inspections on three replays while preserving every choice. |
| When to generate more | For the irises only three scenes in 16 could be filled with useful examples even with hindsight and every rejected image. |
| Whether to loosen a threshold | Keep the original checks. A few quality-only failures deserve a closer look. Eligibility for training remains untested. |

## What did each review select?

**Inspect a proposed replacement together with its neutral.** A
colored window can make a good picture and a bad teacher for light
projected *through* stained glass. Even a perfect light pattern fails
if the person or shot changes. This makes rating the positive alone
a weak check.

We had 236 admissible edits for 141 scenes across five earlier
collections. The original references and selections were known.
One AI session per concept group judged OFF and ON together.
It saw the requested effect but no prompt, score or prior grade.
Keep the existing teacher if the reader approves it. Otherwise,
admit only an approved alternative, respecting one teacher per scene.
Leave the remaining slots to the original choices. We
[locked the choices](https://github.com/HyperGAN/particle-sliders/commit/4b3037eb4daccb3eb43fadb573c9a3ca0d78fbb6)
before three other sessions per group judged all 236 pairs.

A useful vote requires a readable OFF below clear, a clear ON, a
matching subject and shot, and an intact positive. At least two
readers must each give a complete useful vote. The ceiling allows
hindsight on these same votes, one choice per scene up to 16.

| Useful teachers out of 16 | Original | One image at a time | Paired review | Synthetic rank | Ceiling |
| --- | ---: | ---: | ---: | ---: | ---: |
| Moonprint cyanotype | 7 | 7 | 7 | 6 | 7 |
| Gravity reversal | 7 | 8 | 7 | 8 | 8 |
| Stained-glass irises | 1 | 2 | 2 | 2 | 2 |
| Prismatic echoes | 6 | 6 | 6 | 6 | 6 |
| Stained-glass sunlight | 9 | 11 | 13 | 11 | 16 |
| **Across 80 slots** | **30** | **34** | **35** | **33** | **39** |

The [paired selection](results/anima.json)
changed eight slots. Six useful pairs entered and one left. The number
with matching subjects and intact positives went from 65 to 66.
Four of the five net gains came from sunlight. **One pair** separated
paired and individual review overall. The synthetic rank changed
37 slots to gain three. Its simpler scores-only version also got 33.

The gain persisted when each of the four sessions took its turn as
selector (+5, +5, +6, +6). Those rotations overlap. On the older
individual-image definition, paired selection moved from 25 to 29
clear examples and individual selection to 30. Of the 87 pairs in the
[earlier comparison](../../../../docs/research/teacher-construction.md), old and new paired
readings agreed on 77. Readers share a model family, and a paired
evaluation could favor a paired selector. These counts measure
example quality. The archived alternatives lack the complete inputs
for a matched native fit.

A separate [soft evening light request](results/evening.json)
had 486 attempts, 129 measured positives, 41 valid pairs and 18 valid
authored prompts. Individual review at the historical floor left the
original 16 in place. With the wider pool it changed one teacher.
Both sets had 14 useful pairs. The ceiling rose from 14 to 15.
A better pool alone does not guarantee a better selection.

## What did the fallback recover in the archive?

Divide the saved render budgets across two or three alternatives per
accepted start. Include every rejected neutral. Using 75% of the original
cost per concept and [512 possible orderings](results/replay.json),
two attempts filled all 16 slots 1,714 times out of 2,560, versus 1,536
with three. Three attempts succeeded on every ordering of cyanotype,
iris and sunlight and none of gravity or echoes. Two attempts gained
ground on the last two but gave up 27 complete cyanotype sets.

The [fallback](results/rescue-anima-lock.json)
kept **all** complete selections and spent the same 733 renders
across the five concepts. Starting from three attempts, it reached
1,986 complete sets, gaining 262 on gravity and 188 on echoes. With
incomplete sets worth zero, average useful pairs across the five
requests went from 17 to 21.19 of 80. If partial collections count
too, the [corresponding change](results/rescue-anima.json)
was 25 to 25.45.

At a different cost, 521 renders, two attempts on the first 32
admitted starts per concept yielded 823 complete sets. Fallback
reached 946. Useful pairs rose from 10.76 to 11.96 when only complete
sets counted, but fell from 21.72 to 21.00 if partial sets counted.
The fixed and flexible savings rules used about 479 and 506 renders,
respectively, with 19.65 and 21.80 useful pairs including partial
sets. Counting rejected neutrals, the full and fallback plans here
averaged 104.2 renders per concept. Fixed and flexible savings
averaged 95.8 and 101.2. The 512 orderings reuse the same
images. They tell us how sensitive the result is to order.

## When are 32 starts too few?

**Four of the five requests ran out of subjects.** The first
32 starts include rejected neutrals. Even with all three proposed
edits, only 14 Moonprint scenes, six gravity scenes, 13 iris
scenes and 13 echo scenes could qualify. Only sunlight had enough,
with 24. The [shorter collector](STREAM.md) reached 16 on all
512 sunlight orderings and none of the others.

We [replayed](results/stream-archive.json) two ways to continue.
First try one edit on each new admitted scene, then revisit
unsuccessful ones. Stop as soon as 16 scenes qualify. The more
expensive version also seeks an approval on six different scenes
from the earlier paired selector. It can exhaust the menu before
finding six. Iris and echoes had just three such scenes apiece.
Both goals were met in 1,536 of 2,560 replays. The table counts
whether we found 16 eligible subjects regardless of approvals.

| Stop when | Renders for five | Extra pair checks if reviewed | 16 eligible / 2,560 | Useful / 80, automatic | Useful / 80, reviewed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 32-start limit | 365.0 | 54.3 | 512 | 5.11 / 5.92 | 5.11 / 5.92 |
| 16 scenes qualify | 513.9 | 80.0 | 2,560 | 19.35 / 13.10 | 19.35 / 13.10 |
| Also seek six approvals | 763.2 | 149.9 | 2,560 | 26.46 / 17.34 | 27.46 / 18.34 |
| Entire archive | 981.0 | 236.0 | 2,560 | 33 / 22 | 36 / 26 |

Each pair of counts gives the earlier majority among eligible
pairs and the second majority from the wider inspection below.
Short sets count zero. Values are averages over the same orders.
The entire menu has one fixed outcome repeated for comparison.
The automatic column uses the agreement score on those purchases.
Seeking six approvals still incurs the checks even if we ignore
them at selection. Reviewed here means taking approved candidates
first, then breaking ties by score. It does not preserve incumbents.

**Are the best six really better?** At the first 16 eligible
scenes, a random six per concept would include 7.26 / 4.91
useful examples in expectation out of 30. The highest scores
gave **12.94 / 10.14**. Favoring the selector's approvals raised
that to **16.16 / 11.83**. The most expensive menu raised those
figures to 20 / 15 and 22 / 15. Under the first panel, ranking
alone put six useful examples together in only 0.10 of five
collections on average at first completion. Review raised that
to 0.34. Under the second panel the figures were 0.07 and 0.26.
Even the best six often include several poor examples.

The extra starts and checks were costed retrospectively on
known images. These figures measure teacher supply. They cannot
tell us what direction an Anima slider would learn.

## Can we afford the extra starts?

**A shared budget changes the answer.** The earlier extension
cost 514 renders on average. Yet it [fit inside 521](results/stream-caps.json)
only **61.1%** of the time. If five requests can share the
budget, try up to three edits on a scene before moving to the
next one. Stop on its first success. This had a much tighter spread in these
menus. Sunlight could finish cheaply enough to leave funds for
harder requests.

| Until 16 qualify | Mean cost | Max cost | All five within 521 | Useful at completion / 80 |
| --- | ---: | ---: | ---: | ---: |
| Extend the 32-start policy | 513.9 | 637 | 61.1% | 19.35 / 13.10 |
| One try before moving on | 517.5 | 661 | 59.5% | 18.81 / 12.61 |
| Up to two | 496.5 | 631 | 86.5% | 19.65 / 12.93 |
| Up to three | 498.9 | 536 | **99.996%** | 19.69 / 13.04 |

The last three plans can stop before 24 starts. Revisit any
unfilled scenes after running out of starts, respecting three
tries per admitted scene. The last column allows whatever cost
the run required. To compute the shared probability, draw one
of the 512 observed costs independently for each request and
sum. We counted every combination of those histograms. That
precision describes the replay alone. New prompts could easily
change the result.

**With a separate cap for each request**, more first attempts
can help. The columns below count complete sets out of 2,560
at each cap, then useful examples out of 80 at the last two
caps. The earlier 521 plan allocates 99, 122, 97, 103 and
100 renders in concept order. The 733 plan allocates 165,
118, 174, 107 and 169. Every short set earns zero.

| Order | 96 each | 521 split | 733 split | Useful at 521 | Useful at 733 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Extend the 32-start policy | 624 | 1,200 | 2,177 | 11.28 / 9.38 | 16.01 / 11.78 |
| One try first | **816** | **1,462** | 2,177 | 11.00 / 9.53 | 15.47 / 11.29 |
| Up to two | 625 | 1,234 | 2,177 | 12.03 / 9.38 | 16.32 / 11.61 |
| Up to three | 515 | 1,287 | **2,392** | 12.91 / 10.13 | 18.20 / 12.09 |

Immediate retries finished neither Moonprint nor iris in 512
orders under the 521 split. Even the best possible order costs
113 renders on iris, above its cap of 97. On Moonprint the
theoretical minimum is exactly its cap of 99. One try per
subject finished iris in 341 of 512
orders. Conversely, the previous fallback under the 733 split
filled only 1,986 sets but yielded **21.19** useful teachers by
the first panel, ahead of every early stop here. Reaching 16
leaves little opportunity to replace a weak example.

## Where do we lose useful examples?

A separate audit mixed all 236 valid pairs with 466 earlier
rejections. Three AI readers per group got different random orders,
with decisions and scores hidden. A pair needed two complete useful
votes. Two roles had no earlier exposure to these concepts in this
archive. The third had seen some of the earlier 87 pairs. Requiring
both new roles to agree gives a stricter check. Each cell below
counts the **most** useful teachers a perfect selector could find,
with at most one teacher per scene.

| Pool, each row includes the one above | Majority / 80 | Both new readers / 80 |
| --- | ---: | ---: |
| Original effect floor | 21 | 19 |
| Remove the effect floor alone | 29 | 26 |
| Also count low quality or match scores | 39 | 31 |
| Also count high OFF or nonpositive gain | 39 | 31 |
| Also count ambiguous structure | 45 | 38 |
| Everything, even explicit structural failures | 47 | 41 |

![Of 80 slots, 24 were useful selections, 5 more were available, 10 were excluded by quality or match, 8 by other checks and 33 lacked any useful proposal.](results/supply.svg)

The [702-pair audit](results/supply.json)
points to **two problems**. The scores can miss examples. Seven of
the ten extra slots at the third row were cyanotype. Yet even with
every rejection available, at least 33 slots would still have no
useful teacher. Stained-glass irises reached only 3/16. Rendering
closer views and checking eye visibility could matter more for that
request than another change in scoring.

These are new readings. They agreed with the earlier paired inspection
on 216/236 shared pairs (37 useful, 179 other). The earlier reference
alone passed 15 and the later one alone passed five. The resulting
valid ceilings were 39 and 29. Compare methods **within** a reading.
Do not subtract totals from different readings.

### What deserves another look?

Of the 207 pairs that failed only the quality or match checks, 43 still
had a passing match. Fourteen of those 43 were useful under the new
majority, compared with just 5/164 with a low match. None of the 702
recorded quality scores exceeded match. A low match always coincided
with low quality here. [Counting only the 43 extra pairs](results/overlap.json)
would raise the hindsight ceiling from 29 to 35 on the majority and
26 to 29 on the stricter reference. A passing visual inspection does
not establish safety for training. We kept every gate intact.

The [historical score](https://github.com/HyperGAN/anima-particle-sliders/blob/31f8d4ac993908b3b15f7f8aea5d1243abf300ab/research/vibe-regime/scene_score.py#L49-L50)
takes the worst of four terms. Two are the intactness scores at OFF
and ON. The other two are the match and the penalty for increasing
the estimated defect level. With the original
[0.30 span](https://github.com/HyperGAN/anima-particle-sliders/blob/31f8d4ac993908b3b15f7f8aea5d1243abf300ab/lumen_studio/study/working_score.py#L47)
an increase above 0.15 fails even if each image passes on its own.
This [reproduced all 702 quality scores](results/components.json).
Of the 43 quality-only failures, 39 failed solely on that increase.
The majority called all 39 intact, **25** matching and only **11**
useful. Those 11 would add at most five useful slots.

We then tested whether a reviewer could find enough missed examples
on separate requests to justify another inspection. In a private
archived request, the review fell short of the required five distinct
confirmed prompts. In the
[lighting request](results/light.json)
no pair failed on quality alone. Of 39 pairs failing both scores,
the reader recommended 11 and the reference confirmed six. All six
came from two prompts already covered by valid teachers. The valid
pool alone had 16 useful prompts under this new reading. We found
no case for a general change to either cutoff.

### How many pairs must someone inspect?

Start with the strongest alternative by ON score. A useful challenger can trigger
a check on the existing teacher. If the current teacher is also
useful, protect it. If the candidate is from a new scene, look for
a weak incumbent starting with the lowest score. Skip confirmed
scenes. Once 14 current choices are confirmed useful, make sure a
weak incumbent remains before inspecting another challenger.
A shortcut for three remaining alternatives on the same scene
never triggered here. Cache each answer so no one grades the same
pair twice.

The [chosen order](inspect_pairs.py)
gave exactly the same 16 choices in the same slots for every replay.

| Checks on the 236 valid pairs | Incumbents first | Challengers first | Hindsight minimum |
| --- | ---: | ---: | ---: |
| [Development, four readers](results/checks-dev.json) | 778 | 606 | 571 |
| [Separate replay, three readers](results/checks-test.json) | 544 | 406 | 386 |

That is a **25.4% reduction** on the second replay. Each reader saved
checks overall, although sunlight cost each reader three additional
checks. The lower bound uses the answers in hindsight. It counts the
smallest number of answers sufficient to certify a choice and cannot
be used to pick the next question. An actual reader may answer
differently in a shorter session.

A hard limit changes the tradeoff. With the original paired selector
and the new majority, full review took 166 checks and improved
20 → 24 useful slots. All four net gains were from sunlight. A
[cap of 16 per concept](results/limited.json)
used 74 checks but recovered only **one** of those four net gains.
A cap of 32 used 112 and recovered two. Neither cap recovers most
of the available improvement in this replay.

### Does it help to decide which question matters most?

In a later [print comparison](PRINTS.md#when-should-one-answer-be-enough)
we tried spending one answer at a time on the candidate most
likely to change the best available set. This allows a swap
without confirming both sides. We also [replayed it here](results/questions.json),
using the initial paired selector and the majority from the
702-pair audit. We already knew these evaluations. This is a
retrospective check on the same five requests.

| Method | Questions | Useful / 80 | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| Original | 0 | 20 | 0 | 0 |
| At most 16, protect incumbents | 74 | 21 | 1 | 0 |
| Check the original 16, allow unchecked replacements | 80 | 21 | 2 | 1 |
| Random 16, allow unchecked replacements | 80 | 20 | 3 | 3 |
| Choose each next question | 80 | 23 | 3 | 0 |
| Complete protected review | 166 | 24 | 5 | 1 |
| Check every eligible pair | 236 | 24 | 5 | 1 |

Adaptive review with 16 answers recovered three of the four net
gains from the full inspection. Complete review by both rules chose
the same sets. The random comparison is one ordering per request
with seeds 0 to 4 in name order and the common date seed 20261226.

## What can we learn from the 16 Moonprint teachers?

Moonprint asks for a cyanotype. A single color map can apply a
blue print to any displayed image. Here we can test what the
archive taught a small filter. We cannot test a change to the
underlying Anima generator. All the changes below happen on
images it already produced.

**Hold the examples fixed.** The historical and paired selectors
picked exactly the same 16 Moonprint pairs. Fit the
[photographic print model](PRINTS.md#what-the-slider-could-change)
on those 16, using a ridge fit and three seeds of the 192-update
game for each target. The desired color curve comes from different
images made on SD-Turbo. Only the exact teaching control gets the
numerical reference. An edit could fall short of that particular
shade of blue and still look like a cyanotype.

**Test on 64 different outputs.** We fixed 16 neutrals from
each of the other four Anima requests [before preparing the
targets](results/moonprint-plan.json). All 80 scene IDs and
seeds were different. Thirty-six of the 64 test IDs had also
been attempted in the original Moonprint collection, without
entering the 16 chosen pairs. The archive had already been seen
in the earlier selection experiments. The images are different
from the training images. This is a retrospective comparison.

The [numerical score](results/moonprint.json) requires a close
match on at least 52 of 64 displayed outputs, including eight
of 16 per group. The exact reference passed on all 64 at 1×
and none at zero, half or double. OFF was unchanged. As a
[separate check](results/moonprint-votes.csv), three AI readers
inspected 512 pairs each, with the methods hidden. Each inspected
method uses all 64 subjects. Game displays use the first seed.
The last column counts where the proposed average of 15 positive
transfers won and lost to each row on the same 64 displays.
A dash means that comparison was outside the plan.

| Target | Game / 3 | Game scenes / 192 | Ridge scenes / 64 | Useful displays / 64 | Mean won / lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact | 3 | 192 | 64 | 62 | 0 / 61 |
| Direct | 0 | 0 | 0 | 0 | 1 / 0 |
| Matched palette | 0 | 0 | 0 | 1 | 0 / 0 |
| Shift by one | 0 | 0 | 0 | — | — |
| Average of 15 positives | 0 | 0 | 0 | 1 | — |
| Average of 15 neutrals | 0 | 0 | 0 | 0 | 1 / 0 |
| Shared palette | 0 | 47 | 25 | 2 | 0 / 1 |
| Median filter | 0 | 0 | 0 | — | — |
| Ridge, 15 positives | — | — | — | 2 | 0 / 1 |
| Unchanged | — | — | — | 0 | 1 / 0 |

All three exact fits worked. The [observed targets](results/moonprint-parameters.csv)
gave no working fits, with either learner, and no other style passed.
The proposed average and matched palette each produced **one
useful display**, on the same scene. The shared palette passed
the numerical scene test more often yet produced just two useful
displays. The direct RGB change produced none. With the exact
curve the first game fit produced **62 useful displays**. The
filter could represent a useful print. These ways of estimating
it from the teaching pairs did not recover one.

## What if the reference blue is too pale?

Try [the two blues](results/cyanotype.html) side by side.
Download the HTML, open it offline and choose **Reference · game**
on the left. Choose **Six · least squares** or **Six · game** on
the right. Drag across the test pattern or try a local picture.
There is also a [Python example](README.md#try-the-cyanotype-on-an-image).

We have one archived Moonprint request. The original selector
had approved six of its 16 positives before this follow-up.
Take the median color of each of those six images in two
brightness bands. Take a second median across images. Fit
a line between these two colors and use it to recolor each
of the same 16 neutral images. The game and ridge regression
now see the same target rule. Neither learner has the reference
blue. The [selection](results/donors-plan.json) uses no votes
from the resulting prints.

We tested the same learned filters on the 64 previous Anima
outputs and on the [64 new SD-Turbo images](PRINTS.md#four-new-collections-per-tint).
We kept the four-dose reference check and required both
numerical and visual success on both banks. Each game row
counts all three training seeds. Each visual count uses the
first seed or the one ridge fit. Three AI readers per panel
rated the displayed pairs in a fresh shuffle. We required
a majority for a clear print on the same shot with an intact
result. The [full record](results/donors.json) includes
controls, paired wins and losses and the separate check of
whether selection helped.

| Training colors | Anima fits / 3 | Anima useful / 64 | Photo fits / 3 | Photo useful / 64 |
| --- | ---: | ---: | ---: | ---: |
| Exact curve | 3 | 51 | 3 | 56 |
| Earlier shared palette | 0 | 1 | 0 | 10 |
| Six neutrals | 0 | 0 | 0 | 0 |
| All 16 positives | 0 | 59 | 0 | 55 |
| Six approved positives | 0 | 63 | 0 | 59 |
| Ridge on approved colors | — | 63 | — | 59 |
| Unchanged | — | 0 | — | 0 |

**A convincing blue, with poor shade control.** Switching from
the shared palette to the six approved colors added 62 useful
Anima displays and 49 useful photo displays. Even the unfiltered
positives reached 59 and 55. Selection added four on each bank,
but no additional fits met the shade requirement. We cannot
credit the selector under the [original rule](PROTOCOL.md#can-six-reviewed-positives-supply-the-missing-color).

We also scored every six-image subset without fitting the game.
On continuous RGB with the curve applied directly the approved
subset matched the intended change on one Anima scene and two
photos. Of 8,008 subsets, 3,740 and 5,946 respectively did better.
This screen only measures closeness to the prescribed blue.
We kept the same six for all tests.

### Did the same reference get the same answer?

**No.** In two separate blind readings on Anima, we presented
the identical control images in different panels. We verified
all 64 pair hashes per control in the [repeat check](results/print-agreement.json).
The exact control had 62 useful displays in the first reading and
51 in the second. Eleven images lost their majority, none gained
one. That alone moved the control across the required 52. The
shared palette moved from two to one. The unchanged pictures
received zero in both.

The six approved colors gave **63 useful displays** in the
second reading. The individual readers gave 62, 63 and 63.
The game reproduced none of the 64 reference changes within
tolerance. Its median dose was 157% of the specified change,
with another 47% of the reference length in other directions.
The exact game had 96% and 4%, respectively. The observers saw
a stronger blue as a print. This rubric never asked which
blue they preferred.

We added the agreement check after seeing those archived
counts, before the judgments on the second bank. We retained
the original decision rule. An output can miss the prescribed shade and still
look like a cyanotype. A separate question is whether the faster solver
preserves those visual judgments.

### Can a cheap fit screen for a recognizable print?

Here it can. For the six approved colors **the ridge and game
majorities agreed on all 64 Anima images and all 64 photos**.
Each bank had one disagreement among 192 individual paired votes.
No displayed pair was identical between the two methods, so they
shared no votes. On photos all three readers called the game
useful 59 times. The ridge counts were 59, 58 and 59.

Under independent sampling of subjects within a bank, zero
disagreements in 64 puts the one-sided 95% upper bound at 4.57%
for each bank separately. That clears the five-point agreement
screen for this example. It conditions on the readers, images,
rubric and fixed filters. Both sets of judgments came from the
same AI model family. The variation on the identical reference
images gives a reason to repeat borderline decisions with people.

The colors still differed. On photos the game had a median dose of
171% and spill of 31%. Ridge gave 141% and 26%. For a preview
of this stronger blue I'd start with the direct curve or the cheap
fit and check the shade. To match a known target, keep the target
curve itself. These observations cover one request and two input
banks.

## Can SD-Turbo supply the color?

Suppose a second generator can make useful teaching examples
with one forward pass per prompt. Can a slider learn their
color and apply it on Anima?

We took each of four disjoint **32-render** SD-Turbo
collections, one cyanotype proposal per subject. We kept
automatically graded clear examples and used the two-band
[estimator](README.md#estimate-a-print-directly-from-example-images).
We reused the [chart fits](PRINTS.md#can-a-game-learn-from-those-unpaired-examples)
on that estimate, the neutral controls and the reference.
The three [additional controls](results/transfer-plan.json) learn
on exactly the same 16 charts and seeds, with color estimated
from all 16 Anima positives, the six approved ones, or the
first 16 SD-Turbo positives without grading. The last compares
the same number of source images as the full Anima selection.
Acquiring the Anima images took extra renders and selection.

We [pinned the maps](results/transfer-lock.json) before applying
them after generation on the same **64 Anima
outputs**. Only seven other distinct scene IDs remain in those
pools. This [recheck](results/transfer.json) can describe what
these maps do on a familiar bank. It cannot provide a new
Anima request. The numerical target uses other SD-Turbo images
and the same form of estimator, which gives these transfers
an advantage on that measure.

**We scored every fit on all 64 test images.** For the blind check
only, each collection gets 16 different subjects, four from
each source. Three new votes per displayed pair, with reuse
only for pixel-identical pairs on the same subject, give the
64 visual outcomes per row. Comparing each method with the
first game seed of the 32-render plan, the last column counts
how often that plan alone was useful and how often it alone
missed. The direct map skips training. The archived colors stay
fixed across four blocks of training seeds. A difference between
visual blocks could come from the examples, the seed or which
subjects were assigned. The overall comparisons pair methods on
each subject.

| Source | Fits | Passes per collection | Useful / 64 | Useful per collection | 32 graded won / lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact color | 6/12 | 1, 1, 2, 2 | 50 | 11, 12, 15, 12 | 3 / 6 |
| All 16 Anima positives | 0/12 | 0, 0, 0, 0 | 56 | 13, 14, 16, 13 | 1 / 10 |
| Six approved Anima positives | 0/12 | 0, 0, 0, 0 | 63 | 15, 16, 16, 16 | 0 / 16 |
| First 16 SD-Turbo positives | 0/12 | 0, 0, 0, 0 | 21 | 0, 13, 8, 0 | 27 / 1 |
| 32 SD-Turbo positives, graded | 2/12 | 0, 0, 2, 0 | 47 | 11, 14, 9, 13 | — |
| 32 SD-Turbo neutrals | 0/12 | 0, 0, 0, 0 | 0 | 0, 0, 0, 0 | 47 / 0 |
| 32 graded, direct map | 1/4 | 0, 0, 1, 0 | 48 | 12, 16, 7, 13 | 5 / 6 |
| Unchanged | — | — | 0 | 0, 0, 0, 0 | 47 / 0 |

The transfer [missed its requirements](PROTOCOL.md#can-a-print-learned-on-a-different-generator-help-on-anima).
Even with exact colors, only **6 of 12** fits met the numerical
test on Anima. With 32 graded examples, only two did, both
from the third collection. This was also the only collection
where applying the estimated color directly met the test.
None of the maps passed for the other style.

**For recognizable cyanotypes, keep the six approved Anima
examples.** They gave 63 useful displays on these 64 subjects.
The larger graded SD-Turbo plan gained 26 over its smaller
ungraded counterpart, but fell 16 short of the six Anima examples.
That comparison changes both the size of the pool and the grading.
The 32 neutral images produced zero useful displays. Even the
exact control fell two short of the required 52.

The game and the direct map from 32 graded examples agreed
on 53 of 64 subjects, with **five wins and six losses** for
the game. All 512 displayed pairs were distinct. A quick direct
preview gave a similar total here, but it missed eleven
individual decisions. The third collection, closest to the
numerical target, also had the fewest useful displays for both
versions. Shade accuracy and recognition answer different
questions.
