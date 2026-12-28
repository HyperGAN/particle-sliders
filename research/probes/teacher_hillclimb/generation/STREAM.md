# Can six examples set the direction for a slider?

[Main results](../../../../docs/research/teacher-generation.md) · [Run the collector](README.md#collect-one-subject-at-a-time) · [Replay the test](README.md#repeat-the-24-start-test) · [Decision rules](PROTOCOL.md#can-fewer-examples-define-the-direction)

**Picking six by rank helped on blue prints. Every outline
failed.** At the same price, the six best pairs gave 150
successful fits on 160 blue-print requests. Using all 16
gave 86 and choosing six at random gave 81. On the other
160 requests the game couldn't learn the outlines even
from exact examples. This failed our control. We kept the
collection rule for a [test that changed how we taught the
same filter](RECOVERY.md).

## Why keep 16 if only six set the direction?

Suppose you want colored trails around a moving shape. A blue
shadow can receive a good color score. If several of the 16
teachers show a shadow inside the shape, their median can pull
the edit inward. Strong examples on different scenes tell us
**which** change recurs. A larger group can still help decide
**how much** of the change to ask for.

1. Buy a neutral and one proposed edit on each new subject.
   Stop as soon as we have both **24 starts** and **16 eligible
   subjects**. Continue up to 32 starts if necessary. If still
   short, retry failed edits once in order. Count every render,
   including rejected ones.
2. Choose the usual 16 with the [agreement score](SEARCH.md#what-the-ranking-learned).
   Preserve the bonus for covering different views. Set the bonus
   aside when picking the six highest-scoring edits within the 16.
3. Estimate one linear filter from each selected pair. Use the
   component-wise median of the **six** to set the direction.
   On all 16 chosen neutral scenes, measure how large a change
   each of the 16 filters makes. Scale the median toward the
   75th percentile of those lengths, within 0.5–1.5 times its
   own length.
4. Apply the resulting filter to the same 16 [gray textures](GEOMETRY.md#what-if-we-vary-the-neutrals-used-in-training)
   on every request. Teach the released game those 16 pairs,
   once. The original paid pictures identify the transformation.
   The textures give the fitter a wider range of edges on which
   to learn it.

This construction assumes a common filter can express the
desired edit. Every input to selection and estimation comes from
the paid prefix. A new subject can change even the distance used
to compare filters. The collector excludes the features of every
unbought subject. The [tests](test_stream.py) also replace unseen
measurements with invalid numbers. We [replayed](results/stream-callbacks.json)
all 400 stopped collections through the public callbacks,
including 80 with coarse grades. The purchases and chosen pairs
matched. Using actual RGB pixels in place of feature products
changed the coefficients by less than 2 × 10⁻¹³.

![The first cyanotype win. Using the top six moved this fit from zero to all 64 drawings passing.](results/direction-cyanotype.png)

This is the first cyanotype request where the change turned
a drawing-bank failure into a success. Look at the light
center. All 16 got the strength closer on this drawing, but
introduced **17.7% unwanted change**. The top six cut that
error to **6.6%**, below our 15% limit.

![The first outline request. Both fits miss all 64 drawings.](results/direction.png)

There was no equivalent win for outlines. On the first
request both fits missed on all 64 drawings. In this example
both leave about a quarter of a target's worth of unwanted
change. [Inspect any request](README.md#repeat-the-24-start-test)
by supplying its seed.

## Why start at 24?

We used the cheap fit to search the [old development draws](results/stream-dev.json).
At exactly 32 starts with one edit each, the all-16 rule passed
277 times. Selecting six for direction reached 317, including
all the complete requests. Several other variants tied, including
the median on four. We kept the larger of those two subsets
and tried requiring fewer starts. A missed slot still failed
the whole request.

| Minimum starts | Mean renders | Targeted / 320 | Coarse / 320 |
| ---: | ---: | ---: | ---: |
| 16 | 44.61 | 314 | 276 |
| 20 | 46.31 | 315 | 278 |
| **24** | **50.21** | **315** | **288** |
| 28 | 56.53 | 317 | 294 |
| 32 | 64.11 | 319 | 299 |

These runs used the selected drawings as training inputs. We
required 98% overall and at least 30/32 in every condition with
targeted review. We also required 90% overall with the coarse
check. The cheapest eligible schedule cleared the latter by the
narrowest possible margin. Coarse grading sees a rough color
score. Targeted review also looks for color where the effect
should occur.

## A fresh comparison at four prices

We [fixed all 3,200 attempts](results/stream-plan.csv) before
training. The 320 fresh draws include 32 per combination of
effect and prompt condition. The two tasks and evaluation
image banks are shared with the earlier comparisons. We kept
the 0.20.1 game, the same 128 updates, training seed and the
same 16 textures across all arms of a draw. Changing from
the full 16 to a random or ranked six at the stopped price
keeps the purchases and selected pairs exactly the same.
The scale target also stays fixed. The limit on rescaling
can still affect the final length.

**The same raw 1× fit must work on both banks.** It has to
pass on 52 of 64 drawings, including at least eight of each
framing, and independently clear the same threshold on 64
photographic inputs. These are the second set of photographs
reduced to grayscale, with the same mathematical changes
applied. The test measures reproduction of the drawing
operators on new shapes. Learning from prompted photographs
is a [separate experiment](PRINTS.md).

The [game counts](results/stream.json) are out of 320. Renders
are mean purchases. Limited counts how often the desired strength
would have required more than a 1.5× stretch or more than halving
the median. Fast is joint success of the cheap solver on the two
test banks. Both at 10% tightens the original 15% tolerance for
unwanted changes on the game outputs.

| Collection and direction | Renders | Short | Limited | Fast | Drawings | Photos | Both | Both at 10% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact | — | 0 | 0 | 320 | 157 | 160 | 157 | 94 |
| Full · 16 | 96.00 | 0 | 0 | 320 | 142 | 157 | 140 | 36 |
| Full · top six | 96.00 | 0 | 0 | 320 | 146 | 158 | 144 | 41 |
| Ten retries · 16 | 74.00 | 0 | 3 | 316 | 139 | 156 | 138 | 38 |
| Ten retries · top six | 74.00 | 0 | 0 | 320 | 148 | 160 | 148 | 45 |
| 32 starts · top six | 64.03 | 0 | 0 | 319 | 148 | 159 | 147 | 55 |
| Stop · 16 | 49.89 | 0 | 24 | 237 | 86 | 116 | 86 | 13 |
| Stop · random six | 49.89 | 0 | 32 | 201 | 83 | 101 | 81 | 12 |
| Stop · top six | 49.89 | 0 | 1 | 317 | 151 | 157 | 150 | 58 |

**The exact control misses half the task.** All 157 joint
successes were cyanotypes. No game fit on the fixed textures
passed either bank for prismatic outlines at 1×, even when
we supplied perfect targets. The fast fit passed the exact
control **320 times**. No wrong effect passed the game test.
Our minimum of 31 clean successes per group of 32 was out
of reach. Zero losses in a group where both methods fail
cannot establish that a cheaper collection works.

### What changes when we stop?

The table compares the stopped top six with each alternative
on the joint outcome. Positive values favor stopping with the
ranked six. The interval uses 10,000 paired resamples within
effect and prompt condition. Worst is the smallest net change
among the ten cells. The final column is a separate one-sided
95% upper bound on the probability of losing a request. It
ignores wins. Changes and bounds are in percentage points.

| Alternative | Wins | Losses | Change [95% interval] | Worst | Loss bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full · top six | 9 | 3 | +1.88 [0, +4.06] | 0 | 2.92 |
| Full · 16 | 13 | 3 | +3.12 [+0.94, +5.62] | −3.12 | 2.92 |
| Ten retries · top six | 6 | 4 | +0.62 [−1.25, +2.50] | −3.12 | 3.42 |
| Ten retries · 16 | 14 | 2 | +3.75 [+1.56, +6.25] | 0 | 2.38 |
| 32 starts · top six | 5 | 2 | +0.94 [−0.62, +2.50] | −3.12 | 2.38 |
| Stop · random six | 69 | 0 | +21.56 [+17.81, +25.31] | 0 | 0.93 |
| Stop · 16 | 64 | 0 | +20.00 [+16.56, +23.75] | 0 | 0.93 |

At the stopped price, ranking changed **64 losses into
successes** against all 16 and 69 against random selection.
All of those changes were on the cyanotype task. The ranked
six also ran into the limit on rescaling far less often.
Only one collection needed more adjustment than the rule
allowed, compared with 24 for the full 16 and 32 for a
random six.

Against ten retries using 16 pairs, the proposed rule saved
**32.6% of renders**. Against ten retries using the top six,
the photo count fell from 160 to 157, with a lower bound
of −2.19 points. That misses the two-point margin even
apart from the failed controls. Neither a price cut nor a
general ranking improvement earns credit on this test.

### Does the result need targeted feedback?

On the first eight draws per cell, repeat the comparison with a
rough color check. These counts are out of 80. The same price
includes any recovery attempts. Coarse feedback can change retries
on the ten-retry plan and the selected teachers on either plan.

| Collection and direction | Renders | Short | Limited | Fast | Drawings | Photos | Both | Both at 10% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ten retries · 16 | 74.00 | 0 | 1 | 73 | 33 | 38 | 33 | 9 |
| Ten retries · top six | 74.00 | 0 | 3 | 77 | 34 | 38 | 34 | 15 |
| Stop · 16 | 49.42 | 0 | 6 | 55 | 20 | 28 | 20 | 3 |
| Stop · top six | 49.42 | 0 | 1 | 71 | 34 | 36 | 34 | 16 |

At the stopped price the six beat the 16 by **14 wins to
zero losses**. Switching from ten retries with 16 to stopping
with six produced three wins and two losses. With only eight
draws per group, a single net loss amounts to 12.5 points.
The result tells us little about the safety of a price cut.

### Could the cheap test see the full effect?

We first predicted joint success using the original drawings
and the **first** photographs. The game was tested on those
drawings and the **second** photographs. The price comparison
uses the stopped top six against the ten-retry plan with all 16.
Direction only keeps the same stopped collection on both sides.
We also tried carrying over 24 earlier training errors from
requests with similarly strong edits. In each simulation the
same error affected both sets of test images.

The last column asks if the whole interval for the discrepancy
fits inside ±5 points. Predictions and changes are in percentage
points.

| Change | Estimator | Predicted | Observed | Observed minus prediction [95% interval] | Within five? |
| --- | ---: | ---: | ---: | ---: | ---: |
| Price and direction | Matched errors | +0.16 | +3.75 | +3.59 [+1.33, +6.09] | No |
| Price and direction | Fast | +0.31 | +3.75 | +3.44 [+1.25, +5.94] | No |
| Direction only | Matched errors | +28.74 | +20.00 | −8.74 [−12.55, −4.86] | No |
| Direction only | Fast | +25.00 | +20.00 | −5.00 [−9.06, −0.94] | No |

## Does a small pilot on the same inputs do better?

Once every method teaches on the same gray patterns, there is a
simple way to mimic training. Fit the actual game **40 times**.
For each fit, record the difference between its coefficients and
the fast ridge solution. To test a new idea, fit ridge and add
each of the 20 recorded errors for that edit in turn. Ask what
fraction of these 20 simulations passed on both drawings and the
first bank of photographs.

We used the first four upper-quartile fits from each of the ten
groups in the earlier texture experiment. We
[specified this check](PROTOCOL.md#can-40-games-predict-the-next-1280-on-the-same-textures)
while training was running. We had already seen the acquisition
plans and initial fast forecasts. We repeated the 40 games for
timing and to check that they gave identical exports. We saved
[the predictions](results/pilot-forecast.csv) before scoring
the four methods on the 320 new requests.

Each row measures the benefit of stopping with the top six over
another procedure, in percentage points. Error is game minus
forecast. The first 95% interval resamples only the 320 new
requests. The second also resamples the 40 pilots, keeping a
shared set of training errors across every new request using
the same edit. Both intervals must fit inside ±5 points in all
three rows. The last column counts how many changes in pass
status the majority of simulations called in the right direction.
A method needs 11 of 20 votes to count as a predicted success.

| Compared with | Game gain | Pilot gain | Error | Fixed pilot | Resample both | Changes called |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ten retries · 16 | +3.75 | −7.89 | +11.64 | [+8.64, +14.81] | [+7.58, +15.97] | 1/16 |
| Stop · 16 | +20.00 | +18.16 | +1.84 | [−1.72, +5.38] | [−2.78, +6.56] | 24/64 |
| Stop · random six | +21.56 | +16.83 | +4.73 | [+1.30, +8.23] | [+0.23, +9.56] | 22/69 |

The pilot predicted the wrong sign for the price change.
It came much closer on the two selection comparisons, but
missed most individual changes and no row cleared both
interval checks. An error borrowed from another request
can look plausible on average while missing which fits are
near the threshold. We later tried [starting each actual fit
and measuring its own error](RECOVERY.md).

## What if the right color lands in the wrong place?

A reader can see a green glow and still miss that the wrong
area is glowing. To separate those signals, we designed
[four new requests](PROTOCOL.md#what-if-most-of-the-edits-put-the-right-color-in-the-wrong-place).
Put amber on the light subject's interior or on its rim. Put
green on a displaced copy outside it or on the rest of the
dark background. Each request has a specific wrong answer
that uses the same color.

For each purchase we took one of 128 grayscale SD-Turbo images
and simulated the edit. With **common** proposals, the main
color landed on the desired area two times out of three in
expectation. With **rare** proposals, one time in three. We
gave the reader a **90% chance** of answering the location
question correctly. This is an assumption about a reviewer.
Real prompts could fail differently and real reviewers could
do worse.

We kept the 24-start policy and the same trained ranking.
The original and proposed methods start from the same chosen
16 pairs. **Prefer a yes on location** when picking the six
and break ties by rank. Then also use the lengths of **those
six** filters to set the amount. As before, measure each
length across all 16 neutral scenes. Two controls degraded
the reviews before selection by shuffling them among eligible
paid edits or by checking only intensity. We [replayed](results/region-callbacks.json)
all 800 distinct collection and grading combinations against
the original pixels.

![The four requested regions and game fits for the first rare example of each.](results/regions.png)

Each row uses the first rare draw for that request. We applied
the saved filters to a common drawing for comparison. The
labels summarize the two full banks. [Show another draw](README.md#repeat-the-24-start-test).

Each of the next rows uses 20 draws per request and frequency.
The fast column counts joint successes predicted before training.
The remaining columns show the game at 1×. Common and rare count
joint successes within each frequency. Wrong area counts passes
of the partner effect on **either** bank. Intervals resample
whole draws within each of the eight groups, 10,000 times.

| Direction and scale | Fast / 160 | Common / 80 | Rare / 80 | Drawings | Photos | Both | Wrong area |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact | 160 | 0 | 0 | 0 | 0 | 0 | 0 |
| All 16 | 80 | 2 | 0 | 2 | 9 | 2 | 6 |
| Top six, all lengths | 112 | 2 | 2 | 4 | 17 | 4 | 2 |
| Reviewed six, all lengths | 119 | 2 | 2 | 4 | 20 | 4 | 1 |
| Reviewed six for both | 143 | 6 | 3 | 9 | 18 | 9 | 1 |
| Shuffle the reviews | 78 | 0 | 0 | 0 | 4 | 0 | 11 |
| Check intensity alone | 80 | 2 | 1 | 3 | 6 | 3 | 6 |

| Comparison | Wins | Losses | Gain in points [95% interval] | Worst cell | Change in wrong passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both vs top | 5 | 0 | +3.12 [+0.62, +5.62] | 0 | -1 |
| Change ranking alone | 0 | 0 | 0 [0, 0] | 0 | -1 |
| Change strength too | 5 | 0 | +3.12 [+0.62, +5.62] | 0 | 0 |
| Top vs all 16 | 2 | 0 | +1.25 [0, +3.12] | 0 | -4 |
| Both vs shuffled | 9 | 0 | +5.62 [+2.50, +9.38] | 0 | -10 |
| Both vs intensity | 6 | 0 | +3.75 [+1.25, +6.88] | 0 | -5 |

**Even a perfect filter failed all 160 times.** The
[fast estimate](results/region.json) suggested 31 extra
successes for reviewing both direction and strength. The
game gained five. None of those five changes was among the
ones the cheap test predicted correctly. On these examples
we cannot infer that sorting the proposals by the right
location fixes the slider. Teaching the right filter on
these textures was itself a problem.

## Should the same six set the strength on the other two edits?

Keep every purchase and the same 16 selected pairs in the
[24-start comparison](results/stream.json). As above, give
the clearest reviews priority over the old rank and set
the strength using those six lengths alone. Compare with
the old top six, which measured strength across all 16.
**Both at 10%** uses the stricter unwanted-change limit.

| Checks | Bank | Original | New | Wins | Losses | Gain in points [95% interval] | Worst cell |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Targeted / 320 | Both | 150 | 144 | 0 | 6 | −1.88 [−3.44, −0.62] | −9.38 |
| Targeted / 320 | Drawings | 151 | 145 | 0 | 6 | −1.88 [−3.44, −0.62] | −9.38 |
| Targeted / 320 | Photos | 157 | 155 | 0 | 2 | −0.62 [−1.56, 0] | −3.12 |
| Targeted / 320 | Both at 10% | 58 | 35 | 1 | 24 | −7.19 [−10.00, −4.69] | −21.88 |
| Coarse / 80 | Both | 34 | 32 | 0 | 2 | −2.50 [−6.25, 0] | −12.50 |
| Coarse / 80 | Drawings | 34 | 32 | 0 | 2 | −2.50 [−6.25, 0] | −12.50 |
| Coarse / 80 | Photos | 36 | 35 | 0 | 1 | −1.25 [−3.75, 0] | −12.50 |
| Coarse / 80 | Both at 10% | 16 | 12 | 2 | 6 | −5.00 [−11.25, +1.25] | −37.50 |

**Keep the original rule on these two tasks.** The change
lost six joint successes on the targeted checks, all on
cyanotype, and the lower bound fell below −2 points.
It also lost ground when we asked only about intensity.
No competing effect passed. The original failures on
perfect outlines still rule out a general recommendation.

The [forecast](results/six.json) was close enough on the
average change at the usual 15% tolerance. Its error interval
was +0.31 to +3.75 points on the targeted checks. It missed
all six actual changes. Even a forecast that answers the
pricing question can be poor at picking individual winners.

## How many judgments does a location edit need?

On the old 256 development requests we tried [16 ways](results/modes-dev.json)
to summarize a group of similar changes. With the fast solver
the best passed **239**, versus **219** for reviewing every
eligible pair. It set both direction and size from up to six
of the strongest changes in the selected group. The remaining
problem came earlier. Ten of its 17 misses had at least one
correct example available and **none among the chosen 16**.

Here is the first new request where the interior is rare. The
collector buys 24 neutral images and 24 edits. Of those edits,
21 are eligible and four land on the interior. Rewarding
agreement with the other examples removes all four. Once
they are gone, the review cannot bring them back.

![The four correct interior changes, the three kept without the direction bonus and the four judgments that select them.](results/mode-selection.svg)

**Remove just the bonus for agreement when choosing the 16.**
Retain the ordinary intensity, quality and diversity checks.
Fit a filter to each paid pair, compare their angles across
the chosen subjects and divide them into two groups. Ask about
the most representative example of the larger group, then
alternate groups while both have unasked examples. Stop when
one group has three votes. This takes at most five checks. In
the example, a no on a rim proposal is evidence for the interior.

This shortcut requires **exactly two** competing answers.
A rejection in an open-ended task doesn't pick the right one.
We fixed the [additional comparison](PROTOCOL.md#can-ranking-throw-away-a-correct-minority-before-review)
after the development screen and before measuring the new
320 requests. The full and sparse methods share all **15,410
renders**. The [plan](results/modes-plan.csv) lists the first
judgment through the last and each forecast. The example is
[reproducible](README.md#ask-up-to-five-questions).

**Lost all** counts when selection dropped every correct
example despite buying at least one. **Fast** predicts joint
success on drawings and the first 64 photos. Common, rare
and both count actual joint success with the second 64 photos.
**Wrong** counts a pass for the competing region on either
test. Exact uses the reference directly.

| Choice | Checks | Max | Lost all | Fast | Common / 160 | Rare / 160 | Both / 320 | Wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact | – | – | – | 320 | 0 | 0 | 0 | 0 |
| Full review | 6211 | 24 | 0 | 272 | 6 | 7 | 13 | 3 |
| Use votes directly | 1115 | 5 | 16 | 150 | 2 | 1 | 3 | 11 |
| Group with agreement | 1115 | 5 | 16 | 297 | 0 | 5 | 5 | 1 |
| Group without bonus | 1071 | 5 | 0 | 316 | 0 | 6 | 6 | 0 |

**We rescued the minority in selection. The game still
couldn't learn the locations.** Dropping the direction
bonus brought the count of complete selection losses from
16 down to zero. Asking up to five questions needed 1,071
answers instead of 6,211, an 82.8% cut. The fast solver
predicted **316 of 320** successes, the fixed training
setup gave **six**. Even the [exact control](results/modes.json)
failed every time. None of the four comparisons qualified.

The next table measures changes in joint success for the
actual game. A positive change in wrong passes is worse.
The last column measures how much the gain differed from
its prediction. We required the entire interval in ±5
points. Each comparison missed.

| Comparison | Wins | Losses | Gain in points [95% interval] | Worst cell | Change in wrong passes | Game − forecast [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Group vs full | 3 | 11 | −2.50 [−4.69, −0.31] | −10.00 | -2 | −10.31 [−14.38, −6.25] |
| Group vs direct | 4 | 2 | +0.62 [−0.62, +2.19] | −2.50 | -10 | −45.31 [−49.38, −41.25] |
| No bonus vs full | 3 | 10 | −2.19 [−4.38, 0] | −10.00 | -3 | −15.94 [−19.69, −12.19] |
| No bonus vs group | 3 | 2 | +0.31 [−0.94, +1.56] | 0 | -1 | −5.62 [−8.44, −2.81] |

| Review strategy | Independent | All right | All wrong | 90/10 mixture |
| --- | ---: | ---: | ---: | ---: |
| Full review | 272 / 13 | 303 / 5 | 7 / 309 | 273.4 / 35.4 |
| Use votes directly | 150 / 146 | 152 / 146 | 132 / 171 | 150.0 / 148.5 |
| Group with agreement | 297 / 17 | 300 / 14 | 13 / 305 | 271.3 / 43.1 |
| Group without bonus | 316 / 3 | 319 / 0 | 1 / 319 | 287.2 / 31.9 |

Here each pair gives **successes / wrong locations**
for the fast solver alone, now with the same photos as
the game. Its independent-error counts still match the
original forecasts. Changing the photos cannot explain
the difference.

If readers share the same misunderstanding, an apparently
accurate 90% review can mean that **every answer is wrong
on one request in ten**. Without the agreement bonus that
takes the expected wrong answers from three to about 32.
These are simulated error patterns. We have no estimate
of how often real readers share a mistake.

## Is a fourth or fifth yes worth waiting for?

The first three votes are unanimous on 226 of the 320 saved
requests. There is no reason to wait on those. For the rest
we [tested a second budget](PROTOCOL.md#should-we-buy-more-votes-if-the-first-three-disagree).
With the same ordering and grouping, stop at a **lead of three**
or **five votes for one group**, whichever comes first. The
longest possible sequence is nine questions.

We can measure what voting errors cost without training on every
possible sequence. Votes only choose between two fixed groups.
Save the first fit and train [the other group](results/dispute-plan.csv)
with the same textures and seed. Try all **512** possible patterns
of mistakes across nine ordered examples. Use the simulated
location of each individual example, even if it contradicts its
own group. Only one request had such a conflict among those nine.
Charge only the questions asked before stopping.

These are **expected percentages** on the same requests. We
applied the probability of each answer pattern to the outcomes
of the two game fits. Each of nine distinct readers sees one
question at most. In the last two rows, each reader always gives
the right answer for this request or always gives the wrong one.
The three readers take turns. For either budget a pass requires
success on both banks. The question counts are means.

| Assumed accuracy | Distinct readers | Joint at five | Joint at nine | Wrong at five | Wrong at nine | Checks at five | Checks at nine | Over five |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 80% | 9 | 1.77% | 1.83% | 0.51% | 0.22% | 3.64 | 4.57 | 23.19% |
| 85% | 9 | 1.83% | 1.86% | 0.23% | 0.07% | 3.48 | 4.14 | 14.82% |
| 90% | 9 | 1.86% | 1.87% | 0.07% | 0.02% | 3.32 | 3.72 | 7.53% |
| 95% | 9 | 1.87% | 1.87% | 0.01% | 0.00% | 3.16 | 3.34 | 2.31% |
| 90% | 3 | 1.82% | 1.82% | 0.24% | 0.24% | 3.36 | 4.00 | 18.23% |
| 90% | 1 | 1.69% | 1.69% | 0.87% | 0.87% | 3.01 | 3.02 | 0.31% |

On **314 of 320** requests, neither of the two game fits
worked. Even a perfect vote could only recover the
remaining six. At 90% independent accuracy the longer
vote added just **0.012 points** [0.004, 0.023] at
0.40 more checks per request. The [fast solver](results/dispute.json)
put the gain at **0.662 points** [0.656, 0.667] and
reduced wrong locations from 0.85% to 0.19%. The exact
control rules out a recommendation from this trial.

The distinction matters for cost. Asking another reader
is worthwhile only when the two learned edits leave a
meaningful choice. We [repeated the vote analysis](#does-the-same-vote-help-with-adaptive-training)
on filters taught using adaptive examples.

## Does the same vote help with adaptive training?

On [two later sets](RECOVERY.md) the game could learn the
exact locations. We went back to those **same 320 requests**
and the same 24-start purchases. We already knew which
first fits had worked. This follow-up asks how much a
different sequence of votes could have changed.

We [fixed the other choice](results/reconsider-plan.csv)
for each request, then fitted that group alone with the
same seed and adaptive teaching. Both groups get their own
training images based on their own estimates. With those
two fits we can price the same 512 sequences of errors as
before, without retraining for each sequence. The original
fits and exact controls all count. Full review would cost
6,089 judgments.

The table shows [expected outcomes](results/reconsider.json)
at each vote budget. The last two rows assume that a reader
consistently understands or misunderstands a given request.
Intervals keep those assumptions fixed. The photographs
come from the third bank, the same one used to test the
original adaptive fits.

| Reader accuracy | Readers | Joint at 5 | Joint at 9 | Wrong at 5 | Wrong at 9 | Checks at 5 | Checks at 9 | Over 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 80% | 9 | 89.792% | 92.912% | 5.720% | 2.487% | 3.63 | 4.57 | 23.04% |
| 85% | 9 | 92.776% | 94.497% | 2.628% | 0.845% | 3.48 | 4.13 | 14.63% |
| 90% | 9 | 94.497% | 95.132% | 0.845% | 0.187% | 3.32 | 3.71 | 7.29% |
| 95% | 9 | 95.202% | 95.297% | 0.114% | 0.016% | 3.16 | 3.33 | 2.03% |
| 90% | 3 | 92.644% | 92.644% | 2.765% | 2.765% | 3.36 | 3.99 | 18.00% |
| 90% | 1 | 85.781% | 85.781% | 9.875% | 9.875% | 3.00 | 3.00 | 0.00% |

At 90% independent accuracy, how well does the direct estimate predict the effect of more votes?

| Fit | Measure | Up to five | Up to nine | Change in points [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Game | Joint | 94.497% | 95.132% | +0.635 [+0.621, +0.650] |
| Game | Wrong | 0.845% | 0.187% | −0.658 [−0.665, −0.650] |
| Direct | Joint | 97.905% | 98.563% | +0.658 [+0.650, +0.665] |
| Direct | Wrong | 0.853% | 0.189% | −0.665 [−0.667, −0.660] |

With adaptive teaching, **305 of 320** requests could
work after training with one of the two choices. There
was much more room for the answers to matter. At 90%
independent accuracy, allowing up to nine questions
took the expected wrong-location rate from 0.845% to
0.187%. That met the [requirements](PROTOCOL.md#should-we-buy-more-votes-if-the-first-three-disagree).
The cheap forecast missed the expected gain in joint
success by just 0.023 percentage points. The interval
for game minus forecast was [−0.035, −0.010].

On the actual simulated replies the longer rule asked
1,219 questions instead of 1,076. It changed two decisions
and rescued both. Joint success went from 302 to 304 of
320, with one wrong location left. The 95% interval for
the change was 0 to +1.56 points. These two results
describe different things. The much tighter interval
above holds the response probabilities fixed and
averages over every sequence of replies.

**Independent answers do the work.** Reusing three
readers who each make the same mistake across all their
judgments on one request left the expected scores
unchanged. With one persistent reader the chance of
getting the wrong location was nearly one in ten.
We cannot assume real readers behave independently.

## Can one preview replace the location questions?

The two candidate filters already exist before we pick
the group. Put them both on a single drawing and ask a
reader to choose. That takes **one comparison, two edits
to inspect**. It does not take a second training run.
Only the experiment needs both fits, to tell us what
would have happened with either choice.

We [locked the cards](results/preview-index.csv) from
the two estimates on all 320 requests. Each shows a
random training drawing and its two direct edits. The
three AI readers saw the same cards in separate random
orders with fresh left and right assignments.
[Reader A](results/preview-votes.csv) was primary. B
and C were separate checks. Ties and unreadable choices
fail the request. For a majority we require two votes
for the same edit.

Each reader also got 16 exact comparisons and 16 pairs
of identical results. They needed 15 correct on each.
These checks were extra. We [required](PROTOCOL.md#can-one-comparison-replace-the-location-questions)
40% fewer edits inspected, no wrong location, a lower
bound above −2 percentage points and no cell losing
more than five points on either bank or both together.
The baseline is the actual sequence of up to five
simulated replies. Every comparison uses the same paid
proposals and game seed as before.

![One neutral and two possible edits on the first rare draw of each request. Compare a filled area to a rim and a displaced copy to the background.](results/preview.png)

These are the first rare proposals for each request,
as shown to A. When the question is about the green
copy, an edit that turns most of the picture green
may be less useful than one that changes very little.

[Try the cards](README.md#inspect-two-estimates-on-the-same-drawing) · [All scores](results/preview.json)

| Reader | Exact / 16 | Identical / 16 | Edits inspected | Changed branch | No choice |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 16 | 16 | 640 | 3 | 0 |
| B | 16 | 16 | 640 | 3 | 0 |
| C | 16 | 16 | 640 | 3 | 0 |
| Majority | — | — | 1920 | 3 | 0 |

A change means the reader chose the other group from the original simulation. Wins and losses count changes to joint success. A pass requires both the inspection saving and the quality tests.

| Reader | Fit | Drawings | Photos | Both | Wrong | Won | Lost | Joint points [95% interval] | Pass? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Game | 305 | 313 | 305 | 0 | 3 | 0 | +0.94 [0, +2.19] | Yes |
| A | Direct | 316 | 318 | 316 | 0 | 3 | 0 | +0.94 [0, +2.19] | Yes |
| B | Game | 305 | 313 | 305 | 0 | 3 | 0 | +0.94 [0, +2.19] | Yes |
| B | Direct | 316 | 318 | 316 | 0 | 3 | 0 | +0.94 [0, +2.19] | Yes |
| C | Game | 305 | 313 | 305 | 0 | 3 | 0 | +0.94 [0, +2.19] | Yes |
| C | Direct | 316 | 318 | 316 | 0 | 3 | 0 | +0.94 [0, +2.19] | Yes |
| Majority | Game | 305 | 313 | 305 | 0 | 3 | 0 | +0.94 [0, +2.19] | No |
| Majority | Direct | 316 | 318 | 316 | 0 | 3 | 0 | +0.94 [0, +2.19] | No |

**One preview was enough for these four location requests.**
Reader A inspected 640 edited images compared with the
1,076 that had received simulated judgments, a **40.5%
saving**. With the same proposals that changed three
decisions. The trained successes on both banks rose
from 302 to **305 of 320**. The three wrong-location
successes disappeared. The interval includes zero,
so the evidence supports the saving more clearly than
an improvement in quality.

All three readers agreed on every decision, including
the controls. Charging for all three would cost 1,920
inspections and erase the saving. They belong to the same
model family. The comparison changes who answers as well
as how the question is asked. It counts edited images,
without measuring reader time or the cost of preparing
the preview. The controls are extra.

The direct test called the three changes correctly, giving
zero error on the gain. It still predicted 316 trained
successes where we observed 305. Even choosing the better
trained result after seeing both would have left the same
15 misses. To improve them we would need better candidates
or a better way to teach them.

## What to take forward

Keep the matched price, the record of which examples came
through selection, and a separate control that teaches the
exact edit. A failed exact control means the result mixes
teacher quality with whether the game can learn from its
demonstrations. The [next experiment](RECOVERY.md) kept
each purchased estimate fixed and changed the images and
units used to teach it.

[Return to the overview](../../../../docs/research/teacher-generation.md) · [Repeat these tests](README.md#repeat-the-24-start-test)
