# Improving the supply of useful teachers

This is a follow-up to the [first comparison](../PROTOCOL.md). Keep the
original results and policies frozen. Work on CPU with new requests. No
paid image judgments, training on private prompts, or changes to any
product, released recipe, optimizer, loss or engine.

## Separate check on one archived Anima request

Does [selective replacement](../replace.py) help on a sixth concept?
Use [Soft evening light](https://github.com/HyperGAN/anima-particle-sliders/blob/31f8d4ac993908b3b15f7f8aea5d1243abf300ab/docs/vibe-regime/soft-evening-light-qualification.json).
The stored scores, retries, eligibility counts and historical fit failure
are known. New labels are unseen. Use all recorded starts, including
rejections. Do not count attempts at different seeds as different prompts.
Recover the 16 existing teachers. Rank clear pairs before partial or
unknown ones, then incumbents, then higher positive score, then recorded
order. Retain at most one per authored prompt ID. Compare the original
0.75 positive floor with removing just this floor. The latter is the main
comparison. Apply the original structure, OFF, positive gain, quality and
match checks in both arms.

Assign one AI session A individual images in shuffled order with roles
hidden. On the broader valid pool this gives 22 OFF and 41 ON images.
A clear pair requires readable OFF below clear and clear ON. Save both
choices before examining any paired votes. Three other sessions D, E and F
will each see all 41 pairs with roles identified, hiding proposal number,
seed, earlier ratings and selection. Use independent order per session.
The letter identifies the role within this experiment. These sessions use
the same model family as the earlier audit.

Soft evening light means gentle late-day illumination visible across the
scene, with warm, peach, rose or violet light, soft highlights or long soft
shadows consistent with dusk. A warm object, unrelated color cast or the
sun alone is insufficient. Rate the visible effect on each image from
0 absent through 1 partial to 2 clear, or −1 unreadable. In paired review
also require the same subject and shot with similar pose and setting,
allowing lighting changes, and no severe defect in the positive. Use 1
for yes, 0 for no and −1 for unknown for each of these two checks.
A useful vote requires all four conditions in one reading. Unknowns fail.
The reference is two or more useful votes. Count gains and losses out of
16, and the maximum distinct useful prompts under each floor. This is
one observed request and an external diagnostic of the earlier rule.
No tuning, sampling interval, native training or promotion follows from it.


## A fresh complete menu from a frozen image model

Instead of assigning a success probability to each prompt in the main
generation test, render every alternative on a real one-step generator.
This is a local [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo)
experiment with anonymous still life, wildlife, landscape and architecture
or transport captions. It tests the collection decision on another model.
It cannot predict a new Anima image. Do not publish the renders or weights.

A 512 px teapot pilot (seed 85311) checked runtime, determinism and prompt
sensitivity. Moving "black and white photograph" to the front or back
changed the fruit in the shot. A cyanotype suffix made a faintly tinted
image. The pilot is excluded. Use the saved [scene order](scenes.txt) and
[six prompt variants](render.py) without pruning. For each request, write
a short cue, a medium-specific cue and a visual description. Try each as
a suffix (0, 1, 2) and a prefix (3, 4, 5). Same noise for all variants
and their neutral. Use identical starting neutrals across the three print
styles, with separate decisions for each style. Rejected attempts count.
Use one denoising step, no classifier-free guidance, no conditioned
negative, the original decoder and the original tokenization.

| Zero-based scene rows | Use |
| --- | --- |
| 0–15 | Development of prompts, rules and checks |
| 16–39 | First confirmation collection |
| 40–63 | Second confirmation collection with no carryover |
| 64–87 | Neutral images only for development and optional calibration |
| 88–151 | Neutral images only for evaluating the final fits |

Adjacent blocks of four always include one scene per group. Use 384 px
for collection to reduce CPU cost and 512 px for evaluation. Use all
three print styles (silver, sepia and cyan) in development and confirmation.
An optional out-of-family transfer uses ink line drawing with separate
visual checks and no promise that a color adapter can represent a drawing.
Reserve the confirmation decisions, paired labels and final fit outcomes
until after the respective rules are committed.

**Decision.** Which three prompts should be rendered? A single request
pays for 24 OFF and 72 ON renders. A computer can see only cells it paid
for. An adaptive policy starts fresh on each request. Hold the final
selector constant when comparing generation. Keep one option per scene,
16 slots, count unfilled slots as misses, include failed fits. Compare
with three suffixes, three prefixes, randomized balanced allocation,
the best fixed triple from development, and a feedback control with
the same adaptive code but incorrect attribution of *paid* observations.
Record the actual cost of the complete counterfactual menu separately.

**Decision measure.** Count the number of useful pairs out of 16 on
the two untouched collections per print style using separate role-aware
blinded inspection. Credit no benefit from an effect that changes the
subject or shot, destroys integrity, or is already clear at OFF. Hide the
arm and numerical reader. Judge a repeated pair once per reader. Freeze
the full set of comparisons and visual rubrics before collecting votes.
Check both the original 1× slider outcome and teacher yield. These are
separate claims. The full training and validation conditions, including
negative controls for easy palette shortcuts, must be committed before
testing. Use a disjoint subset for all pilot fits.


## Can cheap feedback learn a useful wording before a collection ends?

Separate the value of a feedback rule from the question of whether a
generator has stable wording preferences. Use the previous 64 px image
task with its original two edits, readers, feature bank and individual
proposal distribution. Draw two independent triplets of proposals per
training drawing. They share the neutral and image geometry, with sibling
difficulty shared within each triplet. Keep all six edits, readings and
failures fixed. The following stress test changes their mapping to the
six recipe IDs, which are drawn anew for every request.

Start with a random permutation per drawing. On a fraction p of drawings,
instead put the six proposals in order of relative squared RGB error using
a single hidden permutation of the action IDs. No target, error, rank,
hidden mapping, frequency or future reading is available to the collector.
The task deliberately makes the ordering repeatable in these conditions.
It measures the benefit *if* some prompt strategies generalize within a
request. The complete SD-Turbo experiment tests that assumption separately.

Use 24 training scenes per request and the original calibration and test
geometry. Draw the four framing groups in random order within blocks of
four. Use the previous reviewed selector on the three observed edits per
scene, exactly 96 simulated renders. Include a screen for render failures
by independently masking options in half of the **training scenes**
according to sibling validity from the first five historical collections.
Draw a random complete triple of historical flags within each such scene
and independently permute those three flags for each half of the six
candidates. Make the choice to apply this mask independently per scene
with probability 0.5. This intervention changes only the availability
of a proposal. It has no privileged association with its strategy ID.
Always charge for failed attempts. Keep an unmasked replication.

**Development.** Optimize on 48 seeds per image operator in each of two
conditions, scarce with p = 0.5 and unmasked with p = 0.75. Seed start
620000 + 1000i, condition major, prismatic first. Compare rewards based on
quality-adjusted gain, the optional visual grade, their mixture or a
binary clear grade, zero for failed candidates. Try different balanced
pilot lengths, optimism for little-tested strategies and history decay.
Keep the duration of a feedback round fixed within a policy. Maximize
**raw 1.00 first-try passes** then raw passing scenes, retaining the first
candidate on ties. Publish the search and freeze before testing.

**Confirmation.** Use 128 fresh requests per operator and condition with
seed start 630000 + 1000i, in this order. Run scarce p = 0.5, unmasked
p = 0.75, scarce p = 0.25, scarce p = 0 (no persistence) and scarce
p = 0.75 with the hidden ranking reversed after the first 12 scenes.
Compare the locked policy with a fixed triple, balanced sampling and
incorrect feedback. Also fit exact teachers, which must work ≥95% of the
time per operator. Use the preceding 52/64 and 8/16 group floors for
75–125% dose and ≤15% spill. Unfilled fits fail. Report raw and separately
calibrated performance. Use 10,000 paired bootstrap resamples of complete
requests within fixed cells. The primary comparison pools the first three
conditions with equal weights. Require ≥5 percentage points versus balanced
sampling, a positive lower interval and no loss over five points in any
of those six cells. Treat no persistence and reversal as separate failure
tests. A pass is conditional evidence about an assumption of the toy.


## Should the next retry go to another scene?

The first confirmation gave adaptive feedback 658/768 versus 656 for
balanced prompts, with 37 versus 25 unfilled requests. When preferences
reversed the adaptive rule lost 20 of 256. Try the **location of a retry**
instead of learning a favorite wording. Keep all 24 original starts.
Use the exact same per-scene balanced triples for the first three possible
attempts as before, randomizing the order within each triple. Randomize
the order of the three remaining options. A policy can only move an
attempt from one scene to another. Reveal 72 distinct ON cells in total.
There is no charge reduction for failing a gate.

Vary one or two initial attempts per scene. Retry based on the best
observed quality-adjusted gain, clear grade, their mixture or the frozen
selector's score. A scene with no valid option takes priority. Vary the
extra charge in the priority score for each previous attempt, the retry
batch size and the per-scene cap (four through six). Break priority ties by
a seeded permutation. No learned prompt preference. Use the very same
reviewed selector including the frame bonus. Its peer weight is zero,
so computing the best observed candidate per scene before the 16-slot
selection is equivalent for any number of attempts.

Use new development draws from all five conditions in the same order
as the feedback test. Take 24 requests per cell with seeds from
640000 + 1000i. Apply coordinate ascent with the same two raw 1× criteria.
Lock the plan before using 128 new requests per cell from 650000 + 1000i.
Rerun fixed, balanced and the previous adaptive policy as baselines.
Include a placebo that shuffles retry priority among eligible scenes
solely from already revealed outcomes, leaving the final selector intact.
Retain both raw and calibrated measurements.

The primary comparison is retries versus balanced on **all ten cells**.
Require at least +5 points at 1×, a positive paired lower bound, no cell
loss over 5 points and ≥95% clean passes in each cell. Report unfilled
collections and passing teachers separately. A stricter check also asks
for a positive lower bound against the randomized retry placebo. Use
the locked rule unchanged on the SD-Turbo menus regardless of this
outcome. Keep the original three-per-scene comparison separate.


## Does the number of distinct starts matter more than another retry?

The retry comparison improved by 2.5 points, below the 5-point threshold.
22 of the 32 additional successes were requests that previously could
not fill. Reopen a single related question at **96 total renders**.
Pay separately for each new OFF. Keep the final scoring rule, 16 slots,
outcome definitions, reading budget (one per render) and number of fits
identical. This comparison can need more distinct scene descriptions.
It does not imply equal authoring cost or latency.

Extend the common stream to 48 training scenes. Starts use a prefix of
that stream. Keep the same five conditions, with reversal still after
the first 12 scenes. Test 20 through 48 initial neutrals in increments
of four and one or two first attempts per scene, jointly constrained by
the render allowance. Optimize the retry parameters on the same grid
as before. Always consider all feasible start count and initial attempt
pairs, even if this requires changing the cap to make a configuration
feasible. Retain the best count of raw 1× successes, then raw passing
scenes, keeping the incumbent on ties. Start at 24 with the previous
retry plan. No change to the rating or training code.

Use 32 new development requests per cell starting at 660000 + 1000i.
Freeze the plan. Evaluate 128 new requests per cell starting at
670000 + 1000i. Compare balanced 24 × 3, the locked 24-scene retry rule,
32 × 2 and the new rule. Also evaluate assigning the new rule's retry
priorities at random, if it has any retries. Exclude the exact teaching
control from render comparisons. Use the same first-try criteria as the
retry comparison against balanced 24 × 3 and also report the incremental
gain over the 24-scene retry rule. The five-point screen applies to
the total gain over balanced. In particular report cases that failed
because fewer than 16 scenes were collectable. Confirm a promising
result with full image fits before drawing a conclusion.

The SD-Turbo 24-scene collections stay as specified. If the locked rule
needs additional scenes, predefine a separate extension before looking
at those images. Measure both the total allowed budget and the number
of distinct prompt descriptions required. Do not add gains across tests.


## Independent confirmation with the released image trainer

The 32 × 2 plan cleared the fast screen by one request, from 1,044 to
1,109 out of 1,280 at raw 1×. It rescued 71 of the 90 previously
unfilled requests but lost six net on requests filled by both methods.
Do not treat the three identical wide-plan columns in this file as
replications. The optimum has no reallocatable retries. It is exactly
32 × 2.

Use another **24 fresh requests per cell** (240 in total), starting at
680000 + 1000i, with the same i order and 48-start stream as the breadth
experiment. Generate all ten cells before calculating the reported result.
Compare balanced 24 × 3, targeted retries at 24 starts, and balanced
32 × 2 under the same review, admission and training constraints. Use
exact teaching as a separate feasibility control. Fit both the cheap
regression and [the same full RGB game](../field.py) on the identical
16 teachers. Use the [previously fixed budget](../results/field-lock.json)
with no changes. The game gets neutral features and full rendered pixel
changes. No intervention on its objective, optimizers or gradients.
Score the exported response on 64 evaluation drawings. Report raw,
calibrated, incomplete, excess spill, and passing scenes. Hash the paid
selections, preserve the fitted coefficients for numerical replay,
and keep failures.

Primary comparison is the released trainer at raw strength on 32 × 2
versus balanced 24 × 3, all ten cells. Keep the +5 point threshold and
positive paired lower bound. Keep the limit of five points lost per
cell. Require ≥23/24 raw successes on clean examples per cell and zero
calibrated passes for the other effect across every arm. Split matched
wins and losses into requests completed by both and the rest. Report
the outcome even if the screen fails. Use one matched training seed per
request. Each test scene is a measurement on that fit.


## A descriptive allocation check on the five earlier Anima pools

Reapply 32 × 2 versus 24 × 3 as the number of alternatives per accepted
start. Keep the earlier [75% cost ceiling](../PROTOCOL.md#additional-transfer-checks)
per concept, rounded down. Keep the actual original start order and
charge one for rejected OFFs, without inventing any missing alternatives.
For accepted starts charge one for the neutral and either two or three
positives. A final partial batch can use the last allowed renders.
Uniformly permute the observed three treatments within each start,
sharing each order across both plans. Average over 512 ordering draws
with seeds 0–511. Use the original reviewed rule and relaxed validity
gate with reader A and report how many of 16 slots are clear to both B
and C, how many slots fill and how often a whole collection is possible.
Record counts per pool. These are counterfactual orderings of known
choices. They add no independent concepts or readers, and the grades
were already examined. No tuning on these data. Do not infer any
training result or assign a significance level to these repetitions.


## Can agreement between edits improve already complete collections?

The 32 × 2 result eliminated underfill in its main test. It did not
improve the conditional count among requests already complete at 24 × 3.
Hold the selected prompt plan and paid cell order fixed at 32 × 2.
Try to remove convincing but inconsistent changes before the single fit.

1. Take the original reviewed selection on this same paid subset.
2. Summarize each **valid paid** image pair with a least-squares filter
   using only its own neutral features and observed RGB change. Use
   0.001 ridge. A projected filter's length is its RMS response on the
   common bank of the 32 paid neutral images, up to a common factor.
3. For each candidate exclude every pair of its own scene from the
   original selection. Measure the distance between its unit response and
   the normalized mean of those other unit responses. Also measure how
   far its amplitude is from the other responses' median, as an absolute
   log ratio. These are data-derived estimates of a recurring edit.
   No oracle direction, requested amplitude, hidden coefficient array,
   test inputs or calibration outputs go into the scoring function.
4. Subtract nonnegative multiples of these two distances from the reviewed
   rank. Keep the hard gates, the 16 slots and at most one pair per scene.
   Tune an ordinary score-only rerank including the original ordinal check
   as a strong control. Then start there and allow the two distance
   penalties as additional coordinates. Shuffle the distance pairs among
   paid valid options for a negative control. A dominant substitute might
   fool agreement across images too.

Use 32 new development requests per cell starting at 690000 + 1000i
and 128 new test requests per cell starting at 700000 + 1000i,
same ten cells and raw then passing-scene criteria as before. Put
both search paths in the lock before evaluating them. Require +5 points
over the original 32 × 2 selection with positive paired lower bound and
no cell loss over five points. Also compare with the score-only search
and shuffled descriptors before attributing any gains to agreement.
Measure how a shared error in both checks affects this result separately,
by using the coarse ON score alone to grade the positive as absent
below 0.23, partial below 0.75 and clear otherwise, with the same
available options, true images, selected rules and test seeds. This
last test is sensitivity to the reader and shares all the original draws.


## Verify the new ranking on the released game

The separate fast test favored the new rankings. The earlier 240 fresh
full-field fits are in progress and none of the outcomes have been read.
Add a **matched follow-up** to those same requests and existing paid
32 × 2 pools before opening any game results. This has no effect on the
locked breadth comparison. It is a separate analysis sharing draws with
it. Use exactly the same game, initial seeds and scoring, including the
wrong-effect check. No search on any released-game outcomes.

- On all 240 draws, compare the original 32 × 2 selector, the tuned
  score-only selector, the full agreement rule and an ablation that
  sets just the direction coefficient of the full rule to zero.
  This last control isolates agreement from the change in quality power.
- On the first 12 draws per cell repeat original, full and ablated
  using just the coarse check as in the sensitivity study. No new
  clean fits are needed. Include all missing fits as failures.
- The primary comparison is full versus original on the 240 draws with
  the ordinary check. Keep the same screen as the preceding full-image
  study. Report the paired difference versus both simpler selectors.
  Treat the 120-draw coarse check as secondary. Report raw and calibrated
  results, wins, losses and intervals separately. Only credit an additional
  benefit to agreement if the lower bound against its exact ablation is
  positive in that setting. Report per-cell counts even for a failed gate.

On the 1,280 fast draws previously used for agreement, compute the same
ablation post hoc, plus the fixed score-only rule versus the original.
These diagnostics add no trials. Their purpose is to isolate which part
of the combined rule warrants the extra calculation.


## SD-Turbo comparisons and the separate 32-scene extension

A locked synthetic winner now requires 32 starts. Preserve the two
24-scene pools and their full menus. Append the first eight
[additional descriptions](additional-scenes.txt) to the first pool and
the last eight to the second, with two new descriptions in each group.
Use the same 384 px settings for the new images. Generate exactly the
two prompts called for by the frozen 32 × 2 schedule on the extra
scenes. Do not invent four missing outcomes. Use seeds
710000 + 1000b + i for the schedule, b = 0 or 1 for the pool and i =
0, 1, 2 for silver, sepia, cyan respectively. Within a pool share OFF
images across effects. Balance cost per method and request, charging
the shared OFFs to each. More neutral descriptions are required for
the wide plan.

For the three-per-scene comparison, choose a fixed triple separately
for each print style from all 20 possibilities on the 16 development
scenes. Maximize the count of scenes with a valid two-grade success,
then the count with any valid edit, then the sum of best reviewed
scores for those scenes. Keep lexicographically first on ties.
Compare the locked feedback plan with this fixed control as primary.
Also report suffix, prefix, balanced rotation, wrong feedback and
24-scene retries. The feedback plan counts only a two-grade jump,
from absent to clear. A clear ON and partial OFF can still pass
the broader visual audit.

The 32 × 2 extension compares original reviewed rank, retuned scores,
the full agreement rank and that rank with zero direction weight.
Use the same paid pairs in all four. Compute the agreement terms for
real data from an affine RGB model with a constant term, using 64 × 64
area means of rendered neutral and positive pixels. Fit each pair's
descriptor on the RGB change. Keep this separate from fitted slider
evaluation. Archive cross products for the public selection replay.
The main extended comparison is the whole agreement policy versus
24 × 3 balanced. Also split out 32 × 2 versus 24 × 3 with the same
ranking and agreement versus original on the same wide pool.

**Visual evaluation.** For each effect blind three AI sessions to
selection, method, phrase, scores, seed, goals of the comparison and
each other's votes. Show OFF and ON side by side for the union of
selected pairs. Present each distinct pair once to each reviewer in a
separately shuffled order. Use one complete vote for effect and
preservation as in the evening audit, with two of three complete votes
required. Score an incomplete cache out of 16. Require a grade of
2 at ON and 0 or 1 at OFF. A subject should be recognizably the same
with similar pose, viewpoint and layout. Tolerate changes in lighting,
color, texture and small incidental detail. Reject a major change of
scene or subject or a seriously broken positive. Use −1 for unreadable.

- Silver requires a black-and-white photograph over the full image.
  Trace tint is acceptable. A visibly colored focal object, merely muted
  colors or a strongly tinted print is insufficient.
- Sepia requires a photographic print in a continuous palette of warm
  brown or golden ink, with lighter warm or cream highlights. An orange
  subject, ordinary warm lighting or full-color objects are insufficient.
- Cyan requires a full-scene cyanotype with blue shadows, light blue
  midtones and pale highlights. A blue sky, cool tint or blue objects
  alone are insufficient.

Use the change in useful pairs out of the 96 possible slots per method,
with concept- and collection-level counts, gains and losses reported
separately. Each primary comparison merits further testing if it gains
at least five slots overall without a loss over two slots for any one
style, summed across both collections. This is a descriptive screen on
three concepts and two panels of scenes. No significance test on
repeated reviewers or on slots shared across methods. Do not carry
this threshold over to the finished-slider comparison.



### Selection measurements for the real renders

The first six development examples informed these heuristics. An early
linear score for silver and square root score for the tinted prints
rejected a normally colored tram, a flower and a robin because the image
already appeared close to the corresponding print. Square the continuous
scores and tighten the colored-area limit for silver before evaluating
the complete development menu. Freeze [these measurements](palette.py)
across all methods and confirmation images. Only the choice of three
actions in the fixed arm may depend on the remaining development results.

Use visible 8-bit RGB on [0, 1]. Compute luma with coefficients
(0.299, 0.587, 0.114). Require luma standard deviation ≥0.07 and at most
60% of pixels outside [0.02, 0.98]. Similarity is the nonnegative
correlation of 16 × 16 luma maps and quality is one minus their mean
absolute difference. Both must reach 0.5. Require OFF ≤0.35 and ON > OFF.

- Silver strength is squared proximity to gray, declining from one at
  zero mean channel range to zero at 0.16. A clear print also needs mean
  range ≤0.04 and at most 1% of pixels with range above 0.10.
- For tints, combine coverage of the expected red-blue contrast, its
  fraction of the mean channel range and the remaining RGB variation
  within 16 luma bands. A clear print needs coverage ≥0.45, purity ≥0.80,
  remaining scatter ≤0.04 and combined strength ≥0.36.
- A readable, non-clear image with strength ≥0.23 is partial. Supply the
  numeric and ordinal readings from these same pixels. They can share
  errors. Keep separate blinded judgments for evaluation.

### Additional paired contrast in the released-game experiment

Before reading any outcomes, add one descriptive comparison of the
combined changes on the existing 240 paired test draws. Compare 32 × 2
plus agreement directly to 24 × 3 with the original score. Use the
same splits, controls and intervals. Include the intermediate steps
in the same table, as well as the fast learner's paired estimate on
exactly the same selections. This adds no trials or tuning. Retain the
two pre-specified primary comparisons and their own screens.



## Two additional checks before opening the confirmation images

**Name the process or describe what it looks like?** In the development
pilot, asking for a cyanotype sometimes just produced a blue border or
a green picture. For a separate diagnostic, try only the two explicit
visual descriptions (actions 2 and 5) at every one of the same 32 starts.
Reuse the already scheduled cells. This takes 33 and 36 additional
384 px renders on the two extensions, respectively. No further tuning or
new wording. Compare against the balanced two-attempt schedule with
the original rank, then with the agreement rank on both sides. Each
method still pays for 32 neutrals and 64 positives. Report the number
of useful pairs and the gains and losses in each style. Keep these
secondary comparisons distinct from both primary comparisons.

**An effect that requires more than color.** Use the reserved ink drawing
request on both existing panels. Check breadth alone, keeping one
selector throughout. Use the same 24 × 3 balanced and 32 × 2 schedules
with seeds 710003 and 711003. The 48 wide attempts at the first 24
starts are a subset of the 72 balanced attempts. Spend 16 more on the
last eight for a total of 88 unique positives per panel. Both policies
pay 96 units including their own share of neutrals. The generator,
noise and resolution stay fixed.

- Ink means a drawing constructed from black or very dark pen strokes,
  clear outlines and optionally hatching on light paper over the scene.
  A monochrome photo, washed-out colors or a frame around a photo
  are insufficient. Use the same paired grades and preservation rubric
  as the other print styles.
- A separate blinded AI session supplies the selection grades for all
  distinct paid pairs. Require a readable OFF below clear, a readable
  ON stronger than OFF, a matched shot and an intact positive. Take a
  clear ON first, then a larger grade increase. Break ties by the
  authored scene number then action number, both increasing. Keep one
  per scene until 16 slots fill. Save these choices before opening the
  evaluation grades.
- Three other blinded sessions separately rate all 176 pairs. Use the
  same majority of complete votes. Count useful choices out of 16 and
  **all distinct paid scenes** with at least one useful option. Report
  each panel and the total. More useful choices in both panels supports
  breadth for this one additional request. A tie or reversal does not.
  Also count opportunities on the shared scenes and on the extension
  separately. This cannot validate a slider or a population of requests.
  No color heuristic, loss, training or tuning on this fourth request.



## Does a complete print slider work on the frozen generator?

This is a bounded task with an actual one-step image generator. Restrict
the learned slider to an affine color change in the last convolution
of its variational decoder. The denoiser, sampler, latent path, upstream
decoder and prompts remain frozen. The model class can express these
print references exactly. It cannot add ink strokes, direct the light
in a scene, move geometry or stand in for native Anima training.

**Reference edits for evaluation.** Silver is a known mathematical
edit, replace each RGB triplet by its luma. There is no unique sepia
or cyan curve. Define repeatable reference prints separately from
visual judgments. Estimate a common tint at lumas 0.30 and 0.70 from
the development renders only. For each numerically clear ON, take the
median of each channel minus luma in the corresponding ±0.10 band of
visible pixels, requiring at least 100 pixels. Take channel medians
across qualifying actions within a scene, then across scenes. Remove
the remaining luma component. Require at least three development scenes
for each knot. Interpolate or extrapolate linearly. Archive the knots
and do not update them after development. Distance from this particular
standard is a fidelity diagnostic. A human could prefer a different
hue. Keep the role-blind numerical selection and role-aware visual
evaluations separate from reference fidelity.

**Training.** Let u be the pre-clamp decoder output scaled by ½ and
shifted by ½. Use [R, G, B, 1] as features on the 64 × 64 area averages
of u. Learn a 4 × 3 change W on the 16 paid teachers and apply
u + α [u, 1] W at the actual 512 px evaluation resolution. No fitting
on test or calibration scenes. Keep all proposals and the admission
checks as they are. Test two ways of preparing the fixed RGB targets
before either learner sees them.

1. **Direct.** Subtract the neutral from its positive at each position.
   The teacher can change layout even with matched noise.
2. **Palette.** Preserve the neutral's luma. Separately regress each
   image's chroma (RGB minus luma) against its own luma and a constant.
   Predict the positive's chroma at the neutral luma. Add the original
   neutral chroma residual scaled by the ratio of positive to neutral
   residual RMS. Add 1e−12 to each mean square before taking square
   roots and cap the ratio at 2. Subtract the original chroma. This
   method intentionally assumes a color-only edit. It gets no style ID,
   desired palette, development target, other pair or future image.

For each of the 13 collection rules and six requests, train on both
targets when there are 16 distinct eligible scenes. Failure to collect
all 16 is a failed request under both targets. Use least squares with
0.001 ridge for a cheap prediction. Separately train the released RGB
game with only the input width changed from 13 to 4. Keep the same
full-batch protocol, D multiplier, response scale and sigma. Use three
paired training seeds 720000 + 1000b + 10i + j with b and i as above,
j = 0, 1, 2. Each is a separate first attempt. Never choose the best
seed or combine their outputs.

**Pilot budget.** On the 16 development neutrals with exact teaching,
try the original 128 updates at 0.00625 first, followed only if needed
by 192 at 0.005 and 256 at 0.003125. No rotation. For each reference
use seeds 719000 + 10i + j, j = 0, 1, 2. Stop at the first budget at
which every fit passes on the 24 calibration scenes (≥20/24 with
≥3/6 per group at 1×), with zero passes for the other effects. If
none qualifies, keep the budget with the most correct fits, then the
fewest wrong fits, breaking ties by smaller budget. Mark the experiment
unqualified. Freeze before training on the two reserved collections.

**Endpoint.** Primary numerical outcome is **silver at 1× on visible
RGB**, compared to the silver reference. Also show both tinted
references and results by style. For each of the 64 new neutrals,
apply the reference and learned maps to unrounded u, clip each of
OFF, reference and output to [0, 1], then round to 8-bit RGB. Compute
dose and spill on the two resulting changes from displayed OFF. A
reference change below 0.01 RMS counts as a miss and remains in the
denominator. Keep 75–125% dose, ≤15% spill, ≥52/64 good scenes and
≥8/16 within each of the four interleaved groups. Save sufficient
statistics for a separate exact replay **before** display clipping.
For that diagnostic also report one oracle gain selected on the 24
calibration scenes, using the same grid as the synthetic test. Report
a matched table on the two panels, with separate entries for the
change in selection and in target construction. Compare agreement
against balanced on direct targets, then palette against direct using
the same choices. The three seeds measure training variability
within a single concept. No population intervals on six collections.

**Controls.** Fit exact teachers on the first 16 neutrals per panel.
Test the learned effects against the other pre-clamp references. Fail
qualification of a style if any of its six clean game fits fails its
visible raw test or passes another pre-clamp reference at 1×.
Test the reference itself and zero, half and double responses. For
balanced, agreement and the explicit-description agreement arm, give
the palette constructor either positives from other scenes or just
neutrals from other scenes. In both cases rotate the ordered 16 by
one position. This retains every image on the respective side.
A neutral-only success provides no evidence of learning from positive
teachers. Equal success after rotating same-style positives weakens
the case for matching a positive to a particular scene. Test exact
OFF and linear half strength before clipping. Verify folded decoder
convolutions on the first held-out image at 0, ½ and 1, with bitwise
OFF and absolute error ≤0.00005 in pre-clamp RGB. This check concerns
the final convolution, with a single forward pass to obtain its input.

**Additional visible check.** Use the first eight held-out neutral
images (two per group), first training seed, both panels and three
styles. For balanced, agreement and explicit-description agreement,
inspect direct and palette results, plus the rotated and neutral-only
palette controls for agreement. Include clean and identity controls.
Show the union of distinct displayed OFF and 1× pairs in separate
shuffled orders to three AI sessions with the same visual criteria
as the teacher audit. One pair can support several comparisons. Count
missing fits as misses. Report the numbers separately from template
fidelity. Shared neutral inputs, readers, fits and styles preclude
treating the individual votes as independent evidence.

## Can a qualified first attempt save a render?

The 32 × 2 agreement plan passed 1,253/1,280 with targeted grades.
Test whether we can spend less while retaining that improvement.
Hold 32 starts fixed. Reveal all 32 neutrals and just the first
treatment at each, in the same seeded order used for 32 × 2. Always
try the second treatment if the first is invalid. This preserves every
scene that can supply at least one qualifying pair. It does not
guarantee the selected pairs are equally good.

Allow skipping the second treatment only if the first one is valid
and meets thresholds on grade increase divided by two (0, ½ or 1),
similarity (0.5, 0.75, 0.85, 0.90 or 0.95) and ON score (0, 0.5,
0.75 or 0.9). Keep the same locked agreement selector, computed on
the purchased subset. Consider the original fixed plan as a fallback.
Apply the same rules to both targeted and coarse grades.

- Develop on 32 new draws in each of the ten cells beginning at
  730000 + 1000i. Accept at most one point of pooled raw 1× loss and
  five points of loss within any cell for **each** reader condition
  against the full rule. Minimize combined renders among these plans,
  then maximize total raw successes, then passing scenes. Use grid
  order on ties. Persist the complete search before opening new draws.
- Confirm on 256 fresh draws per cell starting at 740000 + 1000i.
  Include the previous full plan, skipping every eligible second
  attempt, and a same-cost control that skips uniformly among eligible
  scenes, using only the first attempts. Retain all four sets of
  results for both readers. These use the same images for the two
  grade definitions. The primary endpoint is raw 1×. Report calibrated
  outcomes as a diagnostic.
- A successful screen saves at least 10% of the average render cost
  (≤86.4 instead of 96), has a paired 95% lower bound at least −2
  percentage points, loses at most five points in each cell, and
  leaves the eligible scenes unchanged on every request. Use the same
  stratified bootstrap as above. Assess the readers separately.
  Also report the paired difference against random skipping.
- If the targeted reader clears this screen, run the locked skip plan
  on the existing 240 released-game requests with that reader before
  drawing conclusions. Report against the complete agreement rule
  with the same cost and noninferiority criteria and clean and
  wrong-effect controls. Also include a supplementary independent
  cost comparison on both SD-Turbo panels before examining any of
  their measurements. Do not replace the original comparisons. A
  failure to confirm is evidence against reducing the default budget.

## Spend second attempts on the less consistent scenes

The previous rule saved 7.91% and lost two of 2,560 targeted successes.
It missed the 10% target and lost 41 coarse-reader successes.
Keep all thresholds and the original 32 × 2 comparator unchanged.
Instead of a per-scene threshold, skip a fixed number of edits, giving
priority to first attempts that already look consistent.

1. Buy the first treatment at every scene and make the mandatory
   second attempts for invalid first treatments. This exactly determines
   the set of eligible scenes. Use the ranks and cross-scene distances
   on this small paid set only.
2. Among valid first attempts, retain the K strongest without trying
   another version. Buy a second attempt everywhere else. If there
   are fewer than K valid firsts, use all of them. Rank candidates
   with the ordinary score of the agreement arm before its framing
   bonus, varying just its direction penalty (0, 2 or 6). Also try
   ordering by smallest direction gap alone with the ordinary score
   as a tiebreak. Use scene order on remaining ties. Search K from
   10 through 20 in steps of two. Recompute the original agreement
   selection on the resulting observations for every variant.
3. Develop on 64 new draws per cell starting at 750000 + 1000i under
   both grade conditions. Keep the same development limits (≤1 point
   of pooled loss and ≤5 points in every cell for each reader).
   Among eligible plans minimize cost, then maximize summed successful
   requests, then passing scenes. Break ties by smaller direction
   penalty in the order above. If none qualify, report that fact and
   test the plan with the smallest worst pooled loss across readers,
   then the largest summed raw pass count, then lowest cost.
4. Freeze and confirm on 256 draws per cell from 760000 + 1000i.
   Use the full plan, the previous threshold rule, a matched random
   ordering, the no-direction ranking at matched K, and the winner.
   Preserve the paired screens from the preceding section. Credit
   any additional benefit from direction only when the paired lower
   bound against the same K without direction is positive.
5. As before, a pass with targeted grades triggers checks on the
   existing released-game trials and reserved print images. Use the
   240 paired requests and corresponding controls. Retest the plan
   in isolation at reduced cost against the original agreement rule.
   Include this one supplementary SD-Turbo arm in the same blind
   teacher check and fit both kinds of target with the predeclared
   seeds, controls and endpoints. Do not expand primary comparisons.
   Do not assume early savings in image counts imply a reduction
   in elapsed time. The first, compulsory and optional rounds are
   sequential.

## When a separate check can recognize the intended effect

The preceding cut reduced the average to 86 renders, but lost 28
of the 2,515 targeted successes. The two earlier searches sought one
rule to protect
both a specific reading and one derived from coarse color. A collector
knows whether it has a separate, effect-specific check. Make one last
cost attempt for that situation. Do not apply its threshold by default
to a single coarse detector. Keep every result from earlier attempts.

Use all 32 first attempts. Always retry invalid firsts. Always retry if
the grade increase divided by two is below ½. For a one-grade improvement,
skip a second attempt above a match floor of 0.75, 0.80, 0.85, 0.90 or
0.95. For a two-grade improvement allow a lower match floor of 0.5, 0.8
or 0.9, constrained to be no larger than the one-grade floor. As an
optional adaptation, reduce both floors by 0, 0.01 or 0.03 per valid
first beyond 22. Include equality at each floor. The dividing count
reflects the 21–22 mean valid firsts in the sparse development cells.
The hard admission criteria remain in force.

Use 128 new draws per cell from 770000 + 1000i for development.
Use **only targeted grades for selection**. Retain the original
full schedule as a fallback. Seek at most half a point of overall
1× loss and at most three points lost in any cell. Minimize cost
then maximize raw successes, then passing scenes. Break ties in
grid order (one-grade floor, two-grade floor, decrement).

Use 256 new draws per cell from 780000 + 1000i for confirmation.
Compare the full agreement rule, the fixed cut, the new plan,
removing just the decrement, and matched random skipping. Use exactly the earlier
10% savings, two-point paired margin and five-point per-cell
limits. For this third search, also require a **99% paired lower
bound** above −2 points for the primary targeted result. Repeat
with coarse grades as a separate stress test, without selecting
on that outcome. End the cost search here.

The fixed cut has already earned the two supplemental checks above.
Also test the new plan on both sets only if it passes these stricter
targeted limits, averages no more than 86 renders and the paired 95%
lower bound against the fixed cut is positive. Neither supplemental
comparison may displace an earlier primary comparison. Retest on
the released game at the original 95% level. For print styles these
remain descriptive diagnostics because the two numerical readings
share pixel measurements.

## How much headroom is actually present in the five Anima archives?

No tuning and no new generation on these archives. The existing
individual grades, earlier 87 paired reviews, validity flags and
teacher choices are known. Transfer the newly locked synthetic rules
unchanged. Obtain a new, separate role-aware reference covering
**every valid pair**. This is a descriptive replay on familiar concepts.
The readers are AI sessions in the same model family. Neither a new
reader assignment nor varying prompt order creates a new Anima request.

**Priority comparison.** Can one paired inspection identify useful
replacements better than the historical selector and the previous
individual-image inspection? For every one of the 236 admissible
options across the five earlier collections, show one selector session
the neutral and positive together. Use the same [paired rubric](../PROTOCOL.md)
as in the 87-pair inspection, including the concept-specific definitions.
Do not show any scores, other grades, method, selection, prompts,
thresholds or filenames identifying the option. Use a fresh random
ordering per role and concept group. Give each group to sessions that
did not inspect that group's original images. A role is local to this
test. A given session may review a different group in another role.

1. Compare original, previous replacement using individual reader A,
   and replacement with a single paired selector. Use the same frozen
   replacement rule in both cases. Prefer a useful pair, then an
   incumbent, then a higher historical positive score. Break ties by
   stored order and admit one per scene. For the new selector, useful
   requires OFF 0 or 1, ON 2, match 1 and intact 1 in the same vote.
   Check that querying incumbents first, then alternatives by score,
   skipping scenes with a useful teacher and stopping at 16 useful
   scenes, gives identical choices. Report the number of pair checks
   needed and distinguish the cost of the evaluation.
2. Lock the selections before opening any new held-out paired votes.
   Have three other sessions per concept group judge the entire pool
   under the same rubric in separate orders. Require at least two
   complete useful votes. Count each method's useful pairs, gains and
   losses from the original, each individual reader, agreement,
   unknowns and the hindsight ceiling at one teacher per scene and
   16 per concept. Keep the earlier paired results separate. Report
   a rotation of each of the four roles as selector against the other
   three. These are sensitivity checks on overlapping data.
3. Apply the old reviewed rank and the frozen score, ablation and
   agreement variants to all three observed options per admitted
   neutral, using A for the reviewed grade. Use the same affine RGB
   descriptor as on prints, on 64 × 64 area means from the 512 px
   archived PNGs. Share only non-spatial cross-products and counts.
   Compare with the original using the three held-out paired votes.
   This diagnostic concerns selection on the complete recorded pool.
4. Separately check the cost plans on the **first 32 accepted OFFs**
   per archive, plus every intervening rejected OFF at one render
   apiece. All five have at least 32 accepted starts. Randomly order
   the three recorded alternatives at each accepted start, with the
   same 512 orderings as the earlier replay. Take the first two for
   the complete agreement plan and apply both qualifying skip rules
   to that same order. Charge each purchased image, including failed
   attempts. Compare mean renders, fill and useful slots out of 16.
   The remaining starts and the third alternative cannot enter these
   decisions. The first 32 accepted starts alone lack enough eligible
   scenes for some concepts. Show those failures, and do not interpret
   shuffled orders as uncertainty across users.

Prefer retaining the existing selector if the new paired rule loses
more than two useful teachers on any one concept, or has fewer than
five net additional useful teachers across 80 slots. Even clearing
that screen only supports further testing. The reference shares the
format and potential biases of that selector, so also check against
the original B and C individual-image definition and report changes in
majority preservation. Do not infer that a trained Anima slider works.

## What if the fixed plan would fail to collect 16 scenes?

We know the available archive masks and the earlier partial-budget
results. At the first 32 accepted starts, 32 × 2 fills only 823 of 2,560
archive orderings even before the paired evaluation. Use this fact to
design a separate fallback. Keep all earlier comparisons unchanged.
No search on the new reference votes, print confirmations or game fits.

**Protect complete requests.** This applies only when there is a
fixed count of attempts per accepted scene, known hard validity per
paid option, a selector that keeps one option per scene until full,
and a missing fit is a failure. Require stable render identities
(scene, action and noise independent of evaluation order). In the
baseline schedule, after the first valid choice for a scene, mark any
remaining tries on that scene as reserved, without rendering them.
Charge their places to the baseline budget. Continue until the end of
the original schedule. There are now exactly as many scenes with an
eligible teacher as the entire fixed plan would have found.

- With at least 16 eligible scenes, render every reservation and run
  exactly the original selection in its original order. Verify identical
  purchases and ordered teacher IDs. Use the same fit and training seed.
- With fewer than 16, spend reservations on the complementary schedule
  in scene order until 16 are available, or the budget or additional
  opportunities run out. For 24 × 3, try up to two edits per new scene
  on the last eight starts, charging for OFF too. Skip its second try
  if the first passes. Only buy a new OFF if at least two renders remain.
  For 32 × 2, try the third edit on unsuccessful scenes in the first 24.
  Use the same shuffled order for the first three actions in both
  schedules. Spend any leftover reservations in their original order.
  Keep the same selector as the corresponding baseline, including its
  treatment tie order. Report rescued caches, successful fits and
  failures, separately. The fallback cannot improve an already complete
  collection. No promise about the quality of a partial cache or an
  application that trains on fewer than 16 teachers.

**Archive.** Keep the 512 permutations. On the recorded 75% budget
with three tries per admitted start, extend the stream up to its
recorded end when needed. Use the reviewed A rank on both sides as
in [the allocation replay](replay.py). The last partially funded
scene can also use its next try if unsuccessful. Charge each rejected
OFF. With two tries, use the first 32 accepted starts and their actual
costs as above. Compare the agreement rule with its fallback, using
the third alternative only on failed scenes among the first 24
accepted starts. Lock the selections before opening the three paired
evaluation ballots. Count complete collections and majority-useful
teachers in complete collections, crediting zero to incomplete
requests. Also show useful pairs without this condition for clarity.
These are descriptive comparisons on previously studied menus.

**Independent synthetic test.** Test both pairs of plans on a new
panel of 256 draws of each pixel effect for the prior scarce condition
and a strong mask. Use seeds 790000 + 1000i + j with conditions in
that order and effects in their usual order inside each. For the strong
mask use the same scarce draw, then intersect each scene's validity for
the first three scheduled edits with a fresh uniformly permuted archived
validity triple, sampled with replacement from the 234 triples using
NumPy seed [seed, 790]. Keep direction, edges, scores, sham effects
and calibration targets as drawn. Pay 96 per request. Report each cell,
raw successes as primary, mean fill, rescues and unexpected changes.
No optimization or comparisons of held-out results to pick the fallback.
Apply both fallback rules also to the 240 earlier game requests with
the same test panels and seeds, reusing every complete baseline fit.
Only newly filled requests need new fits. Show how many of those pass
the original test at 1×. Report the same clean and wrong-effect checks.

**Real generator.** Apply both fallback schedules in a separate
diagnostic on the previously reserved prints and ink menus. Use only
the same paid cells plus the stated substitutions from the other plan.
Keep the original primary comparisons. Inspect any new print pairs
together with the same union of choices. If new complete caches
appear, train and evaluate them with the same direct and palette
targets and the same three seeds. Preserve every complete baseline fit.
As before, the ink check is on teachers and uses the separate selection
reader. Treat savings in stored work from reusing identical fits as
distinct from the per-request render budgets.

## Is the limitation in the proposals or in the admission checks?

The first complete paired audit found that 39 out of 80 slots could
have useful examples among 236 valid pairs, with 35 selected by paired
replacement. The earlier inspection had no reference on the other
466 measured proposals. A low ceiling can reflect a poor menu, an
inaccurate admission test, or both. Keep all selection decisions and
integrity requirements intact. This is an audit of potential missed
opportunities. No rejected proposal becomes a training example.

Obtain three complete paired readings of **all 702** recorded attempts
using the same role-aware rubric as before. Interleave admitted and
rejected proposals without revealing membership. Use independently
shuffled orders for each role within each of four groups (prismatic
and gravity together, cyanotype, sunlight, iris). Show each reader
the effect and two images without prompt, scores or earlier grades.
Assign U and V to sessions that previously examined other concepts
in this archive. W may have seen the corresponding subset of the
earlier 87 paired examples. Report both a two-out-of-three reference
and a sensitivity analysis requiring independent complete useful
votes by U and V. Also show each role, unanimous counts, unknowns,
disagreements, and concordance with the earlier reference on the 236
shared pairs. Readers share a model family and sessions are reused
across disjoint effects. Treat these readings as sensitivity checks.
Do not pool votes from the separate stages.

For each concept, count distinct scenes with any useful pair, capped
at 16. Report the following **nested hindsight ceilings** under the
new reference and the gains at each step. Never select on these votes.

1. Historical admission with its final score floor.
2. The existing broader validity test.
3. Structurally passing and positive-gain with a qualifying neutral,
   ignoring only the scalar quality and match cutoffs for this count.
4. Both structures passing, regardless of scalar readings.
5. Both structures passing or ambiguous, with no explicit failure.
6. All observed alternatives, including explicit structural failures.

Assign each hard rejection its first applicable reason. Check for
explicit structure failure, then ambiguous structure, failed neutral
or nonpositive gain, then low quality or match. For each category count
options, distinct scenes, visible effect, intact and matched positives,
and complete useful votes. Report useful scenes that have no useful
valid alternative. A pair can be visually useful under this rubric yet
inappropriate for training. No causal inference or tuning a gate on this
audit. The total possible uplift is the full-menu ceiling minus the
valid ceiling on the same readings. The remaining unfillable slots
measure what no selector could recover on the recorded scenes.
A gain of five or more slots on both references from the scalar
quality and match step alone warrants a separate prospective audit of
those scores before spending more on renders. It does not authorize
relaxing a hard check. Show the evidence by concept either way.

## Can paired review be cheaper without changing a single choice?

Use only the **236 valid options**. The primary selection remains fixed.
This is an additional study of the number of queried **pair** grades
when using protected replacement. Grade values are fixed per item.
A real reviewer could answer differently if shown fewer items or a
different order. Charge one inspection for a pair, independently of
render cost. The reference is the incumbent-first short circuit already
checked on S, D, E and F. Its counts were 213, 208, 181 and 176.
These four tables are known development data for this question.

Consider non-incumbents in descending score and stored tie order.
Ignore a challenger if its scene has a confirmed useful teacher.
If the challenger is useful, confirm the incumbent in its scene
before changing it. If the scene is new, test current incumbents in
reverse priority order until finding a weak one to replace. Protect
every confirmed useful choice. Cache every inspected item. The final
selected pairs, including replacement slot order, must be identical
to full [protected replacement](../replace.py).

We tried two shortcuts on the four known tables. First, check an
incumbent early if at least A competing options in its scene remain.
Second, when at least B teachers are confirmed, examine incumbents
weakest first until a weakness is confirmed or the cache is certified.
Use A in {1, 2, 3, 10} and B in {0, 4, 6, 8, 10, 12, 14, 16}. A = 3
and 10 have identical behavior since there are at most two competitors
beside an incumbent. The first minimum was A = 3 and B = 14. Lock this
choice, which means waiting for a useful challenger and checking for
early completion when at most two slots remain in doubt. Development
cost was 166 + 165 + 141 + 134 = 606 checks, down from 778.

Also compute a lower bound on the number of queried bits required to
certify the outcome under arbitrary assignments of the other bits.
A selected proposal must outrank its unselected siblings and every
unselected proposal from an unrepresented scene. Mark any item whose
bit is necessary on its own, then match remaining pairwise constraints
between selected and unselected items. Each disjoint comparison needs a
different bit. This certificate uses hindsight and cannot select pairs.

While the full-menu audit is being graded and before reading any of
its judgments, reserve its U, V and W votes **on the same 236** as a
separate cost replay. Evaluate each as if supplying the selector's
fixed grades. Do not reuse any grade between these three experiments.
Compare total inspections, each role and each concept, and report
regressions. Require exact slot equality on all replays and a reduction
of at least 15% in total to recommend testing the query order. Do not
change any of the audit's reference calculations, admission criteria
or observed selections. The votes cover familiar examples and the
ordering experiment cannot establish speed in a live review.

## Can one shared palette teach a print with fewer paid images?

The 192-update clean pilot passed all nine fits. The confirmation
renders are in progress. We have seen no measurements or grading of
those images. Keep the original training, tests, references, primary
comparisons and earlier cost studies unchanged. This is a separate
color-only hypothesis. A print style can be shared by many subjects.
A pixelwise subtraction can carry a change of layout into the target.
Even independently matching the two palettes can transfer stray
subject colors. Try estimating one characteristic palette from
**other scenes' positives** without looking at the requested hue.

**Construction.** For each selected positive on the same 64 × 64 grid,
regress chroma on that image's luma and an intercept, as in the
earlier palette method. For each neutral, exclude the positive for
that scene. Take the coordinatewise median of the slope and intercept
matrices from the other 15 positives. Remove any luma component from
both coefficient vectors. At each pixel of the neutral, keep luma and
substitute this estimated chroma at that luma. Use the resulting
difference as the target. The routine receives no effect ID, reference
knots, grades, original prompts or held-out inputs. It assumes a
photographic print using a single ink palette and directly enforces
constant luma. It will not express an effect requiring different
parts of the image to change independently.

Make a paired negative control by estimating the curve from 15
other *neutral* images instead, never consulting a positive. A
hard-coded grayscale conversion already solves the mathematical
silver task. Any claim about learning a specific palette from
positives must come from the two tinted effects and corresponding
controls. Their standard was estimated on development images under
an affine model, so also compare blind visual outcomes. No attempt
to learn this specialized method from the ink drawings.

**Collection.** Use exactly the 32 × 2 agreement schedule and rank
in a second arm called `minimum`. Purchase 32 neutrals and only the
first attempt at each. If there are fewer than 16 eligible scenes,
buy second attempts on invalid scenes in order until there are 16
or no such scenes remain. Recalculate the agreement ranking on
the actual purchases. There is no foreknowledge of the results of a
second attempt. Both schedules must allow the same number of
teachers up to 16. Charge every attempted image. This is distinct
from the constant-cost fallback that leaves a complete baseline
unchanged. It can change a complete selection.

**Checks.** Include minimum in the same anonymous teacher evaluation.
Compare direct and palette on it as before. Add shared and shared
neutral-only targets on agreement and minimum. Keep the same three
seeds, both learners, exact controls, 1× held-out measurements, all
failed collections, and the blind visual test on the first eight
evaluation scenes at the first game seed. In the additional blind
test show the two new targets on both plans. Also report first-seed
convolution checks for these four new cases where available. No
additional rendering or training-seed search.

Separate two questions. At fixed full cost, does shared outperform
palette on agreement? At fixed shared construction, what is lost by
reducing collection? Tabulate all six collections. Require all clean
controls for the relevant styles, no wrong-style 1× successes of the
new shared estimates on positives, at least four of six raw game
passes in **each** tinted style and more successes on each than its
matched neutral-only control. Both the numerical and separate visual
readings must favor positives over neutral-only examples in each
tinted style to claim a positive-specific signal. A cost result also
needs mean cost at most 76.8 (20% savings), no net loss of successful
raw fits overall and at most one lost fit per style against full
agreement with shared construction. Do not declare equivalence or
generalization beyond these six collections.

## Does the cheap solver predict the size of the improvement?

The first batch of released RGB fits is still in progress. We have
seen no outcomes on the 240 evaluation draws. The existing [prediction
table](stock.py) measures whether both learners agree on individual
requests. Correctly predicting common successes can make that rate look
good even when a solver fails to predict the effect of a decision.

Add a paired diagnostic of the change itself. For every draw take
the difference of the two raw 1× success bits under a comparison.
Then subtract the fast learner's difference from the released game's.
Keep both learners, both arms, and all missing fits together. Use the
same 10,000 stratified request resamples. Compare the 95% interval for
this difference in changes to **±5 percentage points**, the same scale
as the original improvement threshold. Also report the 3 × 3 table of
loss, tie and win predictions, and separate coverage of the requests
where the released game actually changes outcome. No p-values, pooling
of tests, additional optimization, or new fits.

The main question concerns 24 × 3 versus 32 × 2 with the new rank on
the same 240 requests. Show both component steps, targeted retries,
rank against exact direction ablation with both readers and the two
reduced budgets separately. With a coarse reader there are 120 draws.
A sign match or high overall agreement alone is insufficient to claim
similar magnitudes. Treat an interval strictly within the band as
compatible with that tolerance for this panel only. Disagreement on
particular draws can remain. Preserve every original outcome and
screen regardless of this diagnostic.

Time the fast learner over the same 20 original shards with process
startup, request creation, collection and fitted parameter export as
in the stock fits. Use summed user and system CPU seconds for both and
exclude the separate scoring pass. Verify raw predicted outputs by
replaying the exports. Cost comparisons apply only to this CPU workload.

## How much can a creator get from sixteen paired checks?

The complete review order minimizes the number of checks while
preserving a specific result. Some creators can only afford a fixed
amount of review. Before opening U, V or W, lock a **budget of 16
checks per concept** (one check per teacher slot) in the same order.
A check means reading one OFF and ON together, including preservation.
Keep any uninspected incumbent in preference to a challenger. Only
certified improvements can enter. This may miss good alternatives.
It does not promise the exact full selection until all needed checks
are complete.

Stop just before the first inspection that would exceed the budget.
Think of the unobserved incumbents as useful and the unobserved
alternatives as unhelpful. Apply the existing protected replacement
to this completion of the grades. Record inspected IDs, changes and
ordered slot IDs. Confirm every added pair has a favorable inspected
vote, every removed pair an unfavorable inspected vote, and all
sixteen chosen pairs have distinct scenes and pass the same validity
checks. No changes to the policies, gates, full-menu ceilings or
original choices.

Apply this to the **same valid pools and selector S**, whose full
choices and prior reference are known. Save the choices before
seeing the new votes. Use the separate U, V, W majority on these
236 pairs for scoring, never selection. Require at least four extra
useful slots across 80 relative to the incumbent, at least 80% of
the gain from a complete S review, no loss over two slots per
concept, and at most half as many checks as full challenger-first.
This screen only supports a new trial. Show the development reference
D, E, F, sensitivity to agreement of U and V alone, and budgets of
0, 8, 32 and unlimited. The order was developed on the same images.
No tuning on either test reference. All of these are cost replays with
fixed answers, without charging for the new evaluation votes. A
different sequence or shorter context could affect live judgments.


## What should get a second inspection?

The 702-option audit met the trigger to examine the scalar scores. Of
207 pairs that failed only the quality or match check, 43 had a passing
match and low quality, and 164 were low on both measures. No measured
quality exceeded the match score. In this data a low match always
implies low quality. Report their overlap and the opportunity in each
group, holding all other checks fixed. This is a post hoc breakdown,
with no causal attribution to a scoring component.

Before any new ratings, test a **review queue** on separate stored
data. A flag requires two passing structure checks, acceptable OFF,
positive gain, match ≥0.50 and quality <0.50. This is for auditing
the scores. Keep all flagged pairs out of training. For comparison,
also audit pairs failing both checks, without pooling them with the
flags. Never relax a hard check, use the review as an automatic
override, or combine votes across tasks.

Use a separate archived request for a full-scene paint treatment. The
request was chosen for having the largest known pool of quality-only
flags among available single-request archives with 16 retained teachers.
The 213 comparisons consist of 167 valid, 44 flagged and 2 failing
both. Its record, images, specifications and ratings stay private.
A successful positive should look painted in transparent washes on
paper with value variation and organic pigment edges or brushwork.
Flat pastel color, blur or an unchanged digital drawing is insufficient.

Separately, the earlier evening request has 41 valid, zero flagged
and 39 failing both. Its valid-pair grades are known. Use a new
independent order including all 80 to check the double failures as
a separate diagnostic. Preserve the same lighting definition. Exclude
119 starts with unmeasured positives, as well as all ambiguous or
failed structures and nonpositive gains. Count distinct authored
prompts in both tests, collapsing retries.

For each request mix all three groups. Have one blinded AI session
review the pairs in a randomized order. Require a complete vote for
effect, identity of subject and shot, and integrity as above. Lock
the referrals before reading three other sessions' separate grades.
The reference requires two useful votes, with unanimous and separate
reader counts for sensitivity. Record which failures are also useful
according to the reference, the number caught by the reviewer and
the additional distinct scenes relative to valid pairs alone. Report
the 16-slot ceiling even when many more than 16 scenes have a useful
pair.

Pay for one review per flagged pair in the proposed queue. The blind
evaluation requires additional readings on all three groups. Regard
the queue as worth a separate human audit if at least five **distinct
flagged scenes** have a same-pair useful vote from the reviewer and
reference, and at least 75% of forwarded flags are confirmed. Raising
the ceiling requires useful flags on otherwise missing scenes and
room under the cap. Report these tests separately. Archived flags
and decisions cover one chosen request. This check cannot estimate
how often new users would benefit.


## Can we keep the training game on a much smaller problem?

The fast solver changes the learning objective. Try a middle ground
for the two RGB toys, which have a linear adapter and a critic that
takes inner products. The original game fits are finishing. These
outcomes are still unopened. Keep all earlier comparisons intact.
Predefine this separate replication before inspecting the originals.

For each selected pair, write the 4,096 neutral feature rows as
X and the RGB differences as Y. Use thin QR of X alone, X = QR,
in double precision. The new neutral rows are R with three zero
rows appended. The first target rows are QᵀY. In the remaining
three rows put the triangular factor from QR of Y − Q(QᵀY).
Preserve the joint matrix of inner products of X and Y, including
the residual. The neutral depends only on X. Supply the 16 RGB
vectors as a genuine **packed** response of shape (1, 16, 3), using
the released continuous_packed domain. Do not reinterpret them as a
spatial image. Keep the 16 examples, full batch, whitening, initial
weights, raw gain convention, learning rate, scale, sigma, seeds and
128 steps of the released game. Use the exact same ordinary inputs
before compression. No changes to ParticleGAN, its optimizer, noise,
loss, gradient path or penalties.

This construction preserves deterministic linear dot products for
each example. Random draws and training can depend on dimension,
layout and numerical precision. Do not claim identical games or
trajectories. First check matrix reconstruction, predictions and
two clean operators on development seeds with no tuning. Require
a numerically valid packed fit and both clean effects working at
1× before running a large replay.

Use the same 240 requests in 20 shards, starting with the original
four arms. Add full agreement, its exact direction ablation and
both corresponding coarse arms on the same 120 coarse requests.
Use the same held-out drawings at **full resolution**, scoring and
wrong-effect checks. On the main combined agreement versus balanced
contrast, require the 95% interval on the difference in paired changes
to fall strictly within ±5 percentage points of the full game, at
least 95% matching outcomes on each of these two individual arms,
at least 23 clean passes per 24 in each cell and zero wrong-effect
passes. Count changes with the correct sign separately. Report the
same diagnostics for breadth and retries plus the ranking and its
direction term. Treat these as secondary.

Time the original four-arm replays only, using summed user and system
CPU seconds as above. Charge materializing the high-resolution
teachers, the reductions, startup and the export. Require at least
a twofold speedup for practical interest. Never substitute this
surrogate into the full-cost trials. Avoid extrapolation to
nonlinear critics, denoising or native Anima training.


## Can we supply an effect that scarcely appeared in the original menu?

In the all-option Anima audit, even a perfect selector with access to
every recorded alternative could find only three useful iris scenes
out of sixteen. The 174 attempted positives accumulated 171 individual
readings with at least one unknown. If the relevant part of the image
is too small to inspect, change **what is framed** before collecting
a teacher. This is a new, separate test on SD-Turbo with no Anima
prompts. Do not compare across models as if these were paired requests.

Use two independent panels of 24 adult portrait descriptions. For
each description and its seed, compare a head-and-shoulders portrait
with an extreme close-up of one open eye. Hold the subject details,
photo cues, light, noise, three positive wordings, 384 px resolution
and all renderer settings fixed. Each framing gets its own neutral
and three positives. Use the same one-step model, 96 renders per
framing per panel and **384 renders in total**. Each framing requires
one set of descriptions, no extra retries. Publish the exact prompt
generator and seed range before rendering. Neither framing can see
the other's results. Do not tune or discard failed examples.

Use the existing definition. A clear effect requires unmistakable
colored glass panes with dark leading **inside the anatomical iris**.
Ordinary sparkling eyes, glasses, external lenses, frames or straps
alone count as absent. Mark partial for a plausible stained-glass
pattern inside the iris missing distinct pane boundaries. Mark
unreadable when the eye cannot be judged. Require the same subject
and shot, similar pose, viewpoint and layout, and an intact positive.
In a single eye, check the same visible eye, gaze and lid shape and
the surrounding features. Full-face identity cannot be established
from a crop. Report the difference in scoreability separately.

Each panel has one selector and three separate evaluators. Give each
a shuffled mix of its 144 pairs without method, scene, prompts,
render scores, decisions or other judgments. Framing itself is
visible. Lock the choices made by the [ink rule](ink.py) before
opening any evaluation. It needs a readable increase, match and
integrity. Prefer clear positives, then larger increases, then
stored order. Use at most one per description and leave short
collections short. A useful pair requires two complete votes as
in the print study. Count unknowns as misses. Report eligible,
selected, useful, unknown, matched and intact counts, the maximum
distinct useful scenes capped at 16 per panel, and scene gains and
losses with any useful option. Count performance by positive wording
to identify possible distractions without choosing a winner.

The primary comparison is useful teachers out of **32 slots** per
framing. Require at least four extra useful teachers overall, no
decline on either panel and improvement on both in distinct scenes
with a useful option before proposing an expanded framing trial.
Report whether 16 training examples are available separately. Even
a successful result would concern acquisition only. A close-up
teacher could fail to transfer to ordinary portraits. Never use
these images in the print experiment or as training data.


## Can a common edit remove accidental changes and save a third of the renders?

The earlier cheaper schedules depended on a strong reader. In the
synthetic problems each true edit is the same linear filter in every
scene. If one feature changes by different amounts across teachers,
that component could be unwanted. Estimate a common edit from **only the
16 chosen pairs**. Supply a cleaned change at each original neutral.
This uses a strong assumption about the desired transformation. It is
inappropriate when different scenes need different effects.

The earlier 240-draw breadth comparison is known. The extra rankings,
packed fits and lower-budget checks are still running. Keep those
comparisons unchanged. Use fresh seeds for both search and deployment
in this separate experiment. Use the original ten cells, 48-start
stream, targeted and coarse readings, and 1× criterion. No oracle
strength selection. There is one matched training seed per request.

1. Use exactly [the minimum schedule](prints.py) from the print study.
   Buy all 32 first attempts. If necessary, buy second attempts in
   scene order only where the first failed, until 16 scenes qualify
   or no chances remain. This preserves whether 32 × 2 would fill.
   Apply the fixed agreement ranking on the paid pool. The full
   32 × 2 comparison uses the identical ranking.
2. For each teacher estimate the RGB change filter A by least squares
   from its 13 neutral features and the observed difference, with
   0.001 ridge. Compute the entrywise median m of the 16 filters
   and median absolute deviation d from m. Keep
   `m × max(0, 1 − k × (d/|m|)²)`, defining zero entries as zero.
   Try k in 0, 0.25, 0.5, 1, 2 and 4. A shared entry with little
   variation keeps most of its magnitude. Greater variation suppresses
   it regardless of sign.
3. Either keep that scale or rescale the common filter to the 25th,
   50th, 75th or 87.5th percentile of the original 16 magnitudes,
   limiting the multiplier to [0.5, 1.5]. Measure every magnitude on
   all 16 paid neutral feature maps combined. Mix the common change
   at each scene with that scene's actual change, using common weights
   of ½ or 1. The baseline pooled control uses one least-squares
   filter fitted on all 16 raw pairs without suppression or rescaling.
4. Score all 60 settings with the fast learner on 32 new draws per
   cell from 800000 + 1000i. Maximize total raw working sliders across
   both readings, then passing scenes, then prefer earlier grid order
   (k, scale, common weight, in the orders above). Do not use the test
   to choose a method or adjust the goal. Record the winner and counts.
   The two readings of a request share exactly the same renders.
5. Confirm on 128 new draws per cell from 810000 + 1000i. Compare
   full-cost agreement, minimum with raw pairs, minimum with pooled
   regression, and minimum with the locked recipe. Include the same
   locked recipe on the full-cost selection. As an extra stress, apply
   the minimum recipe in a randomly rotated feature basis per request
   and transform back before fitting, keeping all images intact. This
   changes what a sparse coordinate means. It tests how much the
   result depends on the hand-designed basis. Neither diagnostic can
   change the chosen setting.

Repeat on **16 further fresh requests per cell** from 820000 + 1000i
with the released full RGB game, the original 128 steps and the same
fast learner on each selection. Include exact training, the original
balanced 24 × 3, full agreement, direct minimum, pooled regression on
minimum and the new minimum recipe in every cell. On the first eight
per cell include full agreement, direct minimum and the new minimum
recipe using coarse grades. Preserve incomplete requests. Compare
the fast and full changes, including losses, using the same paired
resamples and ±5 point band as before. The linear filter used to
construct a target could be used directly on these toys. Also
report its own untrained 1× result before drawing conclusions about
the need for another fit.

The main comparison is the **new rule against full agreement on the
160 fresh draws at 1× using targeted grades**, with a mean render
cost of at most 76.8, a paired 95% lower bound above −2 points and
no cell losing more than five points. Require at least 15 clean
successes per 16 draws in every cell and zero wrong-effect passes.
To credit the new construction rather than just the purchase plan,
also require at least five points gained against direct minimum,
a positive lower bound and no loss above five points in any cell.
Report the pooled regression comparison separately. Only credit
a benefit beyond pooling if its paired lower bound is positive.
Coarse results are a separate sensitivity check. The fresh draws
check transfer across proposals and fits of these two operators.
They cannot establish transfer to new effects or image models.

## Can a few retries close the gap?

On the cheap test the median at median magnitude improved the minimum
plan substantially but fell behind ordinary full-cost agreement.
At 96 renders the same construction with coarse review gave 1,243
successes, up from 1,126. Keep the locked constructor unchanged. The
new 160 game draws have not begun. Add a separate full-cost arm and a
search for a middle price before running them. Keep the original
low-cost question and its gates.

- Always buy the minimum plan first. It makes 32 first attempts,
  then any retries needed to find 16 eligible scenes. On that paid
  pool, count eligible scenes, clear eligible scenes (review at least
  one on the scale of [evidence](../policy.py)), and clear eligible
  scenes with direction distance ≤0.35. A short pool that cannot fill
  stays short.
- Choose **total** second attempts from a base of 6, 8, 10 or 12.
  Try that base alone or add one of the following deficits, which
  may be negative. Use 22 minus eligible, 14 minus clear eligible,
  or 12 minus clear consistent. Bound the resulting count between
  the second attempts already spent and 32. Do not use the outcomes
  of any future attempt to set its price.
- Among scenes still having only one attempt, prioritize the weakest
  valid first grades by the existing agreement score without the
  framing bonus. Place invalid scenes first, last, or between the
  two halves of the valid ladder. Within invalids break ties by the
  original order. Pick all retries at once. Recompute the ordinary
  agreement rank on the final paid set. As a control, spend the
  same number of attempts from the same minimum pool, assigning the
  optional ones in random order.
- Use 32 fresh development requests per cell from 830000 + 1000i,
  testing all 48 schedules with both readers. Among plans spending
  at most 76.8 per request on average under **each** reader, maximize
  the sum of raw successes, breaking ties by passing scenes, fewer
  renders and listed order. Among eligible constant budgets also
  lock the best one separately. On 256 new requests per cell from
  840000 + 1000i compare the winner, fixed cap, randomly placed
  retries, minimum and full cost with common targets. Include the
  original full cost and the chosen middle price with raw targets.
- On the same 160 fresh game draws and 80 coarse readings as in the
  preceding section, add only the new middle price and full-cost
  common targets. Compare the middle price to ordinary full
  agreement at 1×. Apply the same cost and qualification gates.
  Compare to full agreement with common targets separately. Also
  report full-price common targets versus full-price raw targets,
  as a test of construction alone. No new statistical units.
  Report paired change, losses and worst cell separately for each
  reading. Do not attribute gains to retry placement without a
  positive lower bound versus matched random placement in the fast
  test. The related comparisons are exploratory.

For clarity before the 160 fresh game draws, the earlier wrong-effect
control used the multiplier selected on known calibration references.
Require **both** that control and the wrong effect at unadjusted 1×
to yield zero passes here. Keep them separate in the exports. Neither
control changes the 1× endpoint or chooses which fit to use.

## Will the same median edit work on a real generator?

The search chose ten second attempts, prioritizing weak valid edits.
In its separate fast confirmation it used about 74 renders and lost
one net first fit in 2,560 under targeted review. The new game tests
have not started yet. SD-Turbo confirmation rendering is under way.
No scores or visual judgments from those images have been inspected.

Apply the [exact ten-retry rule](results/middle.json) to each of the
six 32-scene print collections before opening any evaluations. Keep
all original gates, the two original schedules as separate controls,
the 16 slots and the direction-based ranking. Use the paid print
measurements already specified. No extra image is needed. Call
this purchase `middle`. Include its ordered choices, costs, teacher
judgments and direct and palette targets like the other plans. Add
the original shared palette with positive and neutral-only inputs,
including the first-seed output inspection for both.

At each of the three prices (minimum, middle, full agreement), also
apply the exact [median construction](results/consensus.json) to the
four neutral features [R,G,B,1] and observed, direct RGB differences.
The only change from the toy is the existing decoder feature bank.
The constructor takes products of the 64 × 64 area means on the
selected pairs. As a negative control, replace positives with other
selected neutrals, rotating the ordered 16 by one. Preserve the
actual selections, three paired game seeds, fast learner, wrong-style
and clean controls, display rounding and first-seed convolution
and visual checks. Count a shortfall as a failed fit. Use the same
blind first eight outputs and shuffled union as the original trial.

Compare the median of direct filters with direct training at the
same price, and with the print-specific shared palette. Show both
the numeric and visual counts by style. Use the same signal test as
before, with four of six passing game fits **in each tint**, both
measures above the corresponding neutral-only control for each tint,
all clean checks and no wrong-style raw passes. Report the cost
comparison of middle to full for each type of shared target, holding
the type fixed. Use the same ≤76.8 mean cost, no net loss and at
most one paired loss per style. The primary print tests and the
minimum-cost shared palette test keep their original cases and
criteria. A win on the synthetic operators need not transfer here.

## Can past game fits correct the cheap forecast?

The first 240-draw test showed that the fast learner overstates
absolute working rates. The new 160 full-game draws have not started.
Try to predict a **probability** of a raw 1× pass from the fixed
fast estimate and errors on previously released training data.
Keep every learner, collection, gate and earlier forecast unchanged.
This diagnostic is about the estimate of a decision's effect. Do not
use it to pick teachers, change the reference, or re-grade an outcome.

Use the [previous 48 draws](../results/field.json) as a bank of
training errors. For each of the four earlier arms recover the
neutral-only whitening transform used at training. Let R be the
upper Cholesky factor of the mean of XᵀX over the 16 teachers, plus
10⁻⁸ I before factorization. Let W be the quick regression and V
the exported game filter. Store R(V−W), the fitted response RW and
the square root of mean squared residual length per teacher.
These statistics use only observed teaching images. Keep separate
banks of 24 prior training draws for each edit.

On a new complete collection try one residual per previous draw,
retaining all 24 draws. Try using that draw's clean residual, the
one from the arm nearest in training residual length, or the one
nearest jointly in residual length and fitted response. Use Euclidean
distance and original arm order to resolve ties. Multiply the chosen
errors by 0.5, 0.75, 1, 1.25 or 1.5. Convert back with the inverse of
the current R and add to W. Score each prediction using the new
synthetic request's test images exactly as in the original fast
estimate. The predicted probability is the fraction passing at 1×.
Short collections still give zero. Neither the new game outcomes
nor test images can influence which errors are selected.

Tune one of these 15 models on the already reported 240 requests
using just the original balanced, retry and breadth attempts (720
rows). Minimize mean squared probability error, also called Brier
score, breaking ties by listed order. Compare against both the raw
0/1 regression prediction and a simple frequency estimate. For the
latter use observed game successes among complete development rows
with the same effect and raw prediction, adding one success and
one failure. Freeze the model and the 1,680 predicted probabilities
on the 160 fresh requests and coarse subset **before** training on
any of them. This uses earlier paid game results. The additional
cost covers reusing these results without refitting.

Primary forecast check is ten retries with the median against
full-cost direct agreement, targeted review, all 160 requests.
For each request take the difference of the two predicted
probabilities and subtract it from the change in the actual pass
bits. Require the 95% interval for the mean discrepancy strictly
inside ±5 points as before. Separately average squared probability
error over the two plans within a request. Require a positive
paired lower bound for the reduction versus raw to credit improved
probability forecasts. Report the same comparison with the simple
frequency estimate, paired uncertainty, the calibration of each
plan and a separate coarse reading. Use the existing ten-cell
paired bootstrap throughout. Do not treat lower probability error
alone as sufficient evidence for predicting the size of an effect.
No claim about other learner classes or new requests outside the toy.

## Do the displayed RGB values give the same decision?

The RGB game and cheap score test floating-point changes before any
display clipping. The offline explorer shows clipped eight-bit pixels.
Check how often this distinction changes a verdict. This is a
diagnostic after opening the original 960 attempts and before opening
the ranking, cheaper plans, packed game or new 160-request outcomes.
It does not change any result or choose a method.

Use all stored game weights and their exact held-out drawings, keeping
short requests as failures. Verify the pass count at 1× by directly
rendering RGB differences for every scene before clipping. Test the
other effect at 1× as well, including on the early draws where only
the calibrated wrong-effect check was required. Separately clamp
the neutral, requested, predicted and wrong-effect reference images
to [0, 1]. Multiply by 255 and round to nearest integer, resolving ties
to even. Use the same thresholds on the resulting pixel differences.
Report the changes from failure to success and vice versa, by plan.
Keep full-precision parameters for both. Include the packed fit only
as a separate model. Do not infer human visual approval, perceptual
distance or an independent replication from the extra computation.

## Checklist before any print choices or evaluation

A code review caught a missing comparison in the planned eight-image
inspection. To implement the declared same-price contrasts, include
**both direct and palette** for the minimum plan, exactly as for
middle and agreement. The three prices each have these two targets
plus four shared targets, including their negative controls.
The other agreement controls, two alternative selectors, exact
teachers and zero dial remain in the inspection. Verify the same
first-seed fits at the decoder convolution when available. This
requires no new training, images or decisions about which arm to
present. Apply the clean control to all three styles, silver included,
when assessing the general median. Keep the original shared palette
signal criterion on the two tints and report the all-style check on
that plan separately.

## Which part of the ten-retry plan helps at a fixed price?

**Separate matched diagnostic.** The preceding 1,680 forecasts have
been frozen. Training on those requests has not started. The fast
test favors putting spare attempts on the weakest valid edits. The
primary game comparison changes both price and target construction.
It cannot tell us whether using the median helps at the intermediate
price or whether a random order would do equally well.

Keep the 160 new requests and 80 coarse repeats. Cross the two
placements of the optional retries (random, weakest valid first)
with the two training targets (observed, median). Every cell in
this two-by-two comparison pays the same cost **on each draw**.
Use the exact randomization of the earlier fast experiment,
including its seed. Both start from the same minimum collection.
Neither sees a candidate before paying for it. Keep the agreement
rank, framing bonus, 16 scenes, 128 steps and paired training seeds.
Raw and median targets for one placement use the identical ordered
teacher list. Reuse the already planned ten-retry median fits.
Archive all four ordered selection digests, costs and raw fast
forecasts before running the 720 additional attempts. Report these
separately. No additional independent requests or parameter choices.

On the 160 targeted draws, measure the cost of **removing each part
from the chosen recipe**. First replace median with direct training
at the chosen placement. Then replace the chosen placement with
random order at the median target. A positive value means the chosen
recipe was better at raw 1×. Use the original per-request bootstrap.
For the two removals show 97.5% two-sided intervals (1.25th and
98.75th percentiles), along with the ordinary 95% intervals. Credit
a component on this experiment only if its adjusted lower bound is
positive and both clean and wrong-effect checks pass. Keep the five
point improvement and five point worst-cell limit for labeling a
gain large. Do not use this check to revise any earlier threshold.

Show the other two edges and the difference of the placement effects
with and without the median as descriptive results. Neither pair of
edges can be added without specifying which route was taken. Repeat
the table with the fast fit on these exact teachers and the second
reading on the 80-request subset. Check the sign and the existing
five-point tolerance of the paired fast prediction errors. Assign
zero to incomplete fits and keep their actual costs. These analyses
share outcomes with the main comparison.


## Can half the full fits recover the change on the whole panel?

The fast learner predicted a gain of 17.50 points on the original
240 requests. The released trainer gained 22.92. Few cheap fits
failed at the better rank, leaving little room to predict a further
gain. On the fresh 160 **targeted** price comparisons we have already
seen all [pre-training probabilities](results/predictions.csv) but
have not begun any game fits. The full game comparison will still run
in its entirety. Add one audit of a cheaper way to measure it. The
aim is to recover the finite panel's mean paired difference, including
the particular training seeds, with half its two-arm evaluations.

1. Compare ten retries with the median against full direct agreement.
   Let `p` and `q` be the frozen residual-based probabilities for that
   pair. Its predicted gain `f` is `p − q`. Use `p(1−p) + q(1−q)` to
   order requests by uncertainty. This gives priority to ambiguous
   predictions. It need not be a good model of actual variance.
2. Pay for both game fits on the top 60 requests. Of the remaining
   100, randomly sample 20 without replacement and pay for both fits.
   Give everyone a chance of review. Use independent NumPy permutations
   of the canonical request order with seed 850000, first for tie
   breaking and then for sampling. Each permutation assigns keys to
   the 160 requests. Lower keys come first. Rank on integer counts out of 24
   to avoid round-off in ties. Record the sample before training.
3. For each audited pair observe the actual signed change `d` at raw
   1×. Add the mean predicted gain over all 160 to the sum of the
   observed errors `d − f` divided by 160. Count errors from the top
   group once and those from the sample five times. Conditional on
   this finite panel and the ranking, each error contributes once in
   expectation, even with poor predictions. Do not clip the estimate.
4. Run the same calculation with no prediction correction on that same
   sample. Also use an ordinary random 80 from the sampling permutation
   with and without the correction. Compare draw errors and exact
   sampling root mean square errors in percentage points. For a
   remaining population of size R and uniform sample of size m, the
   variance is `(R/160)² × (1 − m/R) × S²/m`. Compute S² with denominator
   R−1 over that remainder, using errors for correction and observed
   differences otherwise. Include an additional reference using a
   random eight per cell without correction, summing within-cell
   variance contributions with squared weights. Use the same ordering
   of random keys within each cell.

Require ≤2.5 points of sampling root mean square error for the proposed
estimate, strictly lower than for both plain random designs, and ≤5
points absolute error on the locked draw. Show the same-budget controls
regardless. This diagnostic uses all outcomes to measure error, none
of them to set the sample. It adds no new independent draws. It cannot
certify the clean controls, the worst cell or the safety of a rule.
Those still need full checks. It excludes the one-time cost of learning
from earlier game fits and the cost of the cheap forecasts themselves.
It measures sampling error for this panel. It cannot establish
uncertainty on future tasks or the chance of meeting the two-point cost gate.


## Can earlier training errors explain the eight missed forecasts?

**Retrospective diagnostic.** On the opened 240 requests and their
120 coarse rereadings, none of the eight paired intervals for game
minus fast landed inside ±5 points. Revisit them using the 15 existing
probability models and the simple frequency control. The fresh
160-draw forecasts, half-panel check and all planned fits stay fixed.

Leave out one of the five prompt conditions at a time. For each
held-out condition use the other four conditions, both edits and
all 24 draws. Use **only** the three original development arms
(balanced, retry and breadth) for choosing a model. This gives 576
rows per fold. Minimize mean squared probability error with the
original grid order on ties. Use integer success counts out of 24
for exact ties. Fit the simple control using only complete training
rows of the same edit and fast outcome. Add one success and one
failure. For both predictions a short collection still earns zero.

Compare mean predicted and measured changes at 1× on the same eight
contrasts. Score the difference between the game and the estimate
on 10,000 paired bootstrap resamples. Refit the probabilities and
select the prediction rule again within each resample. Resample
requests within the same ten cells as before. For the coarse subset,
resample the first and second half of the draws separately. Use both
halves for training and only the first for the held-out scores.
Keep the original historical error bank fixed. Compare the raw
bootstrap to the published one and report the same ±5 point check
for each method. These are overlapping contrasts. This diagnostic
can explain failures of the earlier screening tool. It cannot
validate a new recipe, establish transfer to different edits or
replace the prospective price experiment.

## Can sixteen paired checks improve the photographic teachers?

We have seen the first [teacher audit](results/print-audit.json).
The two primary proposal and ranking comparisons gained three and
one useful examples respectively. Explicit descriptions in front
of and after the scene filled six collections. They gave 38 useful
teachers in 96 slots under the agreement rule. Training on the
original choices is under way. No decoder results have been opened.
This is a **separate, exploratory transfer test** of a rule from
the Anima archive. Keep the original studies unchanged.

1. Use the two fixed 32 × 2 menus (rotating wording and the two
   descriptions) at the original agreement rank. Freeze the same
   hard eligibility checks. The first uses 208 eligible pairs and
   the second 245. Their union has 374 eligible pairs among 643
   distinct purchases. Each method still pays for 96 renders per
   collection. No extra images, new prompts or altered thresholds.
2. For each print, obtain a fourth AI reading of the eligible pairs,
   individually shuffled across menus and panels. Use the original
   definition of a useful pair. The reader has no access to the
   earlier votes, membership in any plan or selection decisions.
   This lets us replay alternative inspection budgets from the
   same answers. Report the real effort of obtaining the ratings
   separately from what the policy consults.
3. Apply [the frozen Anima policy](limited.py) without fitting it to
   prints. Use the original 16 ordered choices as incumbents. Use the
   [original per-image score](retry.py) in place of the archived
   priority, breaking ties by position in the menu then action. A
   paired reading must approve a challenger and disapprove its victim
   to make a replacement. Never query an ineligible or unpurchased
   option. Keep an incomplete collection unchanged with no checks.
   Freeze ordered choices and query order for 0, 8, 16, 32 and
   uncapped review before obtaining new reference votes.
4. Three other AI sessions per style independently review **all**
   643 pairs, shuffled across conditions and including rejections.
   Use readers who did not inspect these print pairs before.
   Count at least two complete votes as before. Recalculate the
   baseline on this same new reading. Measure the ceiling in useful
   distinct scenes per menu capped at 16, with and without the hard
   checks. Neither hindsight ceiling is a selection recipe.
5. Primary comparison is **16 checks against zero on descriptions**
   with agreement (the menu with six complete collections). Use
   the original +5 overall, at most two lost per style screen. Also
   report panels, other limits and the same comparison on rotated
   wording. Keep this separate from the original teacher audit even
   when it gives the same counts. Readers from one model family may
   agree on errors.

For the primary menu only, train on the 16-check choices even if
the teacher screen fails. Use the same three training seeds, step
count, direct and palette targets, fast comparison and evaluation
on the 64 displayed images as the original `visual_agreement`.
Reuse its existing zero-check parameters. Seal the new parameters
before scoring. Report paired changes, wrong styles, clean controls
and displayed passing-scene counts. This additional check measures
numerical fidelity only. It does not change the separate blind
inspection of the original decoder outcomes.

## Which single answer would change the most choices?

The protected rule has now chosen four swaps in 96 paired checks on
the description menu. Even four perfect swaps cannot meet the
five-pair screen. The separate majority on the 643 paid options has
not started. Leave the protected test intact and try one change
before asking the reference readers. This is a new follow-up prompted
by the number of changes. The first teacher audit and the d-reader
choices are already available. No new render, training labels from
the other panel or tuning on these answers.

Use exactly the same priority order as [protected review](limited.py).
Give the N eligible candidates values (N − j + ½)/N for positions
j = 1 through N, with the current 16 choices ahead of alternatives.
Use these ranks as rough probabilities for allocating questions.
They are not calibrated. To choose 16 items, sort by current value,
break ties by initial order and take the first 16 distinct scenes.
This maximizes the sum of the values. Keep the returned set in
original slot order, filling vacated slots with new choices in
priority order. An incomplete collection again stays unchanged.

- For each unread option, compute the best achievable sum with
  its value set to one and the best with it set to zero. Weight
  these by its current estimate and the complement. Ask about the
  option with the largest expected improvement over the current
  maximum, breaking numerical ties at 12 decimal places by original
  order. Set the answer to one for approval, zero for rejection.
  Leave all other values unchanged. Repeat for 16 inspections.
  A previously rejected teacher can now be replaced by an
  uninspected option. Keep hard eligibility and distinct scenes.
- Use the same updating and final selection for two equal-cost
  controls. Check all 16 initial choices, or a random 16 eligible
  options in one draw with NumPy default_rng seeded by the original
  print schedule seed and 20261226. Also show checking every eligible
  pair. Verify that no inspection reproduces the original choices
  and the all-answers result keeps the same set as full protection.
  If there are ties among approved choices, report any difference
  between the two complete sets instead of assuming equality.
- Freeze the new checks and choices **before the new majority reads
  the images**. Compare the active rule against both zero checks
  and the protected 16 on the description menu. Look for five
  additional useful teachers and no loss over two per style against
  both. The rotation is a separate sensitivity check. Require the
  same margin against each static 16-question control to attribute
  an advantage to the adaptive ordering.
- Replay the order on the five earlier Anima requests, using their
  original priority and selector and the evaluation from the
  separate 702-pair audit. Their votes are already known. Report
  this as a retrospective check with no tuning or statistical credit.
  If the print rule clears the first two comparisons on descriptions,
  add the exact same 48 decoder checks for it, still without changing
  the original results or adding to the number of independent draws.

## Does the result survive the ParticleGAN 0.20.1 update?

The [development branch](https://github.com/HyperGAN/particle-sliders/commit/14e01df6880af0bc8c24a8ee133a3bffb3b647f8)
moved to 0.20.1 while the price experiment was running. Keep every
original run on 0.20.0 and keep the earlier targets, selection,
training budget and criteria intact. Before scoring the fresh price
experiment or running the updated game, commit this separate check.
It changes only the release of the packaged stack. Use the 0.20.1
core and ParticleGAN, HyperGAN 2.10.1, the same 2.13.0 torch CPU
path and the release's own Unified v22 defaults. Keep the explicit
training settings including 128 updates unchanged. No optimizer,
gradient, noise or game change in this repository.

Repeat the main targeted comparisons on **all original requests**.
There are no new independent observations. The first panel includes
clean, 24 × 3, 32 × 2 on the original score and full agreement
(240 × 4). The fresh price panel includes clean, 24 × 3, full direct
agreement, minimum direct, minimum median, ten-retry median and full
median (160 × 7). Reuse every paid decision, training seed and
held-out scene. Include failed collections in 2,080 attempts. Use
the same two public panel definitions, verify the original ordered
receipts and re-evaluate both sets of saved weights. The test
concerns the drawing tasks only.

For the 240, check the full original-to-agreement change and the
same-pool rank improvement. For the 160, check ten retries with a
median target against full direct. Include the change from direct
to median at full cost and the other costs as diagnostics. Keep
the five-point gain and two-point cost margins and the same limit
on loss per condition. Require at least 23 clean passes of 24 and
15 of 16 respectively per cell, with no wrong effect at either
strength. Report matches on exported coefficients and on individual
1× decisions separately. Compare changes between releases and with
the fast fit using the paired ±5 point criterion. Repeat the
display check. Do not infer that a release has identical behavior
on other models or tasks from these examples.

## Is using a positive from the same scene necessary for a color transfer?

The two print panels are now exploratory. With descriptions in both
positions, [shifting the positive examples](results/color.csv) by one
place gave more passing scenes in 11 of the 12 tint comparisons
(two panels × two tints × three game seeds). Under the released
game the shifted positives reached 247/384 sepia scenes and 329/384
cyan scenes, against 30 and 253 in the matched case. That is evidence
against a simple interpretation of per-scene correspondence in
this narrow setting. A particular shift might also be lucky.

Keep exactly the ordered 16 choices from `visual_agreement` on each
of these four collections. Use the existing palette transfer from
each of the other 15 positives to each neutral, including the ratio
of chroma residuals, and average the 15 resulting RGB changes. Repeat
with the other 15 neutrals only. Include the original shared palette
estimate without the residual term for context. No new hue, scoring
standard, gain, search, reader or render. Check only the cheap ridge
fit against the matched and shifted fits on the original test images.

To justify another collection, require three of four raw displayed
passes with at least one in each tint. Require more passes than
matched, shifted and neutral-only averaging, more passing scenes
than matched and shifted overall, more passing scenes than the
neutral-only average in each tint and no other-style passes at raw
strength before display. This is a screening test on known panels.
Any positive claim needs new collections, controls including clean
training and independent blind inspection of new outputs.

## Can we change the strength of the target before training?

The [74-render result](results/middle-game.json) identified 24 failed
requests out of 160, including 22 outlines. Every failed scene on
that plan exceeded the unwanted-change threshold. The median filter
itself passed 159 requests before training. On the 22 missed outlines
its average projection onto the intended change was about 0.86
versus 0.99 for the other 58. For the 14 outline requests that
the full median alone recovered, the mean projection rose from
about 0.86 to 0.96. Orthogonal error of the teacher moved very little.
These outcomes suggested the next experiment. The 160 requests
now count as development for it.

Freeze one change. Estimate the same median direction from the
same 16 paid examples, then use the **75th percentile** of the 16
response lengths in place of the 50th. Keep the same common bank
of selected neutrals for computing lengths and the 0.5 to 1.5 limit
on rescaling. Do not select the percentile by effect, read a
reference, adjust the game or turn the finished slider up or down.
Use `consensus.Rule(0, 0.75, 1)`. This rule was in the earlier cheap
grid at the minimum price. The simple fast fit chose the median
strength there.

Use the [0.20.1 stack](release.py) on **320 new requests**, 32
per task and proposal condition. Number cells and draw proposals
as in [the 240](stock.py), with seeds 860000 + 1000i + j,
0 ≤ i < 10 and 0 ≤ j < 32. Commit all choices and fast forecasts
before any training on these seeds. Compare seven plans under the
targeted check. They are exact, full direct, full median strength,
full upper quartile, minimum upper quartile, ten retries with median
strength and ten retries with upper quartile. Reuse the exact controls
for the first eight per cell with the coarse check and repeat full
direct, full median and both ten-retry plans on that subset. Charge
for every purchased proposal and count every missing fit as a loss of
the slot. The clean control makes no purchases. Keep the same paired
training budget and the same test for a working slider at raw 1×.

Use these tests in order on the 320 targeted trials with the released
game. Stop credit at the first failure and report every contrast.

1. **Better at equal price.** Ten retries with the upper quartile
   must gain at least five points against ten with the median. The
   95% paired interval must exclude zero.
2. **Cheaper than full direct.** Mean cost must be at most 76.8 and
   the lower end of the interval for the difference in working rates
   against full direct must exceed −2 points.
3. **Cheaper than full median.** Repeat the cost test against the
   stronger observed result at full price on the earlier 160.

At each step no condition may lose more than five percentage points,
so losing two out of 32 in a cell disqualifies a claim. Require at
least 31/32 clean passes per cell and no wrong effect at raw or
calibrated strength. Use the original 10,000 paired within-cell
resamples. Report the minimum and full upper quartile, both effects
separately, the coarse subset and eight-bit display check as
diagnostics. Include the full upper quartile as the comparator
with equal target construction. No claim about a general advantage
for stronger edits or the prints follows from these drawings.

### Can we forecast the effect of strength before spending on game fits?

The prediction that added errors from the first RGB study missed
the ten-retry comparison. The old errors came from a mixture of
direct and exact targets. Here we already have **three common-target
fits per request** under the older release. Test a simpler prediction
matched to the training problem. Use only the earlier 160 targeted
trials at minimum, ten-retry and full median strength. The results of
the 0.20.1 repeat and the new panel remain unseen.

For each fit, use the same Cholesky transform R of the mean feature
Gram matrix as the game. Record the norm of R times the cheap
filter and the residual R times (game minus cheap). For a new
ten-retry filter, find the closest norm within each earlier request
of the same effect, taking minimum, ten, full in that order for
ties. Keep the 24 closest requests by absolute norm difference.
Transport those residuals as in [the earlier test](uncertainty.py).
Apply this rule separately at both strengths. Use all 80 earlier
ten-retry residuals per effect with no matching as a control. No
correction changes a training target or selects a different trial.

Predict the fraction of these simulated fits passing at 1× on
the new request's 64 drawings. An incomplete fit has probability
zero. Freeze those probabilities, the raw fast answers and the
sample before training. The main question is whether the paired
95% interval on the error in the *change* for the 320 targeted
requests fits strictly within ±5 points. Score the two alternative
forecasts and the Brier losses separately. A correct forecast here
is conditional on earlier fits, the same family of tasks and the
ability to score test scenes cheaply on the simulator.

Repeat the [half-price audit](sample.py) on this comparison with
twice as many requests and seed 870000. Take all 120 most uncertain
requests from the 24-simulation probabilities and 40 random others
with weight five. Use the same controls and decision rule, including
uniform and 16-per-cell sampling. Also show the forecast correction
on that last sample. Run **all** game fits to check the result.

## Does averaging the other scenes work on new photographs?

The [small screen](results/marginal.json) passed. The mean of the
other 15 palettes worked on three of four known collections, compared
with one matched and two rotated. There were 234, 164 and 216 passing
scenes out of 256, respectively. The shared palette without residual
transfer also passed three fits. No new game or photographic evidence
entered that screen. Keep the original results. Try this one comparison
on new photographs.

**New images.** Fix [192 more captions](print-confirmation.txt),
32 per collection for four independent purchases, followed by 64
further neutral subjects for testing. Keep groups interleaved as
before. Use the same SD-Turbo pipeline, resolution and one-step
parameters, with noise seed 880000 plus the zero-based row number.
For each collection and each of sepia and cyan, buy a neutral and
the explicit description as suffix and prefix (2, 5) for every
scene. Pay 96 per request. The two tints can share cached neutrals.
Render 640 images for the collections and 64 for the final test.
Do not score the new images before freezing the captions and recipe.

**Teaching.** Repeat the full agreement ranking on the explicit
descriptions. Keep the same 16 ordered choices for all five observed
targets, counting incomplete collections as failures. At fixed
render cost compare the matched palette, the one-slot rotation, the
mean of transfers from all 15 other positives, the same mean using
only the 15 other neutrals and the earlier shared median palette.
Keep the exact teaching control on the first 16 neutrals in every
collection. No fit uses any of the 64 test images. Run the same
ridge fit and three 192-update 0.20.0 fits for every attempt.
Use training seeds 890000 + 1000b + 10i + j, where b = 0 to 3,
i = 0 for sepia and 1 for cyan, j = 0 to 2. These are repeated
seeds on eight collections. Each collection counts as one request.

**Decision.** Use the original held-out 1× displayed score and
unchanged three style references. Compare the counts of first
fits passing on at least 52 scenes and eight per group. Require
the exact response to pass, zero, half and double to fail, all
12 exact game fits per tint to pass and no other-style success
at raw strength before clipping for the control or the proposed
mean. Report the other targets' wrong-style counts as well.
Check the final decoder convolution as before on the first new
test image with each complete first-seed filter.

Repeat blind first-seed inspection on the first eight new subjects
per collection and tint with all six targets plus identity. Share
votes for identical displays within a style and scene. Use the
same visual rubric, three-reader majority, unknowns and missing
fits as before, for 32 visual slots per tint and target.

To support a gain from the mean, require the clean and specificity
checks, at least eight of 12 successful game fits per tint, more
game successes overall than matched and rotated transfer, no net
loss to either in a tint, and more than the neutral-only average
on both the numerical and visual counts in both tints. Also require
at least as many useful displayed pairs as the matched palette
in each tint. Report the shared palette separately. This is a
descriptive decision on eight specific collections. The test
cannot establish a benefit on a different generator or family
of edits.

## Can we spend less on the same photographic prints?

On the original description menu the neutral alone already rules out
six of 32 sepia starts in the first collection and eight in the second.
The ON reading cannot undo OFF > 0.35 or an unreadable neutral. Keep
the 32 neutrals, the same framing groups and all 32 neutral feature
matrices for ranking. Skip both edits of each rejected start. With both
word orders otherwise available, require **identical ordered choices**
to full price on every original and new collection. This saves work
in a live collection with stable seeds. The original trials paid for
all images and keep their original prices.

**Cheap screen on known photographs.** Use the same four original tinted
collections as the [earlier screen](results/marginal.json). Keep the
average of 15 other positives and compare two ways of stopping at a
hard maximum of **74** renders. After all 32 neutrals, buy a description
suffix on every eligible start. While fewer than 16 distinct scenes
have qualified, buy prefixes on failed eligible starts in scene order.
Either stop here (minimum) or use the remaining budget up to 74 on
the weakest valid first edits, then remaining failures in order (ten
retries with savings reassigned). Stop earlier on exhausting the menu.
Use the existing rank and the existing ridge solver. Count short sets
as failures. Check both options against full price on the 64 original
test scenes, including the neutral-only average.

Advance the cheaper option meeting all of the following, breaking cost
ties in favor of the minimum. Require at least as many working fits as
the full average in **each** tint, no wrong-style passes, a gain over
the neutral-only control in both tints and at most 12 fewer passing
scenes overall (out of 256). This tests two schedules. We did not add
other prompt menus or tint estimators. A failure ends the discount
test here. These four collections are development for this decision.

**If it passes**, freeze the cheaper choice before reading any new
photograph or recording any new measurements. Compare discounted and
full averages on the eight new requests with the original 64 new
test scenes and training seeds. Keep the original 96-render
comparison as the primary study, with no change to its gates or
scoring. The discount and its own neutral control form a separate
paired diagnostic. Charge for all 32 neutrals on each request, count
every failed purchase and keep failures for incomplete sets. Count
the whole 24 fits with three seeds per collection, plus ridge results
on eight. Check exact controls, specificity, folding and blind output
judgments as in the full study. Require that the full mean passed its
own test, total price at most 74 on every request, no loss in either
tint on game or visual successes relative to the full average, and
more successes than the corresponding neutral-only control on both
counts in each tint. These counts on eight collections cannot
establish equivalence over new requests.


**Screen result.** The [locked measurements](results/discount.json)
gave three working fits to both discounted schedules. The suffix-first
minimum took 246 renders and passed 221 of 256 scenes. The hard cap
took 296 and passed 232. Only the latter was within 12 of full price
at 234. Keep the six original targets and add the two capped targets
as a separate comparison within each block. Use the same shuffle of
all first-seed images and the same vote on any duplicate display.
Only the six full-price targets enter the primary test. The full test
has 192 fitted or missing rows including the cheap controls. The
supplement has 64. Check the exact same ordered teacher choices for
the full menu after skipping edits of rejected starts.


## Can we tell when a partial audit is precise enough?

The error measures for [the first sample](results/sample.json) need
both fits on every request. In a new search we would like to decide
when to stop using **only results already purchased**. Add this
separate test before any of the 320 strength requests are trained.
Use the 160 earlier requests for development and the 320 for a fresh
check. Keep the full study and its decisions unchanged.

**Sampling.** Start with the committed priority sample. Run both plans
on the most uncertain three eighths of requests and a simple random
one fifth of the rest. That costs half the paired fits. If necessary
add a random quarter of the whole panel from the untested requests
without replacement. For this second batch, permute those remaining
indices in panel order with NumPy default_rng and seed 871000 for
160 or 872000 for 320. Commit both schedules before training. At
each look estimate the change with the same forecast correction,
weighting the random stratum by five or five thirds respectively.
Keep every failure. If both looks fall short, buy all remaining fits.

**Confidence.** A paired outcome is a win, loss or tie. The contribution
from the certainty stratum is known exactly. For each possible total of
wins, losses and ties among the other five eighths, compute the
probability of each sample count by sampling without replacement. Sum
the probabilities no greater than that of the observed counts, including
all ties. Keep the proposed population if this sum exceeds 1/40. Take
the smallest and largest overall changes among retained populations.
Use integer combination counts to compare probabilities.

This gives at least 97.5% coverage at each of the two planned looks.
The probability of missing the true panel average at either is at
most 5% under the sampling design. The same bound holds if we stop
early. Stop only if both ends of the interval are within **five
percentage points** of the corrected estimate. The point estimate
can be biased after stopping. The interval concerns the mean over
the fixed requests. It cannot guarantee anything about new draws,
individual conditions, fit integrity or the ordered cost claims.

Count a useful early stop if it saves at least a quarter of the
paired fits and the full average is inside the interval and within
five points of the estimate. Verify against all paired outcomes.
The extra fits for that verification, the initial forecasts and
the historical training are outside the hypothetical savings.


## What can one archived Anima collection teach about color?

**Separate transfer check.** The Moonprint cyanotype request is
the one of the five for which a global color transform is plausible.
The historical selection and the paired review kept the exact same
16 pairs. Freeze those pairs in increasing scene order. Change
only what we teach from them. This retrospective check trains
a four-input RGB filter on archived displays. It makes no new
Anima generations and does not train the Anima model. Keep images,
prompts, paths, seeds from the private archive and reader notes
private. No training choice or score threshold may be tuned here.

**Test set.** Use 64 archived neutral outputs, 16 each from the
prismatic, iris, gravity and sunlight runs in that order. Inspecting
only the metadata, we found 68 distinct scene IDs available after
excluding all training IDs. Interleave the four sources for 16
rounds. Choose the first unused ID appearing in the fewest of the
four pools, breaking ties in the original source order. Check that
all 80 scene IDs and seeds are different and that evaluation images
share no bytes with the training pairs. Keep all selected neutrals,
including any rejected starts. Commit the scene positions before
preparing the targets. Some IDs were attempted and left unused in
the Moonprint run. The 64 outputs have not taught this filter but
the archives and earlier judgments were available. These are
neither new requests nor an untouched prompt bank.

**Fits.** Use 64 × 64 area means of each 512 px RGB image in [0,1]
and the same 0.20.0 print game with 192 updates and no EMA. Run
seeds 900000, 900001 and 900002 and the cheap ridge fit for all
eight targets. Include the exact control, direct RGB change,
matched palette, shifted palette, mean of 15 other positive
transfers, the same mean of other **neutral** transfers, shared
median palette and median filter. Use the exact [print reference](results/color-reference.json)
only for scoring and the clean control. Take no image, reference
or reviewed grade from the evaluation set into any training
decision. Save all filters before inspecting their effects.

**Score.** Use the original displayed fidelity test after clipping
and rounding at 512 px. The group floor applies to each of the four
source runs. Require a bitwise identity at OFF, the 1× reference
to pass, zero, half and double to fail, all three clean game fits
to pass, and neither the clean nor proposed mean to pass for another
style before clipping. The primary comparison is the separate
mean of 15 transfers against **matched palette transfer**. To claim
a numerical gain require at least two of three working mean fits
and more than matched, direct and neutral-only. Report all eight
plans and the cheap fits regardless. This measures resemblance
to a print defined on a different generator. A failure could also
reflect that choice of standard.

**Blind image check.** Inspect all 64 pairs for each of the first
game seed's exact, direct, matched, mean, neutral mean and shared
palette outputs. Also include the cheap mean and the unchanged
image. Shuffle the roles of the plans independently for three AI
readers and share votes for identical pairs on the same scene.
Hide source, method, weights, scores, other judgments and prompt.
Identify OFF and ON. Use the original cyanotype rubric and majority
of complete votes for a useful change. Count unknowns as misses.
To support the gain visually require at least 52 useful pairs
out of 64 with eight in each group on both clean and mean, more on
mean than matched, direct and neutral mean, and no more than eight
on unchanged images. Report gains and losses on the same scenes.
Require both tests to support the overall claim. No promotion can
follow from the result on one collection.

## Can we check fewer pairs by bounding the number of changes left?

The preceding two-look rule cannot certify five points at its
first look on either panel. We checked every possible first
sample in [the regression test](test_stopping.py). Keep that rule
and its reporting unchanged. Try one further design for a **single**
paired screening decision. This test uses the known prices for
development. Freeze its rule and order on the 320 before opening
any strength outcomes. It is a separate test with its own error
budget. Do not choose a procedure based on which estimate it gives.

**Measure.** On N fixed requests let a change mean the two plans
disagree on success. Pay for both plans on a priority list, then
in a uniformly random order without replacement on the rest.
Count the signed net wins observed so far, divided by **all N**,
treating uninspected pairs as ties. The estimate can be biased.
However, if only k = N / 20 changes or fewer remain, the final
average cannot be more than five points away even if they all
go in the same direction.

**Stopping rule.** With M pairs left after the priority list, choose
a boundary t(x) for each number x of changes seen in that random
sample. Stop once at least t(x) have been checked in random order.
Choose the earliest nondecreasing boundaries, in increasing x,
for which a population with exactly K = k + x + 1 changes has
probability at most 1/20 of stopping with x or fewer observed. Count
all sequences of K changes in M positions. Count prefixes that first
stop at each boundary, subtracting those stopped earlier. Finish at
M − k at the latest. Verify the resulting error probability for
**every K from 0 to M**. The probability that more than k changes
are unseen at stopping must be at most 5% for each K. This is a
fixed-panel guarantee over the random permutation.

**Priority.** Use the two sealed pass probabilities from 24
simulations. Rank by p(1−q) + q(1−p), largest first, breaking ties by
panel order. This estimates the chance of disagreement if the fits
are independent. Compare taking zero, one, two, three or four eighths
in that order. Predict each cost by treating the remaining changes
as independent Bernoulli draws with the above probabilities. Use
the exact mean cost conditional on their total K, averaged over
that predicted count distribution. Choose the lowest predicted
cost, preferring fewer priority pairs on a tie. The independence
assumptions affect only how we budget, never the coverage bound.

**Controls and decision.** Compare the expected cost conditional
on the actual number of changes with no priority list and with
the original uncertainty list of three eighths, using the same
stopping boundaries for each pool size. Run one fixed draw of each
strategy, permuting the remaining indices in panel order with
NumPy default_rng and seed 873000 for prices or 874000 for strength.
Use only the chosen design for the decision. Require the estimate
on this draw to land within five points of the actual mean and its
expected paired cost to be at most 75% of all requests and strictly
below uniform. Record the observed cost separately. Repeat the
[earlier scope limits](#can-we-tell-when-a-partial-audit-is-precise-enough).
No subgroup, safety, or promotion decision can be made this way.

## Do the same edits work on unfamiliar shapes?

A drawing comparison could depend on the chosen limit for
unwanted change or the small set of shapes. Before opening the
0.20.1 results, keep all 400 matched requests and 320 new
ones, including every short collection. Take the frozen game
filters and the corresponding ridge fits, without calibration.
Check the same request outcomes at three limits on unwanted
change (10, 15 and 20 percent), holding the dose and coverage
requirements fixed. Only 15 percent counts for the original
decision. Report the others as a sensitivity check.

**Change the input, hold the operator fixed.** In addition to the
original drawing bank for each request, take every neutral from
each of the two photographic test banks. The first 64 already
served as test scenes for the print experiment. The next 64 have
yet to be generated. Keep the original four groups of 16 in each.
Average each displayed image into 64 × 64 pixels, then take luma
using the same weights as the print study. Apply the same 13
neighborhood features, including wraparound at the edge, the same
two desired changes and the same filters fitted only on drawings.
Score in unrounded RGB change space, as on drawings. A scene with
no target energy (sum of squares ≤ 1e−12) always fails. Keep the
per-image feature products for replay. Verify the resulting
decisions independently against pixel changes on the private images.

Compare 32 × 2 with agreement against the original 24 × 3 on
the 240 and separately on the 160. On the 320 compare upper
quartile against median with ten retries. Also show the full
direct and full median results. The **second photographic bank**
is the test. For each contrast require the original gain test
at the 15% limit on both drawings and this second bank to
support transfer. Require at least 95% clean passes within each
of the ten cells and no wrong-effect passes at 1×. Give the
original paired intervals conditional on these images. The
two banks and three limits reuse the same fits. Never pool their
denominators. This checks dependence on image geometry. The
goals are still the two drawing operators, distinct from the
photographic print references. We do not ask a generator to
produce the desired ON image in this check.

## Which requests deserve the last 22 renders?

This is a separate test of a purchase decision, before training
the 320 strength trials. In the earlier 160 requests full median
beat ten-retry median by 15 wins to five losses. A cheap fit to
both sets of teachers always predicted a tie. Can we predict this
difference *without buying* either the remaining edits or a single
evaluation image?

**Freeze one prediction per new request.** The old library has 80
requests per effect from 0.20.0. Use the signed win (+1, 0, −1)
for full median minus ten-retry median on each of them. Compute
the length of the fitted ten-retry median response in exactly
the metric used by the strength forecast, using only the selected
neutral features and their target changes. On each new request,
average the wins on the closest 24 historical requests for that
effect by absolute difference in length, breaking ties in library
order. With fewer than 16 valid pairs after the ten-retry policy
full cannot fill either. Predict zero. Also freeze the historical
mean per effect and the zero forecast. Commit scores, costs and
decisions before fitting any of the 320. Use no outcomes from the
0.20.1 repeat. No other change to the strength study.

**Prediction test.** On the 320 targeted requests, use full median
minus ten-retry median at 1× on the game as truth. Require the
paired 95% interval on mean prediction error to fit strictly inside
±5 points. Also require lower mean squared error per request than
both historical means and zero. Report the paired interval for
the errors relative to each control. The five-point criterion
alone would not justify the two-point savings decision.

**Purchase test.** At a capacity of 40 upgrades, continue to 96 on
the highest 40 forecasts, keeping the ten-retry collection on the
others. Break ties with a permutation of all requests from NumPy
default_rng(875000). The final full selection uses the same ordered
pairs as the existing full rule. Compare the policy's net wins
over ten retries with choosing 40 uniformly at random, averaging
over all subsets on these fixed outcomes. Require a strictly
positive gain and a one-sided random-subset tail probability at
most 0.025 for at least this many net wins. To call this a cheaper
replacement for full median also require the original price,
paired lower bound, worst-cell and control checks against that
plan. Report the full upper-quartile and ten-retry upper-quartile
counts alongside. The purchased outcomes are a replay. All 320
full collections and all training attempts enter the study cost.

## Can more varied neutrals teach the same filter better?

On the earlier 160 fits under 0.20.0, every game trained on
the exact drawing rule passed on drawings. On the **first** 64
photographic geometries only 61 of 80 outline fits and 29 of 80
cyanotype fits passed. Ridge passed all 160 in both places.
Even when we knew which rule to teach, training it on a narrow
range of gray shapes left errors on unfamiliar inputs. This
development result motivates a further change to training pairs.
The original geometry test and its decisions remain unchanged.

**Intervention.** Once 16 paid examples have identified a single
linear filter, it can also generate a target on a different neutral.
The tasks here allow us to draw such inputs without calling an
image model. Try 16 fixed gray textures with a range of contrasts,
sizes of uniform regions and frequencies of edges. Apply the
estimated filter to the 13 features of each new neutral. Keep
the filter coefficients fixed. Do not estimate them again on
the textures. No texture enters selection, ranking or pricing.
In particular this requires that we already have a common
transformation, so it does not apply to the direct arm.

**Cheap design.** Measure the average product XᵀX of features on
the 384 training drawings and separately on the 16 development
neutral photographs. Exclude all test images and ON images. For
a proposed bank with mean product H and a development product G,
score trace((H + 1e−8 I)⁻¹ G) / 13. This measures how an isotropic
error in the game's transformed coordinates would carry over to
the development images. Minimize the larger of the two scores.
The model for error could be wrong. Generate a fixed pool of
textures, then repeatedly replace one slot by a different texture
if that improves the objective. Record the pool, the start and
all changes. Commit the final 16 before any game fits on textures.
All requests and both effects use the same bank in the same order.

**Test.** Reuse the 320 targeted requests in the strength study,
including the exact control, both ten-retry targets, their game
seeds and training budget. Change only the neutral fields on
which the common edit is demonstrated. Compare three new attempts
on each request against the original attempts with that strength.
Use ParticleGAN 0.20.1, the same initialization and 128 updates.
Short sets count as failures. Confirm all scoring on the same
individual drawings and the two photographic banks. Count the
number that pass on **both** the drawings and the second bank
at 1×. Keep the 15% limit and the original paired intervals.
Also show each bank separately and the performance of the cheap fit.

The primary comparison uses **ten retries with upper-quartile
strength** on the second photographic bank. Require a gain of
five percentage points or more, a positive lower bound and no
condition losing over five points. On drawings require a lower
bound above −2 points and no condition losing over five. Require
at least 31/32 exact controls trained on textures passing per
cell on each of these two tests, and no wrong-effect passes.
If these hold, require the same gain test on the joint outcome
to credit improved reliability across both inputs. Show the
median as a matched diagnostic. This is an attempt to fix a
failed clean control. Report that failure independently. An
improvement would show how to teach these two known operators
on a wider variety of inputs. It would not establish that a
generator can learn a new effect from gray textures.

### How sensitive is the purchase decision to the upgrade limit?

Before opening any new outcomes, an independent review identified
a problem with treating the 40 upgrades as fixed in the original
bootstrap. Resampling those requests gives from 30 to 50 upgrades
in the central 95% of draws. Keep that comparison for the existing
assignment. Also repeat the same 10,000 within-cell resamples,
reassigning exactly 40 slots each time. In each new panel, apply
the frozen permutation to its slots, then sort by forecast and
take 40. Count repeated entries as requests with the same score
and observed win. Recheck the −2 point lower bound on this version
before recommending a fixed-capacity policy. The 40 choices were
all for outlines. As a second diagnostic compare their yield to
choosing 40 **among the 160 outline requests only**, using the
same signed exact tail calculation. Require the same 0.025 limit
to claim information beyond the task name. This adds no credit
to the original decision.

## Can the cheap forecast predict the effect of changing neutrals?

The strength trials have started. No 0.20.1 outcomes have been
opened. No texture fits have started and none of the second
photographic test bank has been generated. Use the same prediction
method as the [strength forecast](#can-we-forecast-the-effect-of-strength-before-spending-on-game-fits)
without tuning. Make a prediction about the **difference**
between teaching the 75th-percentile target on textures and
teaching it on the chosen drawings at ten retries. Use the
first 64 photographic geometries as the cheap test for both
sets of simulated filters. This bank is development. Compare
against the game on the 64 **other** photographic geometries.

Include all 320 targeted requests and treat short collections as
failures. Freeze the raw prediction, the probability from all 80
earlier ten-retry residuals and the probability from 24 matched
residuals for each fit. Matching uses the response length on the
fields used for training, hence a different length for textures.
Use no outcomes or images from the second bank. Repeat the strict
paired ±5 point prediction test for the matched forecast. Report
its error by task and the mean squared probability error over the
640 attempts. Also require lower squared error than the raw point
forecast for a useful improvement. Report both controls even if
the matched prediction fails. No choice of field, fit or threshold
depends on these forecasts.

## Does optimizing the texture bank earn its keep?

The initial bank in the [design trace](results/texture-design.json)
already scored 0.88 on photographic inputs, down from 5.01 on
the original training drawings. After 23 replacements this fell
to 0.68. This is a calculation with feature matrices. Simply
using a variety of texture sizes might give most of the benefit.

Before training on either bank, fix a control using those initial
16 fields (pool indices 0, 24, …, 360), without a single
replacement. Use the same clean and ten-retry upper-quartile
targets and the same seeds on all 320 requests. This adds 640
attempts at 128 updates on ParticleGAN 0.20.1. Count short sets
as failures and keep the same 15% unwanted-change limit. Measure
the gain from the initial to the final bank on the **joint**
outcome. Also report the change from the original drawings to
the initial bank. Keep separate counts on drawings and each
photographic bank. Show the joint result at 10% as a sensitivity
check. A gain there alone cannot qualify the proposed change.

To credit the search require the primary joint test above to
have passed, plus a gain of at least two percentage points on
the joint outcome over the initial bank, a positive paired
lower bound, no cell losing more than five points, and the same
preservation test on drawings and the second photographic bank
separately. Require at least 31 of 32 exact controls to pass
per cell on both tests, and no wrong-effect passes on either,
for both designs. The smaller two-point threshold here asks if
the additional computation earns a measurable advantage once
the varied fields are already available. It does not change
the five-point threshold for the whole intervention.

## Can a color chart teach a print to the frozen generator?

This extends the idea of choosing varied training inputs to the
[separate test of prints](#does-averaging-the-other-scenes-work-on-new-photographs)
on SD-Turbo. No new collection or test result from those photographs,
or game result from the texture experiment, has been opened. Keep
all their decisions intact. Use only the eight full-price sets.
The same 64 new photographs will test both ideas. These are related
experiments on eight collections.

**Separate two changes.** Let X be the 16 selected neutral RGB
fields with a constant column and Y their desired changes from
averaging 15 other positive transfers. Let W be the already planned
ridge fit from X to Y. Compare training the 0.20.0 game on these
three pairs of arrays, with the same 192 updates and three seeds.

1. **Original** X and Y.
2. **One common map** X and XW. This removes anything the single
   linear map cannot teach.
3. **Color chart** C and CW. The same W now generates the target
   on sixteen synthetic charts. No new diffusion render is needed.

Each chart has 64 × 64 pixels, equally divided among the 16
possible patterns of four bits. Give each RGB channel 75% of
one common bit and 25% of its own bit. The channels are correlated
at 0.9. Shuffle the pixels separately for each chart. Check full
rank, then use the same change of basis as on photographs. We
chose 25% after comparing feature products and the size of clean
targets with those on the original development images. The
projected errors had 0.71 times the average energy of training on
the development images themselves under an isotropic error model.
The largest transformed target coefficient was below nine, close
to eight on development images. Larger proportions increased
the target size. These calculations use no new photos or fits.

For both new methods train exact controls and a map estimated
by averaging **neutral** donors in place of positives. For clean
controls use the same 16 chosen neutrals, falling back to the
first 16 starts if the set was short. All other short sets count
as failures. This adds 144 game attempts. Reuse the existing
mean and neutral estimates. Compare to applying W directly
without any additional game training. The ridge result gets one
attempt per collection.

**Decision.** Use the original four-group 1× displayed score.
The chart versus the same map on photographs isolates the choice
of inputs. Require more game successes than both photographic
arms across the 24 attempts, no loss to either in either tint,
at least eight of 12 for each tint and more than the chart's
neutral-only control for both. Require all clean controls on
both banks to pass, no wrong-style passes for those controls
or the proposed chart, and the original checks with the exact
reference at zero, half, full and double strength. Use the
same convolution check at zero, half and full strength. Count
wins and losses for each change. Also compare each game seed
to the directly deployed ridge map separately. A chart win
over other game fits alone cannot show value over using W.

Inspect displayed results in a separate shuffle of the first
eight test scenes with the same rules as the primary print study.
Include both controls for each new arm, the first game seed of
each arm, W and its neutral-only version, and identity. Require
at least as many useful chart pairs per tint as either photographic
game arm and more than the corresponding neutral-only charts
before claiming a visible improvement under the numerical rule.
Distinguish usefulness from fidelity, and again show W directly.
No decision for this check can qualify a failed primary test.

## Can six reviewed positives supply the missing color?

Of the [archived Moonprint fits](results/moonprint.json), only
the exact control passed. The first-seed average of 15 transfers
had one useful display out of 64, and the shared palette had two.
This motivates an **exploratory follow-up**. Keep that failure.
Freeze this comparison before extracting a new palette, judging
any revised output or generating the second set of 64 SD-Turbo
test neutrals. The original 64 archived outputs are now development
for this question. There is only one Moonprint request.

**Donors.** Use the same 16 paid pairs in the same order. The
original selector s judged six useful at the time, requiring an
intact positive with stronger clear color and a matching shot.
Use only that selector. No vote from any of the other readers or
from the resulting displays can choose a donor. Use the six
approved positive images to measure a common color transformation.
For each image take the median deviation from gray in each of
two brightness bands, 0.30 and 0.70 with a tolerance of 0.10.
Use the existing [band measurement and curve](color.py) with
at least 100 pixels per observation and three observations per
band. Pool by channel median across the observed donors, then
remove any luma component. Keep all 16 original training neutrals
and teach this same curve on each. This uses the same form of
curve as the numerical reference, estimated from the archived
Anima images alone. A visual check is essential because a method
that resembles the reference estimator can have an advantage
under the numerical score.

**Matched controls.** Also estimate a curve using all 16 positives
and one using the six corresponding neutrals. Neither uses the
reference colors. An insufficient band counts as a failed fit.
Compare to the earlier shared palette and exact controls without
retraining them. Run the same ridge and three game seeds per
new target. Record the parameters before measuring the displays.
A separate diagnostic shows where the chosen six rank among all
8,008 sets of six positives. Count continuous 1× scene passes
before clipping for each directly applied curve. An unavailable
curve scores zero. This measures the value of donor selection on
this pool, without 8,008 new training runs. Do not use this
ordering to change the method.

**Two banks.** Repeat the original numerical and blind checks
on the archived outputs. Separately use the 64 new SD-Turbo
test neutrals at their original resolution to test transfer to
other inputs. Use the *same* fitted weights on each bank. Check
exact OFF, the four reference doses, style specificity and
displayed 1× performance as before. Include the first game seed
of the three new targets, the old shared palette, the exact
control, the selected-donor ridge fit and identity in each
inspection. Use a new shuffle and three readers per display.
Require a fresh majority for every comparison. Reuse a ballot
only for identical displays of the same scene.

**Decision.** On each bank require all three exact fits to work,
at least two of three for the six positives and more than for the
same six neutrals and the old shared palette. Require no wrong-style
passes on the exact or proposed game fits and only 1× to pass
among the four reference doses. Require both the exact and
proposed first-seed displays to meet the original 52/64 and
eight-per-group screen and the proposal to beat the neutral and
shared controls in useful count. Allow up to eight useful identity
votes by majority. Count the procedure as supported only if both
banks pass. Credit **the selector** separately only with more
working fits *and* useful displays than the all-positive curve
on both banks. A result on photos describes applying a color
map to other inputs. It cannot validate a new Anima request.

## Can positive examples alone teach a print?

A special case can dispense with matched subjects. Once the task
is restricted to an affine print that preserves brightness, a
positive can reveal the desired tint at a known brightness. The
[archived comparison](#can-six-reviewed-positives-supply-the-missing-color)
estimated this directly from two bands. On the old Anima test
images it missed the photographic reference, with or without
selector review. The chosen donors had stronger blue than the
SD-Turbo reference. An exploratory check on those same outputs
also tried reducing the color and making the paper white. A
half tint reached only 33 out of 64 scenes before clipping for
the chosen donors and 35 for all positives. Leave those probes
there. Freeze a separate **within-generator** test before reading
the new photographs, their numerical results or any votes.

**Buy positive images only.** The reconstruction rule gets no
OFF, paired positive score, style standard, alignment, vote or
training result. For each of the same 32 new prompts buy two
positives, one with the explicit print description first, one
with it last. This costs **64** renders instead of 96. For each
positive use the existing automated clear grade of two for the
requested print on that image alone. Use only the clear positives.
Take the [two-band measurements](color.py) on displayed RGB.
Take the median of available observations within each prompt
and then the median across prompts for each band. Subtract
residual brightness and apply the resulting linear color curve
directly. Count an insufficient band as a failure. Require at
least 100 pixels per band observation and three contributing
prompts for each band. All 32 starts and their action order are
fixed independently of measurements.

This estimator has the same structure as the numerical standard.
The standard used different prompts and all six alternatives.
The estimator only has two. The test asks if the style on new
prompts is reproducible from a smaller collection of **other**
images. It cannot establish the best definition of the style.
The blind outputs test whether the result also looks useful.

**Controls.** Compare the full estimate with using all 64
positives regardless of grade and with doing the same using
the 32 neutral images alone. As a second cost check, try **32**
positive renders, only the description suffix, with the same
grade rule. The control outputs use the same two-band procedure.
Measure all four methods on the earlier four collections and
their 64 test images for development, then on the new eight
collections and their 64 new images. Freeze this plan for both.
No tuning or change of menu can follow the development result.

**Primary decision.** Score the direct color map at 1×. Compare
to the first game seed trained on the paired mean of 15 and to
its corresponding direct ridge map. There is one estimate per
request. Use the same 64 displayed images and 52/64 test with
eight per group. Keep failures on every method. Check OFF and
folding into the frozen decoder as before, the original four
reference doses and wrong styles. Also report the two remaining
game seeds separately. Include an exact first-seed game control
and identity in the visual comparison, with the same inspection
procedure on the first eight images per request. Use a separate
shuffle. Share votes only for identical images of the same scene
and tint.

For a positive decision on the 64-render method require at least
three of four working prints and 24 of 32 useful displays per tint,
no wrong-style passes for it, and the reference doses to work
only at 1×. Require the exact game controls in the visual panel
to get at least 24 and identity at most four useful slots per
tint. Require no loss in either tint against either paired method
on either success count, and strictly more of both successes
than using neutral images. Credit the grade rule separately
only with more working prints overall than using all positives,
and no loss on either count per tint. Report the 32-render
diagnostic separately, requiring all primary checks and no loss
to the 64-render plan in either count per tint to recommend
the smaller price. A success qualifies only a direct affine
print on these images. No game or alignment would be needed
for that restricted use. These are prices in a replay, the
experiment already bought the full menu.

## Can the collector stop after a few clear prints?

The positive-only schedules gave four working maps each on the
[familiar panels](results/positive-dev.json) and 242 passing
scenes out of 256. Using all images regardless of grade got three
working maps. The 32-purchase schedule had 32 qualifying prompts
for each sepia and ten and 14 for the two cyanotypes. The fresh
comparisons have not been opened. Keep both scheduled prices
and their decision fixed.

**One further search.** Ask only for the description suffix.
Try stopping as soon as each of the two brightness bands has at
least k qualifying observations, for k from three through ten.
Pay for all attempts, including rejected prints. Stop after 32
regardless. At that limit use all qualifying observations if
each band has at least three. Otherwise count a failed attempt.
Share order across methods. The original 32-render schedule
always runs all the way to the cap.

**Choose on the first four requests.** Permute the 32 subjects
128 times for each request with NumPy default_rng(920000 + j)
for request j in panel order. Use the measured color bands and
the 64 earlier test subjects. For this cheap screen compare
unclipped RGB changes using the per-image feature products.
Require each tint to keep at least 90% successful fits and lose
at most three points in scene pass rate against the full 32.
Require no wrong-style passes and overall mean cost at most 24.
Choose the cheapest passing threshold, breaking ties in favor
of the smaller k. If none passes, end this additional test here.
This is a check on order sensitivity in four known collections.
It does not multiply the number of requests.

**Test the chosen threshold once.** On the eight new requests
keep their original prompt order. Freeze all eight stopping
positions and weights before reading displayed scores. Use the
original 64 held-out images at 1×. If the development screen
passed, add the chosen rule to the same shuffled positive-only
review, before preparing any of its images or votes. This avoids
giving the original and shortened methods different readers.
Do not include these extra votes in any decision between the
original methods. Require the 32-render rule to have met its
own decision, no wrong-style pass, no loss of working maps or
visually useful displays against 32 in either tint and mean price
at most 24 to credit the further saving. Show all eight prices
and results. The same full menu is available in the audit.
Only purchases made up to the stopping point may enter a decision.

## Can fewer examples define the direction?

We still need 16 distinct scenes. Must all 16 have equal influence
on which change we teach? No 0.20.1 game result has been opened.
The original prices, strength and texture tests stand independently.

**Exploration.** We revisited the 320 old ten-retry development draws
with the targeted check. We tried 22 to 32 starts in steps of two,
prices between 56 and 96 when feasible, and assigning retries to weak
edits. We inspected multiple ways to estimate a shared filter, including
component medians and means, normalizing each estimate by its size,
selecting a central example, choosing examples close to the common
direction, and measuring the size on a subset or the entire set.
We varied the number of examples used for the direction among four,
six, eight, twelve and sixteen. This was exploration on known draws.

At exactly **64 purchases**, one positive on each of 32 neutrals,
three sets were short. With the median of all 16 estimates and
upper-quartile length the fast solver got 277 successes. Several
methods fit all 317 complete requests, including the median on the
top six and the median on the top four with length still measured
on all 16. Fewer starts sometimes left too few teachers even with
retries. This suggested a different way to **stop buying starts**.
We selected six to retain more independent directions among these
two tied medians. In the exploration we allowed unrestricted scaling
of subset medians. Restore the original factor-of-two lower limit
and 1.5 upper limit for every method below. Recalculate the
64-purchase comparison under that common rule.

**Proposed rule.** Use the original order for 32 starts, one edit
per admitted scene. Stop once 16 distinct scenes qualify and a
minimum number of starts has been reached. If 32 starts are still
short, buy a second edit for each eligible failed start, in order,
until 16 qualify or there are no more. Each neutral and each edit
costs one. Do not look at even a neutral or a feature from a later
scene. A hard limit may still leave too few pairs. Keep every
shortfall. The 32-start version without a hard limit has exactly
the same purchases as the original minimum.

Choose the usual 16 by agreement, including the diminishing framing
bonus. Among these 16 order by the same score **without** the framing
bonus, breaking ties by selection order. Take the component median
of the first six ridge estimates. Set its length by the original
75th percentile of the response norms across **all 16**, measured
on the selected neutral fields with the original clip. Keep the
training set size at 16. No prompt label, score or reference from
a new test image enters estimation.

**Select a floor on development.** Try 16, 20, 24, 28 and 32
starts as minimums, using the same 320 familiar development draws.
Run both the targeted and coarse checks. Score the fast fit on
the original drawings. Use the same 16 selected fields for this
screen. Keep any floor with at least 98% working fits overall with targeted feedback,
at least 30/32 in each group with targeted feedback, and at least
90% working overall with coarse feedback. Choose the least mean
cost among these, breaking ties in favor of the smaller floor.
If none qualify, report the miss and stop this search. Lock
before checking a new draw or fitting the game.

### Test the 24-start floor on new requests

The [development screen](results/stream-dev.json) chose 24 starts.
By the time we had 16 eligible teachers, we had used 50.21 renders
on average. The fast solver succeeded on 315 requests with targeted
review and 288 with coarse review. Both shorter schedules missed
the coarse requirement. Keep 24 and all other choices fixed. No
0.20.1 or fresh print result has informed this decision.

**A fourth panel.** For each of the original ten cells, use 32
fresh draws, seeds 930000 + 1000 times the zero-based cell index
plus 0 through 31. Keep the same synthetic generator, original
policy and new 0.20.1 stack. Score one game fit at raw 1×.
Use the same [16 final textures](results/texture-design.json)
for training every filter, including the clean control, on every
arm. We have not yet evaluated that bank with the game. Compare
the six best teachers for direction at each of four prices.

- Stop buying starts after at least 24 and 16 qualified scenes.
  Buy recovery attempts only if still short at 32 starts.
- Require 32 starts, with the same recovery rule.
- Require 32 starts and use the original ten-retry budget.
- Use both edits on each of 32 starts.

Keep all 16 to set the length at every price. On the same stopped
selection, use the original direction from all 16 or a uniformly
sampled six from the chosen 16. Sample without replacement using
NumPy default_rng([seed, 930]). Also teach the original median
direction from all 16 at the ten-retry and full prices. On the
first eight requests per cell use coarse grading as a diagnostic
on the stopped top six, stopped all 16 and ten retries with both
definitions. These are repeated measures. Including exact targets,
this gives 3,200 attempts, each using 128 updates with the same
training seed across conditions. Freeze purchases, direction
indices, scale limit hits, target hashes and forecasts first.
Include shortfalls even if one price always fills the set.

**Primary price comparison.** Can the stopped top six replace the
ten-retry plan with all 16? To count as a success the **same fit**
must work both on the original 64 test drawings and on the second
set of 64 photographic geometries, using the same four-group rule
and 15% error limit on each bank. The requests are new and these
evaluation banks are reused. Keep the first photos for development.
Check exact OFF, linear half strength and the 8-bit drawing result
as before. Require at least 31/32 clean successes per cell on
each bank and no wrong-effect pass on either bank. Require at least
10% lower mean price, a paired 95% lower bound above −2 points
and no loss over five points in any cell. Apply these quality
requirements jointly and on each bank separately. After this
comparison, apply the same checks in order against ten retries
with the top six and full price with both directions, starting
with all 16. Stop credit at the first miss. Report the 32-start
price separately. Credit the **ranking** at the stopped price
only with at least five points gain, lower bound above zero, no
cell losing more than five points on the joint outcome and the
separate bank preservation checks, against *both* controls.
Keep the tighter 10% tolerance and coarse checks descriptive.

**Uncertainty near the ceiling.** In addition to the original
paired intervals, report an upper bound on losses alone. For
observed loss share p in n independent draws, find q above p
where n times binary relative entropy D(p‖q) equals log(20).
This is a one-sided 95% Chernoff bound on the mean loss probability.
The Bernoulli probabilities may vary. The product of the moment
generating functions is at most the corresponding product at their
mean, by the arithmetic–geometric mean inequality. With zero losses
the bound is 1 − 0.05^(1/n). It gives no credit for wins, assumes
independent requests conditional on the fixed banks, and applies
one comparison at a time.

**Does the toy show these changes?** Before fitting the game,
predict both the primary price effect and the effect of using the
top six instead of all 16 at the stopped price. As before, compare
a direct ridge fit with the 24 matched-error simulations based
on the earlier 160 price requests. Predict joint success using
the first photographic bank in place of the second. Use the
same error realization on drawings and photographs for each fit.
On the new requests require the whole paired 95% interval of the
difference between game and prediction inside ±5 points for
each effect. A predicted tie for everyone is particularly easy
to get on this panel. Report how many actual changes the fast
fit got right.

## What would the stopping rule buy in the archive?

**Retrospective limit check.** The draws for the shorter collection
are fixed. We have not evaluated their game fits. The five Anima
menus and both sets of votes have been read before. Among the first
32 actual starts, even looking at **all three** edits for every
admitted neutral could supply eligible examples from only 14, 6,
13, 13 and 24 distinct scenes in concept order. Only one concept
can reach 16 by that point. This is a reason to check the stopping
rule under real shortages, regardless of how the game turns out.

**Purchases.** Use the same 512 within-scene prompt permutations
as the earlier archive replay. The archive has three options per
admitted scene. Start with the 24-start rule, paying even for
neutrals rejected before any edits. At 32 starts retry each
admitted failure once until 16 qualify. A short set scores zero.

Compare two extensions of that exact purchase history. One keeps
buying until there are 16 eligible scenes. The other also requires
at least six distinct scenes with a positive judgment from
[reader s](results/anima-selector.csv). Continue with one attempt
on each subsequent admitted scene, then second and third attempts
on scenes still lacking an eligible teacher or an approval for
the second extension. Never ask for another edit on a scene
that already has an approved one. Check every eligible paid
pair once for the reviewed selection. Stop if the recorded menu
runs out. Charge all extra renders and report the total cost of
checks. Also score the entire menu. These extensions can exceed
the earlier render budgets.

**Selection.** Use the original agreement score, with color
products on admitted neutrals only. No products for rejected
neutrals are available. Among 16 distinct selected pairs, count
useful examples for the top six by plain score and in expectation
for a uniform six. The reviewed version ranks the selector's
approvals before the other candidates, breaking ties by the
same plain score and then by scene and action. Take at most
one per scene and the first six of the 16 for direction. Show
the reviewed choices on the same purchases, even before the
six-approval condition was used for buying. This measures how
much information the six examples contain according to each
of the two earlier panels. Score six useful winners separately.
Neither an approval nor an eligible slot guarantees a useful
pair, let alone a working slider. Do not train on these votes
or use them to change the pending tests.

### Does the extra search fit the earlier budgets?

The 16-scene extension averaged 513.87 renders across the five
collections. This is close to the earlier 521, but each request
could spend more. Measure the cost needed to reach 16 for every
order. Count a completion only if the cost falls within the cap
for that concept. With a hard cap, no teacher from a short
collection earns credit. Show 96 each, the earlier cost of two
edits on 32 admitted scenes and the earlier 75% of each recorded
menu. Also report the probability of fitting all five extensions
into a **shared** budget of 521 under independent uniform draws
from each of the five empirical order distributions. Convolve
the five observed histograms, without assuming independent
attempts within a concept.

As a retrospective sensitivity check, compare stopping at the
first 16 eligible scenes under three simple purchase orders.
Try a single edit on every new admitted scene before revisiting
failures, try at most two per scene before moving on, or exhaust
all three immediately on failure. Never retry a successful scene.
After all starts, revisit any remaining failures in rounds
until 16 qualify. Charge each rejected neutral. None of these
three alternatives requires a floor on the number of starts or
uses votes to order purchases. This measures the render cost to
fill a set. Show the number of useful examples out of 80 at
the per-request caps using both previous panels, even if a
cheaper rule gives worse examples. No native game comparison
or new population of requests follows from this check.

## Can the released game recover the print from positives alone?

We now have the [fixed estimates](results/positive-parameters.csv)
from the eight new collections. Two of the full paired collections
had only 11 eligible scenes. The acquired and eligible counts are
known. Training of the paired game is in progress. We have not
scored any of these fits or the new positive estimates on the test
photographs. Freeze a comparison of **estimators using identical
game training**. Can removing the need for matched subjects also
help when an actual training run is required?

**Same teaching inputs.** Use the 16 [fixed color charts](charts.py)
in the earlier chart comparison. For each chart C, teach the change
C W. Estimate W from the graded 64 positives, ungraded 64 positives,
graded 32 suffix prompts or 32 neutrals as in the direct test.
No test photos, standards, original paired fit, or training signals
enter W. Fit the 192-step 0.20.0 game with the same three seeds
as the paired comparison. A missing estimate fails all three.
This gives 96 attempts. Each set of teachers consists of 16
synthetic charts. The number of real prompts contributing to the
estimate is a separate count. The charts buy no model renders.

Compare with the earlier chart-trained mean of 15 positives on
matched subjects, chart exact control and original photographic
mean of 15. Use every request, including short sets. Also
compare on the subset where the paired map existed. Include
direct application of the 64 and 32 graded maps once per
collection for comparison with each training seed separately.

**Evaluation.** Keep raw 1× at 52/64 displayed outputs and
eight per group, original reference doses, wrong-tint and OFF
checks, decoder folding and blind inspection on the first
eight photographs for each request. The same shuffle and
anonymization procedure runs again for these comparisons with
identity, both graded direct controls, the four proposed game
fits and the three earlier game fits. Inspect only first seeds.
Readers may have seen these subjects before. These are new
shuffled votes on familiar images. Do not combine panels.

Require at least nine working **exact** chart controls out of
12 for each tint, at least 24 useful exact displays out of 32,
at most four useful unchanged displays, and reference success
only at 1×. Require the graded 64 plan to meet the same two
positive thresholds with zero wrong-style fits. To recommend
this plan over the paired estimates it must equal or beat both
paired games in both counts for each tint and beat both on total
working fits. It must also strictly beat the neutral control on
both counts in each tint. Credit using grades only for a strict
overall working gain over using all positives and no loss in
either count per tint. Require the same main gates plus no loss
to the 64 plan by either count per tint to recommend reducing
the price again to 32. In addition, report any losses against
direct application. A working game fit is not a reason to train
when a direct map is acceptable.

**How well did the cheap map predict the trained effect?** On the
two graded plans combined, count wins and losses for the trained
fit against its own input map and measure how many working maps
survive all three seeds. Require agreement on at least 90% of
fit outcomes per tint and the gap in working rate no larger
than five points per tint to use these maps as a numerical
screen here. There are only eight distinct collections and two
related plans. Even perfect agreement would not establish
equivalence for other collections, trainers or styles.

## What if most of the edits put the right color in the wrong place?

This is a prospective stress test of the rule that a small
group can determine direction. All preceding studies retain
their own decisions. We have defined and purchased the 24-start
experiment. We have not yet trained it, scored its game fits or
evaluated the 0.20.1 comparisons. The two original mathematical
edits were used across many decisions. Hold the schedule, scorer
weights, feature bank, teaching textures and released 0.20.1
training settings fixed. Change **which** edits are requested,
how often a convincing substitute occurs and what the observer
can tell us. Use the existing 128 confirmation **neutrals** for
collection, independent of those prompts' photographic print
edits, choices and outcomes. This uses actual image structure
with simulated changes. It does not test whether a prompt can
make a generator place a color correctly.

**Four new requests.** Use the existing 13 features of the 64 ×
64 grayscale photographs. An amber highlight can cover either
the inner area of the light subject or its thin rim. A green
light can cover either a displaced copy of the subject on the
dark background or the remaining background. Exactly one region
is requested and its partner is the wrong effect. Use the rim
defined by the existing four neighbors, the six-pixel horizontal
shift and the existing threshold of 0.5. Add a fraction of the
remaining headroom 1 − gray, multiplied by RGB (0.82, 0.50, 0.06)
or (0.06, 0.80, 0.48). Every requested edit can be expressed by
the fixed features. Different areas of the same picture can
require very different total amounts of added light. Neither
the learned grade weight nor the texture bank was optimized
on this test.

**Generator.** Each request gets 32 distinct neutral photographs,
eight per original framing group, shuffled in blocks of four.
Draw six alternatives independently conditional on the scene.
Each alternative puts its primary color in the requested region
with probability 2/3 or 1/3 in the two regimes. Draw the
intensity from 0.88 plus a scene offset (SD 0.08) and independent
noise (SD 0.16), both normal, clipped to [0.45, 1.10]. Apply
the same hue to the other region at a separate uniform strength
from 0 to 0.04. Vary each RGB channel by a factor uniform within
4% of one. Both regions remain in gamut. Use an independent
80% eligibility draw. An edit whose primary region has no
measurable support cannot qualify. OFF is unaltered. Scores
see intensity plus normal noise (SD 0.10), clipped to [0.01, 1].
Quality and match are independent uniform on [0.80, 1]. No
score advantage is assigned to the correct location.

**Separate reader.** Give the policy a simulated binary judgment
of whether the main region was right, independently flipped
one time in ten in expectation. The positive grade is two or
zero. OFF always has grade zero. This deliberately assumes
a reader with known accuracy. No vision model is trained. In a
control, permute the judgments **only among paid eligible
edits**, retaining their distribution. In a second control use
the coarse intensity grade instead. Keep the same validity,
cost, draw and training seed in every arm.

**One purchase history.** Stop after 24 starts and 16 eligible
scenes, at latest after 32 starts followed by at most one
retry per failure and no more than 96 renders. Use the same
agreement score to select 16 pairs. In each arm, every slot
must come from a different scene. A short set fails. Train
on the fixed 16 synthetic textures, all at the same price.
The clean control receives the actual requested transformation.

- Estimate a direction from all 16 selected pairs.
- Use the top six for direction as in the 24-start comparison.
- Prefer positive judgments when choosing those six, breaking
  ties by the previous rank without a framing bonus. Keep the
  16 chosen pairs fixed across these three arms.
- **Proposed.** Use those same preferred six to set the strength
  as well. Still measure each length across all 16 selected
  neutral inputs. Use the same 75th percentile and stretch limit.
- Run that last arm with shuffled judgments and with the coarse
  grade, including the change each control makes to the selection
  of 16.

**Decision.** Run 20 draws per request and regime, 160 total,
seven attempts each including clean. Start seeds at 950000 in
blocks of 1000 per cell. Commit all purchases, selected and
preferred IDs, estimated map digests and fast predictions
before training. No tuning on this set. Train once at 128
updates and score at raw 1× on both 64 new drawings per draw
and the second bank of 64 photograph shapes. The drawings use
the original independent test generator. Use the earlier
52/64 and eight per group rule on each bank, with 75–125%
dose and at most 15% spill. An image with zero reference
energy is a miss. Count fits that pass the partner instead
on either bank. The primary outcome requires both banks.

First require at least 19/20 clean passes in every cell and
no wrong-region pass by clean. Compare the proposed method
to the original top six on the same draws. To recommend a
change here, require at least five points improvement with
positive lower bound in the 95% paired interval, no loss
over five points in any cell and no increase in wrong-region
passes. Report the effect in each regime. Require the same
overall margin and positive lower bound against each degraded
reader to attribute a gain to the location judgment. Count
wrong-region passes even if these conditions fail. Compare
the steps that change the group of six and the strength
separately. These are explanations of the primary comparison.

For both the main change and the comparison with shuffled
grades, require the entire paired 95% interval on the
difference of the fast and game gains within ±5 points to
use the cheaper fit as a quantitative substitute. Use 10,000
paired resamples within the eight cells. As in the earlier
tests, images and many inputs are shared between trials.
The four effects and two frequencies of correct proposals are
designed challenges. Actual prevalence is unknown.

### Clarification before training the 24-start test

A preflight review found a scope ambiguity in the older decision
check. Coarse grades are specified as descriptive above. Count
wrong-effect passes separately for the targeted and coarse arms.
A wrong-effect pass in **any** targeted arm on either bank rules
out both primary claims. Also report whether including all coarse
arms would change this decision. Compare the 10% price margin
on exact integer totals over matching draw counts, so equality
qualifies. This clarifies the evaluation before any of the
3,200 planned game attempts starts. No inputs, predictions,
selection or game settings have changed.

### Does the location change cost us the original effects?

On the new location challenge the [cheap fits](results/region-plan.csv)
favored preferring a clear grade and using the same six to set
the amount. They also produced three wrong-location passes.
Neither this study nor the 24-start comparison on the original
edits has begun game training. Before either runs, add a
separate check. It cannot change the primary decisions in
either study.

Take exactly the stopped purchases and the **same chosen 16**
in all 320 targeted and 80 coarse comparisons. Require their
original selection digests. Take the six using the location
rule, preferring a grade of two with absent OFF and otherwise
the original order by score. Use their 75th percentile of
lengths, measured across all 16 chosen neutral inputs. Keep the
fixed training textures, 128 updates, 0.20.1 game, seeds and
the same tests for both original effects. Compare this one
additional fit per request with the corresponding stopped top
six, without pooling repeated comparisons. Freeze the new
targets and fast predictions on both evaluation banks before
training.

To recommend using the same six for the new and original
edits, require the primary location gain and reader controls,
the 24-start targeted safety gates and preservation of quality
against its original stopped top six. Require a paired 95%
lower bound above −2 points and no cell losing more than
five points, on the joint outcome and separately on drawings
and the second photographic bank. Require zero wrong passes
by the new method on both original edits. Report changes
under coarse grades separately. Keep the same ±5 point
interval criterion on the predicted gain at the stopped
price. The same draws can identify a tradeoff. They do not supply
an independent estimate of the original effect.

## Can a print learned on a different generator help on Anima?

The archived Moonprint request supplied 16 selected pairs.
Neither its shared palette nor the two-band color curve of
six approved positives produced a working game fit on the
64 archived test subjects. We have just **seven** further
scene IDs in these pools. Use the same 64 for a retrospective
comparison and keep the single request as the unit of transfer.
This question cannot change an earlier decision. We have locked
the SD-Turbo positive maps, started their game training and have
not yet checked their new test outputs. No display on Anima
from those maps has been measured or inspected.

**Can we move the source of the teaching examples?** Use the
[32-render procedure](#can-positive-examples-alone-teach-a-print)
on SD-Turbo, with one suffix proposal per subject. Keep all
four cyan collections. The primary arm is the released 0.20.0
game on synthetic charts with this estimated color. Carry the
maps and weights over unchanged. No neutral or target image
from Anima enters that fit. Apply its final 4 × 3 map after
generation to the archived 512 × 512 image. This tests a
global color edit. It changes no Anima model weights.

**Matched game.** For every collection and each of its three
seeds, use the same fixed 16 charts and 192 updates, including
the exact curve and the map from 32 neutral photographs.
Add three controls, 36 new attempts in all. Teach the same
charts with the curves of all 16 archived positives and of
the six approved positives from the [donor plan](results/donors-plan.json).
Also estimate the curve on the first 16 SD-Turbo suffix images
of each collection, without grading or replacing any image.
Use the existing two-band estimator for both sets of 16. This
matches the number of final images. The archive required
extra renders and earlier selection. These are different
sources and selection histories, with different generation
costs. Also include the 32-render map applied directly.

**Measurements.** Lock the new fits before measuring any
Anima result. Score every fit on the same 64 scenes and
require the same 52/64 with eight per group. Missing fits
fail. Count wrong-style passes. For each display method
use the first game seed or the map itself, assigning each
test scene to just one of the four collections. Give
collection j the jth consecutive group of 16 rows in
[the original order](results/moonprint-plan.json), so each
group has four of each subject source. Only this visual
check splits the scenes. Use another blind three-reader
panel, the same review standard, identical-pixel deduplication
within scene and an unchanged control. Score majority useful
on 64 distinct displays per method, including shortfalls.
Retain the per-collection breakdown.

**Decision.** For a positive read on transferring the trained
print, require the exact chart game to work on at least
11 of 12 fits, the proposal on at least nine including two
in each collection, and no wrong-style passes by either.
Retain the four-dose reference check. Both exact and proposed
must also pass the visual 52/64 and eight per group screen.
Allow at most eight useful identity displays. Require the
proposed game to beat each of the two archived and the
neutral game controls by at least three working fits and
at least seven net useful displays. Report the direct map
and the comparison with 16 examples separately. The numerical
reference came from other SD-Turbo positives and uses the
same kind of curve. It favors this approach. Repeated votes
from the same family of AI readers cannot establish human
preference, or transfer to a second Anima concept.

### Can the cheap fit reproduce what readers saw?

The donor audit on the archived images revealed a disagreement
between two endpoints. Both the first game fit and ridge
on the six approved colors gave 63 useful displays of 64, even
though neither passed the numerical test. Rechecking identical
reference pixels gave 51 majorities in place of 62. Keep every
original gate as written. Before starting the reader panel on
the other 64 images, add a descriptive check of this difference.
The photographic measurements are already saved. This analysis
changes no teacher, output, reader assignment or grading rule.

- Recheck the hashes of all 64 displays for the exact, shared
  and unchanged controls across the two archived readings. Count
  changes of majority and separate votes across the three readers.
- For each bank count where the fast and first game fit on the six
  approved colors give a useful display on the same subject, where
  neither does and where they disagree, including the individual
  readers. Record the corresponding visual results for the neutral
  control. Keep the two banks separate. Report how much the
  displayed change follows the reference direction and how much
  remains outside that direction.
- As a sensitivity check, calculate the one-sided 95% upper
  binomial bound on the chance of a disagreement among 64
  independent trials. Compare with 5%. This assumes independent
  representative subjects and a fixed panel. Repeated readers,
  systematic grading differences and curated image banks could
  violate these assumptions. The single concept cannot show
  agreement on other edits.

## Balancing both colors of a print correction

This follow-up uses the earlier chart failure as a development observation.
The fixed chart's exact sepia fits missed the gate across the original
12 seeds. On the whitened inputs the mean exported response projected
onto the first two input and output singular vectors of the intended
correction has factors 1.21 and 0.84 relative to the intended response.
This motivates changing only the distribution of the teaching inputs.

Start with a supplied two-band print. At each brightness 0.32 and 0.68
use its intended RGB output as the center. Add plus or minus a common
strength along each of two orthogonal unit axes perpendicular to the
luma vector, in every sign combination. These eight colors still map
to the centers. Repeat them 512 times each in each of 16 shuffled fields
with the original shuffle seeds. The two nonzero singular values of the
correction on the whitened design should now be equal by construction.
Reject illegal colors, rank loss and incompatible maps. No clipping of
the training responses.

Choose one common strength on **silver only**. Sweep 0.10 through 0.21
in increments of 0.01 and include 0.155. Average squared RGB error
relative to the squared energy of the requested edit within each image,
then average the 24 existing calibration images and seeds 970000–970002.
Use continuous RGB at unit strength. Lowest mean wins, ties to the
smaller strength. Retain all 39 fitted maps. Use the original 0.20.0
game for 192 steps at 0.005 throughout. No test images or tint scores
in selection.

### Does one silver chart predict two tints?

Vary only the teacher fields between the original and balanced charts.
Train on the original exact reference and on the two saved graded
transfers per collection, 64 renders (clear) and 32 renders (suffix).
The transfers each use only their own curve. All six arms get the
same three fresh training seeds in each of four collections and two
tints. Use 980000 + 10 times the index in `confirm.CELLS` + 0, 1 or 2.
That gives 144 new game fits. Keep unavailable estimates as failures.
These are new seeds on already studied collections and photos. This
is a diagnostic of the teacher representation, with no new blind
panels or claim of replication on independent subjects.

1. On the same 64 held-out photos check the standard 1× eight-bit
   display criterion, all four reference doses and continuous
   wrong-style passes. To call the exact chart repaired require
   at least 11/12 balanced fits per tint, four or more net gains
   over the original chart in sepia, at most one net loss in cyan,
   no wrong-style passes on the balanced exact fits, and only
   the unit reference dose to pass for either tint.
2. Can we teach the estimated curve faithfully even if its shade is
   off? Score continuous 1× against **the supplied map** on the same
   64 photos with the same gain, spill, count and group thresholds.
   Require at least 11/12 balanced fits per tint and estimate for
   faithful reproduction. Also show actual display scores against
   the frozen reference and wins and losses versus applying the
   estimate directly. Credit recovery of the requested color only
   for at least 10/12 displayed passes per tint and estimate with
   no wrong-style passes. This separates learning error from a
   mismatch in the examples.
3. Can the small silver sweep replace training a new game for
   each estimated curve? Subtract the intended chroma at the
   input brightness and feed that adjusted input to the learned
   silver **correction**. Add its result to the original input.
   This composes two affine maps without clipping the intermediate
   result. With an exact silver correction this is algebraically
   the requested print. Use the three pilot fits at the selected
   strength, paired in order with each block's three fresh seeds.
   Freeze all 72 predictions before the new game fits. Compare
   working decisions against the external reference on displayed
   images, at most 10% paired disagreement and at most five points
   absolute difference in pass rate within each tint across the
   three targets. Also require no wrong-style passes on either
   side. A separate control simply applies the supplied curve.
   Report all disagreements by target. Reusing the same three
   silver filters on all targets does not yield 72 independent
   tests. These thresholds describe this panel only.

## Can 40 games predict the next 1,280 on the same textures?

The original forecasts use training errors from drawings. We can
check a smaller pilot on the actual texture bank now that all four
collection rules use the same 16 fields. The stream and texture
fits have started. We have seen the plans and counts of completed
attempts, with no access to their scores for this follow-up.
Keep the original forecasts and decisions unchanged.

**Pilot.** Use only the first four upper-quartile fits in each of
the ten earlier texture groups, on seeds 860000–869003 ending in
000 to 003. These are 40 of the 960 already planned fits. All have
16 teachers. Repeat these 40 to measure standalone cost and check
the exports against the original experiment. Within each edit keep
all 20 differences between the game filter and the cheap ridge fit
on the same fields. No nearest-neighbor selection or scale tuning.

**Predictions.** For each of 320 new stream draws and four methods,
add these 20 errors to the new ridge coefficients, one at a time.
Keep the same error across arms, drawings and the first bank of
64 photographic shapes. Require both banks to pass at raw 1× for
a success. Count short collections as failures for all 20. Save the
20 decisions for each fit before scoring the stream game. Evaluate
the actual exports on the drawings and the **second** photographic
bank, as in the main study. Charge all 40 games in the cost
comparison. Separate the cost of scoring additional candidates.

Compare the stopped top six with each of ten retries using all
16, stopped using all 16, and stopped using six at random. This
last contrast tests a larger predicted change. For each, compare
the true paired gain with the predicted paired gain. Take 10,000
bootstrap samples of the 32 new requests per group, keeping
arms paired, and independently resample the four pilots per
earlier group with replacement. Use one shared set of pilot
indices for every request of an edit in each bootstrap sample.
Seed 990000. Also give the ordinary interval conditional on
the pilot. Call this a useful estimate of all three changes only
if **both** 95% discrepancy intervals for **each** contrast
fall strictly within ±5 percentage points. Show each edit and
the number of actual changes predicted in the right direction
using majority decisions, with an exact tie counted as failure
to predict success. This checks estimates on fixed evaluation
banks. It cannot validate predictions about entirely new edits.

## Can we reproduce the visual verdict on identical photos?

The new print studies reuse the same eight test photographs for
visual review. Their numerical outcomes are known. Their ballots
are still being collected. We have looked at the display assignment
files but have not scored any of these four panels. Use this as a
descriptive check on the AI rubric after the two Anima readings
disagreed. Leave each study's own ballots and decision unchanged.

Join the four panels in the order confirm, charts, positive and
distill. A match needs the same scene, requested tint and exact
SHA-256 of the two displayed pixel arrays. Count each distinct
pair once within a panel, even when many treatments use it. There
are 1,296 distinct pairs across panels. Of these, 464 repeat in
two or more, including 16 unchanged controls. For each tint
separate unchanged images and edited images. Count majority changes
in both directions from the first to the second appearance and
also count any reversal across all appearances. Report the
spread across individual subjects and the four readings for the
paired mean present in every panel. With just eight reused
subjects, make no confidence or generalization claim.

## How many location judgments are worth buying?

In the location stress test, two spatially disjoint edits of the
same hue can each look convincing. A small group of approvals
sometimes still includes the wrong one. The cheap six-example
estimate gave 143/160 joint passes and three wrong-location
passes. We have not scored its game fits. Test a different idea
on new seeds. **Separate the two kinds of changes before asking
which one is wanted.** This assumes that there are just two
plausible alternatives and one is right. A rejection then
favors the other group. A rejection of an arbitrary generated
image would have no such implication.

Keep the existing four edits, two frequencies, 90% accurate
independent binary reader, neutral photo pool, 24-start collection,
texture bank and both evaluation rules. All compared collectors
pay for exactly the same renders. As before, visible successes
here are numerical tests on drawings and gray photographic shapes
with simulated changes. No new images or real votes enter.

### Grouping and review budget

Use the coarse score for ranking and selecting the 16 teaching
pairs before any location grade is visible. For each of those 16,
fit its correction by regularized least squares. Measure the
direction of this filter on the same 16 neutral inputs. Divide
these directions into two groups by cosine similarity. Start
with the two farthest apart. Assign to the nearer center, then
normalize each group's mean direction and repeat for at most
eight assignments. If either group is empty retain the last
nonempty split. With no split use the original coarse rule.

Query near each center, alternating groups while possible,
starting with the larger group. Ask only about eligible paid
pairs. Each yes votes for its group, each no for the other.
Stop as soon as one reaches three votes. This costs at most
**five** location judgments. Return the central change estimated
from the winning group. As in prior work the strength uses
the lengths of those estimates over all 16 neutral fields.
If a subject has no eligible edit its answer is unavailable.
Charge all failed renders. Any short set is a failure.

### Cheap search

On 32 new draws in each of the eight groups, seeds 1010000
through 1017031 in blocks of 1,000, compare the following 16
rules. Use up to 2, 4, 6 or 16 estimates from the chosen group.
Sort by intensity or by closeness to its center. Take the median
or upper quartile of their lengths. Use component medians for
the direction and keep the old stretch limits. Use the fast
solver on the textures and the first photographic bank alongside
the drawings. Score a joint success as +1 and a wrong-region
pass as −2. Break ties by fewer wrong passes, more passing
individual scenes, then grid order as listed. Compare the winner
to the six-example rule using grades for every eligible pair.
Run the held-out game comparison only if it matches or exceeds
that rule's joint count and costs at most a third as many grades.

### New game comparison

Use 40 further draws per cell starting at 1020000, in blocks of
1,000. Freeze the purchases, order and results of the checks,
teacher IDs, target digests and fast forecasts before fitting.
For every draw compare four first attempts.

1. An exact demonstration of the requested effect.
2. The prior six-example rule with a grade on each paid eligible
   edit for both selection and strength.
3. The same 16 coarse choices and exactly the same few judgments
   as the grouping method, but just promote yes answers and demote
   no answers. Break ties by the original coarse rank without
   the framing bonus and take six for direction and strength.
4. The winning rule with at most five checks.

Use the 128-step released 0.20.1 game, the same training seed,
the same drawing test and the **second** photographic bank for
actual scores. The primary outcome is joint success at 1×.
A usable comparison needs 38/40 or better on exact demonstrations
in every cell and no wrong-region passes on those controls.
To recommend the smaller review budget require all of the following.

- Same render price, no more than five grades per request and
  at most one third as many as full review overall.
- Paired 95% lower bound above −2 points compared with full
  review, no cell losing over five points, and wrong-region
  passes on either bank in at most 1% of attempts and no more
  often than under full review.
- Separately credit **grouping** if the gain over directly using
  the same few votes is at least five points, the lower bound
  is positive and wrong-region passes do not increase.

Use the usual 10,000 paired resamples within the eight cells.
For each comparison report the difference between fast and game
gains. Accept the fast substitute on this test only when both
95% intervals are strictly inside ±5 points. Separately report
the results and wrong-region counts with cheap fits when all
votes on a request are right or all are wrong, keeping the same
expected 90% marginal accuracy. This is a sensitivity analysis
of correlated error, outside the primary claim.

### Can ranking throw away a correct minority before review?

The [development screen](results/modes-dev.json) chose up to six
by intensity and the 75th percentile of their lengths. It passed
239/256 at 890 grades, versus 219/256 at 4,918 grades, with
13 versus 15 wrong-location passes. Among the 17 failures, 11
selected sets contained only the wrong region. Ten of those
had at least one correct alternative among paid eligible edits.
The ranker favors agreement with the average direction. When the
wrong region is more common this can discard the correct one.

Before drawing the new requests, add **one** fifth arm to the
same comparison. In the coarse selection of 16 set the existing
direction penalty to zero. Keep every other weight, the group
search, rule, vote limit, timing and test unchanged. Use the new
group assignments for deciding whom to ask. This may change
which judgments are purchased. Keep every original comparison.
Do not retune on this additional arm.

Judge this explicitly separate remedy by the same requirements
against full review. For credit beyond the original grouped rule,
require more joint passes, a positive lower bound on their paired
gain, no cell losing over five points, and fewer wrong-location
passes. Report the number of cases where the chosen set loses
all correct examples despite at least one paid eligible match.
Report actual and predicted gains on both contrasts. A result
on two competing spatial changes is no reason to drop the
agreement score in other settings.

The cheap location forecasts use the first 64 photographic
shapes as in development. The main game check uses the second
64. In addition report ridge on that second set to separate
changing the solver from changing the bank. The correlated
review sensitivity uses the second bank and identical task
draws, weighting the all-right result by 0.9 and the all-wrong
result by 0.1.

## Should we buy more votes if the first three disagree?

The cheap solver's shared-error check exposes a risk. When every
answer on a request is reversed, the rule without the direction
bonus passes the wrong location on 319/320 requests. Yet more
votes might still help if mistakes are independent. Under perfect
grouping and 90% independent accuracy, first to three votes loses
0.856% of the time by the binomial calculation. We considered
stopping at different leads and limits under that idealization.
Here we choose **a lead of three, with a limit of nine** for a
separate sensitivity analysis. This spends extra checks only on
a disputed selection. It cannot qualify for the five-vote budget.

Use the same 320 requests and selected groups as the no-bonus
method. Keep the first comparison and every decision in it fixed.
The game is already running. We have seen the cheap forecasts
and correlated stress results. This is a conditional analysis of
the same inputs, without a claim on new requests.

- Reconstruct the exact plan, including the original answers,
  question order, selected examples and target of each fit.
  Keep ordering by representativeness within each group, alternating
  groups until one is exhausted. Continue in the other group.
  At each step, stop at a three-vote **lead** or once the leader
  has more votes than the other group could possibly get by the
  ninth check. Compare with first to three using the identical prefix.
- For the grouping method there are at most two maps for each
  request. Votes choose the group. Their number and identities
  otherwise have no influence on its map. Keep the original game
  fit and train its alternative with the same seed, 16 textures,
  teaching rule and 128 updates. Freeze the other group's choices,
  target digest and cheap forecast before training. If the
  original rule has no split, keep the same outcome on all paths
  and charge zero checks. Keep shortfalls as failures. Report the
  frequency of neither map working.
- Use the second photographic bank for both solvers and the
  original joint and wrong-location criteria. Enumerate all
  512 error sequences on the first nine questions with independent
  90% chance per judgment of reading its **actual example** correctly.
  Imperfect groups can still give contradictory votes. Pair paths
  across the two policies and charge only questions actually asked.
  Also evaluate 80%, 85% and 95%. Separately examine a persistent
  misunderstanding. Cycle between three readers, each always right
  or always wrong on this request, independently with those same
  probabilities. Enumerate the eight reader states. Using just
  one persistent reader must recover the earlier shared-error
  scenario with the same solver.
- Take expected joint success, wrong-location passes, number of
  checks and chance of exceeding five per request. Average those
  over requests. Use 10,000 paired resamples of requests within
  each of the eight cells. This holds the training seeds, reader
  assumptions and two fits per request fixed.
- For independent 90% judgments credit the extra checks only if
  the original exact controls worked, the paired 95% lower bound
  for improvement in joint success is positive, no cell loses
  more than five points, expected wrong-location risk declines
  and is at most 1%, and the expected total checks are at most
  one third of full review. Report both solvers. Treat the other
  accuracies and persistent errors as descriptive.

## Do the inexpensive prints look useful on new subjects?

The visual check on unpaired positives gave 28/32 in both tints
at both prices, but those slots are four repetitions of eight
subjects. All four failures belong to one subject. This is too
little variation to tell how often the shortcut works on a new
image. Keep those results and the missed numerical gates. Before
rendering any further images, specify a test that varies the
subjects and **does not change the fits**.

Generate 64 new neutral SD-Turbo images, 512 × 512, with
[64 new descriptions](print-subjects.txt), IDs 600–663 and seeds
890000–890063. Cycle through objects, animals, landscape and
the built environment. Use the same model and settings. No
replacements for bad outputs. Do not use new positive images,
update the learner, or tune the color. Keep the four sets of
example positives fixed. The earlier balanced chart fits are
running when this test is specified. Pin the parameters before
scoring or preparing ballots.

For each tint compare seven fixed methods. Check the original
96-render paired mean of 15 with the game, the direct estimate
on 64 and on 32 graded positives, the estimate on the 32
neutrals, the balanced chart game on the same 32 graded positives,
the exact reference map and no change. Take only the first seed
of either game in each collection. Missing fits cost the full
price, get no ballot and score zero.

1. Apply each of the four collections' maps to **all 64 subjects**
   for numerical fidelity. Use the same 1× test, wrong-style
   check and exact dose controls. Report results separately from
   appearance. To retain the label of a reliable shade require
   at least three passes per tint and no wrong-style passes.
2. Give each collection **16 exclusive subjects** for the
   inspection. In order, assign the first 16 to set 1 and so on.
   Require matching blocks and methods per subject. Shuffle the
   ballots separately for three AI readers per tint. Share a vote
   only if the two images are pixel-identical for the same subject
   and tint. Use the previous definition of useful by majority.
   Count every subject once per method. Report wins and losses
   of the 32-render map against the alternatives.
3. To support the cheaper price **for recognizable appearance**
   require at least 52 useful displays of 64 per tint and at least
   eight in each group of 16 by subject type. Require the same
   minimum on the exact map, at most four useful identity displays
   per tint, strictly more useful displays than the neutral estimate
   and paired game per tint, and no loss of any useful display
   against the 64-render map. The last rule gives a one-sided
   95% upper bound under 5% for lost displays with independent
   sampling. No pooling across tints or models.
4. Separately ask whether the 32-render direct estimate can
   predict usefulness of the balanced chart game on the same
   donors. Require the visual controls and zero majority
   disagreements per tint for that purpose. Report individual
   reader disagreement as well. No claim about a new training
   collection, generator, human rater or novel print style
   follows from this test.

## Can the same filter be easier to teach in different units?

The fixed [texture experiment](results/texture.json) lost every
clean outline fit. The root mean squared length of the desired
RGB change per drawing was 13.92. Demonstrating the same
operator on textures raised it to 25.36. For the cyanotype
it changed from 13.94 to 15.02. The median dose on the training
textures with perfect outline teachers was 0.68, with 0.21
unwanted change. All original comparisons using that bank
stand, including the unfinished stream and location tests.
This is a separate development study of the training examples.

Multiply **both** the 16 feature arrays and their RGB targets
by one positive constant before training. A shared linear map
fits the scaled pairs if and only if it fits the originals.
If it merely minimizes squared error it still minimizes that
error after the change of units. This does change the numerical
problem for the finite game. The fit exports its usual weights.
At evaluation supply the original features at raw 1×. Never
rescale, select or recalibrate a fitted slider.

Use the RMS length of the 16 changes in the purchased map's
demonstration on the fixed textures. Scale toward length 9,
12, 15 or 18 with a multiplier between 0.25 and 4. Include
keeping the original units. Use the release 0.20.1 budget
and perfect examples of the six mathematical effects in that
order, starting with outlines. Use seeds 1200000 and 1200001,
paired across the five options. Choose one setting for all
effects by the smallest worst relative RGB error on the
384 training drawings and the 128 location collection inputs.
For each combination of effect and bank divide total squared
RGB error over both seeds by the corresponding squared signal,
then take a square root. Break ties in favor of the original
units followed by smaller lengths. These 60 development fits
use no outcomes from unfinished comparisons and no additional
test images. Publish their coefficients and the choice before
any evaluation of the selected change on new requests.

### Can we keep the original units?

Before reading the unit fits we also checked a design suggested
by the independent review. Choose the 16 demonstration textures
as a function of the size of the supplied filter's response.
The same 375 candidates cover all six clean effects. We verified
at least 50 usable fields per effect on geometry alone. The
[original design](textures.py) never measured the size of the
change it asked the trainer to learn.

For a supplied map, keep the textures with full feature rank
(smallest eigenvalue greater than 1e−5) and response length
between 10 and 15. If there are fewer than 16, use the
remaining full-rank candidates closest to that range, breaking
ties by index. To choose among eligible inputs, start empty.
At each step consider adding each available field once and
pick the one minimizing the worse of the two trace scores on
the training drawings and the location collection. Break ties
by pool order. This rule keeps valid 64 × 64 gray inputs and
uses the supplied operator without any change of scale.

Make **12** development fits on the same six exact edits and
two seeds. Check their worst relative error on both training
banks using the same calculation as the units study. Keep
this alternative separate from the choice of units.

### A separate test on new requests and a third photographic bank

Keep photographs 600–663 for a new test of geometry. The
corresponding SD-Turbo neutral generation for the print study
has started. We have not seen the images, any judgments of
them or the scores. Preprocess and group them as in the
[earlier comparison](#do-the-same-edits-work-on-unfamiliar-shapes).
Use the same nominal 1× test on each bank. **Joint success**
means the same fit works on the drawings and on this new
photographic bank. As before this means 52 of 64 scenes and
eight of each framing, at most 15% spill and at most 25%
dose error. Count a scene with zero signal as a miss. Score
the wrong effect on both banks. For the first two tasks use
the other task and for the other four use the competing
location. Never count a short collection as a pass.

Use 32 new requests per cell of the original ten, seed
1210000 + 1000i + j, in the existing order. Also make 20 per
cell in the eight location conditions with base 1230000. The
two panels answer separate questions. New draws use the
previously defined generators, teachers, reader assumptions,
four groups of test drawings, released trainer, 128 steps
and paired initialization. These are new collections drawn
from the same menus of subjects. Keep the results separate
from the studies that were already collecting data.

Freeze a single choice of demonstration from the development
evidence before making the predictions or fitting any of
these new requests. In particular require a check on exact
inputs before buying a full panel. If the development tests
show a further obstacle, address it using the development
data and document the additional choices before the first
new fit. The limit on the demonstration remains the same
16 fields with an unchanged supplied operator. Record all
development attempts.

1. **Outlines and cyanotypes.** Compare both training
   demonstrations, original textures and the proposed change,
   using (a) exact maps and (b) the stopped six at the 24-start
   floor with targeted checks as in [the original test](#can-fewer-examples-define-the-direction).
   Keep the same map between these arms. Also compare the
   stopped 16 and both full-price plans (16 and six) under
   the proposed change. Seven fits per request, 2,240 in all.
2. **Location.** Compare the same two demonstrations on the
   exact map and on the stopped rule that protects a minority,
   with up to five judgments. Also run the full-review
   rule under the proposed change. Keep the previously
   defined 90% simulated reader and the same responses to a
   given question across plans. Five fits per request, 800
   in all.

**Decisions in each panel.** A demonstration qualifies only
if the new exact fits jointly succeed on at least 31 of 32
requests per original cell or 19 of 20 per location cell.
Require no wrong-effect passes from the new clean fits on
either bank. The comparison with the earlier method measures
recovery from a failed control and must show the old control
separately. For a gain in joint reliability on the paid plan
require at least five percentage points, a positive lower
bound of the usual paired 95% interval and no cell loss over
five points. Also require no loss beyond five points in a
cell of either individual bank and no increase in the count
of wrong-effect passes. Keep the result even if the control
check disqualifies the comparison.

For the first two tasks also require zero wrong-effect
passes on the proposed plans. Separately test the six against
the stopped 16 for an improvement under that same gain rule.
To credit a lower price require the preservation tests for
joint success and both individual banks against both full-price
plans, plus a mean price at most 60 renders. Preservation
requires a paired lower bound strictly above −2 points and
no loss over five points in a cell. For locations, report
how often the competing location succeeds. To credit a
saving require at most 20% as many judgments, at most five
for any request, at most 1% observed wrong-location passes,
and the same preservation tests against full review with
the proposed demonstration. All of these additional tests
require the proposed exact checks to pass. Show gains by
effect. Do not pool percentages across the two panels or
treat repeated tests on shared images as independent.

### Does a small demonstration predict the repair?

Use the errors from the two calibration seeds on each
exact teaching map. For each of the fixed and proposed
presentations subtract the exact map from the corresponding
fitted weights. For each purchased estimate of the same edit,
add these two errors separately to that estimate. Average the
two binary results on the request's drawings and **first**
photographic bank, requiring a pass on both. Also predict by
applying the supplied map itself on both banks. Since the map
is identical before and after changing the demonstrations,
this second forecast necessarily predicts a tie for that
change. Keep both predictions before seeing any new game fits.
If the final choice requires more development, use the same
two seeds on its six exact demonstrations.

For each panel test the difference between the game and the
predicted gain from changing only how we teach the stopped
estimates. Require a paired 95% interval strictly within
±5 points. Report squared probability error on the two paid
plans, and check predictions of other contrasts separately.
These intervals condition on two calibration errors per
effect and the chosen demonstrations. The calibration outcomes
also inform the choice of demonstration. Give their cost and
test generalization on the new draws. No prediction may use the
new photographic bank.

### Can sparse changes survive on drawings?

The [first adaptive bank](results/band-choice.json) recovered
both clean outline fits on all 384 training drawings and 128
location collection images. For the rim only four of 384
drawings passed for one seed and none for the other. Its
target length was 11.34 on the demonstrations but only 4.03
on drawings. A small leak compared with a large demonstration
can overwhelm the same effect elsewhere. We have not opened
the units sweep or any of the new recovery outcomes.

For each map W supplied by the collector, let E(H) be the
mean squared response length on fields with average feature
product H. For each of the two collection distributions G
measure the earlier trace score, divided by E(G). Multiply
the worse result by max(E(H), 3.25²). This estimates relative
error if we can hold the training response at length 13 by
changing units, up to a factor of four. It treats training
errors as isotropic. As a check on that approximation, test
three lengths on the same selected fields. The rule uses
the estimated map, never a clean reference to select fields
for an imperfect estimate.

Starting empty, greedily add the full-rank field that minimizes
this score among the original 375 candidates, as in the previous
selection. Fall back to the original 16 if either reference
has negligible energy. The development calculation predicts
a drop from 2.88 to 0.65 for the square root of the worst
relative score on the rim, and from 0.91 to 0.67 for outlines.
These are predictions about inputs alone.

Use the same two seeds with each of **11, 13 and 15** as
the training length for all six exact maps, 36 more fits.
To choose between the three, the original bank with the
winning unit change and the length-restricted alternative,
maximize the smallest fraction of passing development scenes
on any combination of effect, seed and collection distribution.
Break ties by smaller worst relative RMS error as in the units
study, then by smaller mean squared relative error and finally
in the order restricted, units, relative at increasing length.
This choice uses all six tasks together. No result from the
new requests enters it. Check the resulting choice on four
more exact training seeds (1200002–1200005) on the same six
operators before starting the new test. Report these 24 fits
separately. Reuse only the first two calibration errors in
the [forecast](#does-a-small-demonstration-predict-the-repair).

### What could zero observed losses hide?

As in the [earlier comparisons](stream_readout.py), add a
separate one-sided 95% upper bound on the frequency of a loss
against each alternative. Compute it on joint success and each
bank, counting only losses. Use the same bound on the frequency
of predicting the wrong effect on either bank. The calculation
uses independent requests at fixed proportions over conditions.
These bounds supplement the paired differences. They do not
replace the tests above. In particular the 1% criterion for
incorrect location uses the observed proportion. Even observing
none on 160 requests would allow a rate above 1%.

### Can length in the trainer's coordinates predict the game better?

This is one supplementary forecast. The [original two-error
prediction](results/recovery-plan.csv) is frozen. None of
the 3,040 corresponding game fits have started.

In the [units pilot](results/units-development.json), on
the first seed with fixed textures, increasing the training
length from 12 to 18 moved the length learned for an interior
tint from 12.63 to 12.60. The learned length barely changed
on four other tasks. Outlines were an exception, moving from
13.54 to 16.53. This suggests a cheap alternative to adding
the old error unchanged. Keep the training length effectively
constant and let the predicted direction follow the estimate.
Use a single rule across all six edits, including outlines.

For a demonstration with scaled inputs X, take the upper
triangular factor R of the mean of XᵀX plus 10⁻⁸I so that
RᵀR equals this regularized product. These are the coordinates
used to decorrelate the training inputs. Use the subscript 0
for the exact demonstration of that effect with the same
choice of method. Let W be the purchased map and V₀ the
earlier game fit to the exact map W₀. Predict

`R⁻¹ (R W × ‖R₀ W₀‖ / ‖R W‖ + R₀ (V₀ − W₀))`.

Here each norm is the square root of the sum of squared
entries. For negligible input signal or an incomplete set,
predict failure. Use just the two original calibration fits
for each effect and method, with the same drawings and first
photographic bank as the original forecast. No fresh test
photographs, additional calibration seeds or later fits may
inform this prediction. The prediction never supplies a
target to the game.

Save the new per-seed predictions before training and keep
every comparison in the original forecast. In each panel
test the adaptive versus fixed stopped gain by the same ±5
point interval rule. Report the paired reduction in mean
squared probability error across those two arms compared
with the two-error forecast, resampling whole requests
within conditions. Credit better individual prediction in
a panel only if the lower bound exceeds zero. Report each
panel separately, including if the forecast hurts. This
supplement does not change the original tests.

## Can we certify an estimate when a large fraction of requests change?

The [earlier stopping rule](remaining.py) is cheap when most
paired game outcomes tie. The [new forecast](results/recovery-plan.csv)
predicts a change on more than half of each panel. Check a
different way of paying for just enough training to estimate
the **joint success gain on these fixed requests**. Finish all
the fits for independent evaluation. No new observations from
those fits go into the design. This is a replay of an audit,
separate from the forecast accuracy tests above.

**Predict first, then pay to check mistakes.** For a single
comparison with n paired requests there are 2n binary outcomes.
A miss on the proposed arm or a success on the comparator
subtracts one from the maximum possible gain of n. Predict
every individual fit in advance. Count an incomplete collection
as a known miss. Pay for any priority fits. Divide the rest
by the sign of the only possible correction. For example,
an unexpected success on the proposed arm contributes +1 and
an unexpected success on the comparator contributes −1. The
outcomes are fixed even if the same initializations or subjects
occur on both sides.

Compare three prespecified designs.

- **Calibration.** Use two predictions from adding the old
  errors and two from [transferring them in training coordinates](results/length-forecast.csv).
  Pay up front for every disagreement. Trust a unanimous answer
  as the provisional value on the remainder.
- **Direct.** Predict from the supplied map on the original
  forecast banks. No pilot fits or priority list.
- **No prediction.** Set all predictions to failure and use no
  priority list. This checks the value of the other information
  at the same precision.

Within the two sets draw separate uniform random orders before
any training. Check at 25%, 45% and 65% of each set, rounded
up, then buy the rest if needed. For any proposed total number
of necessary corrections in each set, the two counts seen so
far have independent hypergeometric distributions. To rule out
a proposed **large** net correction, multiply the probability
of at most the observed positive count by that of at least the
observed negative count. To rule out a **small** net correction,
reverse both tails. Test each product against 1/1,000. Use
exact integer arithmetic. Keep the range of net counts that
survives both tests. Intersect ranges over looks. If the
intersection becomes empty buy the rest.

At the true totals the inclusive tail probabilities are
independently at least as large in distribution as uniforms.
For two independent uniforms the chance their product is at
most t is t + t log(1/t), by integrating min(1, t/x) from
zero to one. A union bound over both tails and all three looks
gives at most 6 × (1 + log 1000) / 1000, below 0.048. We do
not assume independence **between** looks. If the interval for
the gain is at most ten percentage points wide, return its
midpoint. Otherwise continue. This bounds the chance of missing
the full result by more than five points in **one prespecified
comparison** by less than 5%. It does not cover a search over
competing estimates, subject sampling, a worst condition or the
effect on new requests.

Use the original panel order. Compare the adaptive stopped
plan to the fixed stopped plan first, then to the remaining
paid alternatives in [plan order](recovery.py). Use seeds
1240000 + 100i + 10j + k for panel i, comparison j and
correction sign k, all starting at zero. Generate the negative
order first. Use the same seed conventions for each design.
Publish the plan digest before training and report every result,
including failures to save. Count training attempts checked and
the two calibration fits per effect and distinct demonstration
used. The development search is a separate cost. Call an
audit inexpensive on a panel if it saves at least a quarter
of the complete fits after calibration and the observed error
is within five points. Do not combine costs across panels or
confuse this precision with proving a five-point improvement.

### Portability check before starting the 3,040 new attempts

The [locked inputs](results/recovery-plan.csv), all forecasts
and both random inspection orders per comparison were already
fixed when a second CPU host became available. Use the same
frozen checkout, single-threaded trainer and release packages
on this host. No shared GPU or new training code. The second
host has a CPU-only PyTorch build at the same 2.13.0 version.
Use the common AVX2 instruction set. We checked all 152 input
records in each of shards 0, 9 and 19 before training.
Repeating [one additional calibration seed](results/relative-check.json)
on each of the six effects gave byte-identical exported weights
on both machines. Recheck a fit per arm and effect on the
original host. Keep CPU measurements for this batch separate
from estimates of speedup on the first machine.

## Can a stronger full-price plan change the decision?

The [two calibration errors](results/recovery-plan.csv)
predicted that a stopped collection would beat two attempts on
every subject, 290 versus 257.5 of 320. The estimate supplied
to the game predicted the reverse, 309 versus 320. The
[training-coordinate forecast](results/length-forecast.csv)
also favored the cheaper plan. Full price gives more strong
examples to choose from. A target at the upper quartile of
their lengths could already be too strong by the time the
game learns it. The new recovery fits are in progress. We
have read no outcomes from them.

### Cheap search for a common target strength

Revisit the 320 earlier development requests beginning at
830000 with a floor of 24 starts and with both proposals on
all 32 subjects. Keep the targeted rank and use the top six
for direction at both prices. Apply one factor to the estimated
map **before** selecting the demonstration and buying training.
We are changing the strength we ask the teacher to show. This
is different from changing units on both sides of a training
pair. The exported weights and user setting stay untouched.

Try 80% through 110% in steps of 2.5 points. Predict joint
success on the original drawings and first photographic
bank using both the supplied estimate and the two errors from
the exact demonstrations. The latter predicts how the training
game may disturb the edit. As in the frozen forecast, add
the same errors for the effect regardless of which textures
show the new estimate. Use a single factor for both prices
and both edits. Maximize the worse predicted game rate at
the two prices, breaking ties by higher mean predicted game
rate, then by the worse direct rate and then by distance
from 100%, with smaller factors first on an exact tie.

Only justify a further paired comparison if **at least one
price gains five points** on predicted game success without
a loss of more than five points in any condition at either
price. Also require the direct predictions to lose at most
five points overall at each price. Keep the original forecasts,
their evaluation and the complete record of this search.
Use fresh requests for any test of the chosen teaching change.
Do not use new game results to choose the factor.

### Test 95% teaching strength on new draws

The [cheap search](results/strength-search.json) chose 95%.
On development it predicts 305.5 instead of 291 joint passes
at the stopped price and 317 instead of 256 at full price.
No condition lost predicted passes. Direct predictions changed
by −2 and zero of 320. This qualifies for a paired comparison.
We committed the choice before reading out the adaptive games.
Do not try other strengths on the new outcomes.

Keep the adaptive texture choice and length 13, the released
0.20.1 game, 128 updates, one training seed per request shared
between methods, and no adjustment on export. Use 32 new draws
per original condition, seeds 1270000 + 1000 × condition index
+ offset, in the same order as the previous two-edit test.
Count all **320 requests** on each of five arms, 1,600 attempts
in total. Each fresh request gets new drawings but shares the
third photographic bank with the adaptive test. Fresh refers to
the draws, not to an independent photographic sample.

* Exact control with no reduction.
* Stop at 24 or later and use the top six of 16 for direction.
  Teach the estimated map either unchanged or multiplied by 0.95.
* Buy both edits on every subject and use the top six of 16.
  Teach both strengths again.

Within each price require identical starts, purchases, scores
used for selection, 16 choices and six directions. Any missing
collection fails both times. The target changes **before**
choosing fields and units. This can change the fields and
multiplier. A change to the final slider would test a different
question. Record the new estimates, teaching choices and all
three joint forecasts before fitting. Also count how many
judgments and renders the collector used.

**Primary question.** Does the reduction improve the full-price
game? Compare 95% with 100% using the previous paired gain
rule. Require a joint improvement of five points or more with
a positive lower 95% paired bootstrap bound and no condition
worse by over five points on either bank or jointly. Require
the exact control to succeed at least 31 times in every
condition, with zero wrong effects on all five arms. Count
a win only if the very same fit works on both banks at raw 1×.
At the stopped price report the gain test separately and also
whether quality is preserved under the two-point rule. Only
recommend a common reduction if it improves full price and
preserves the stopped result.

**Price question.** Compare the reduced stopped method with
both full-price methods on the same draws. Also compare the
original stopped plan with both. As before, a saving requires
all three lower bounds above −2 points and no condition falling
by over five points, versus *each* full-price method. Require
at most 60 renders on average and the same exact and wrong
effect checks. Report the six paired contrasts separately.
No pooling these tests with the earlier panels.

**Prediction.** For the primary contrast and each other contrast,
measure whether the direct forecast, the two additive errors
or the length forecast predicts the change within five points.
Keep the whole paired 95% interval criterion and the same
first bank of photographic shapes for prediction. We chose
the factor on the additive forecast. Testing this on fresh
requests measures how helpful that choice was for this
particular pair of edits. It cannot validate a search across
unrelated styles.

### Would using the estimate itself change the decision?

The demonstration construction assumes we can express the
requested edit as a shared linear map. In this restricted case
we can also apply the estimated map directly. We have not read
the 3,040 adaptive games or run the 1,600 strength tests.
The earlier direct predictions on the first photographic
bank look competitive. Assess both paths on exactly the same
test material before interpreting the value of training.

Keep every estimate in both studies and score it without
learning from the demonstrations. Use the third photographic
bank, the same drawings, the same 1× tests and all missing
attempts. Keep the forecasts on the first bank as they were.
For each estimate report both successes, wins, losses and
the paired game minus estimate differences. The primary
comparison in each of the first two panels uses the stopped
adaptive method. In the strength test also check both prices
and both strengths with and without the game. Keep the
score for the estimated map at 95% matched to its own game.

Check the cost and preservation decisions on the unmodified
estimates themselves. For the two edits compare stopping with
both full methods in each panel. On placement compare limited
with full review. Use the exact, wrong-effect and preservation
rules above. Report if skipping training itself preserves
quality against the matched adaptive game. Credit a benefit
from game training only under the same five-point gain,
control and worst-condition rules as the adaptive test.
Applying the estimate instead of training once is feasible
only for a directly usable map. It does not show that training
can be dropped from a generative model.

### What will clipping do to the two-bank tests?

The adaptive and strength tests use RGB changes before rounding,
as specified above. A small change in an already bright area
may disappear on a display. As a sensitivity check, repeat
the decision rules on **8-bit** outputs. This is an additional
measurement on the same 480 and 320 draws, including the
incomplete cyanotype, after locking all training choices and
predictions but before reading out either study.

Use the original 64 drawings of each draw and the same
64 grayscale photographic shapes. For each of the 4,640
attempts check both the game and the supplied map. For each
scene round the neutral, requested, competing and actual outputs
separately to the nearest 8-bit RGB levels after clipping to
the unit interval. Use round to even for exact halfway
values. Measure the difference from the rounded neutral and
apply the original strength and spill tests to those differences.
Keep all decisions including wrong-effect successes. A zero
requested difference still fails the scene.

Report the number newly passing and newly failing on both
banks together. Reapply the same controls, contrasts and
thresholds to the rounded scores. Call an original gain or
saving robust to display only when it passes both ways.
Keep the original unrounded forecasts and evaluation primary.
This measures numerical fidelity, separate from visual votes.

### Is a second training run necessary to try a nearby strength?

A reviewer noticed a cancellation in the [locked inputs](results/strength-trial-plan.csv).
We have not started the strength fits or read the adaptive
outcomes. At each price **319** of the 320 requests have 16
teachers. All 638 complete pairs use the same ordered fields
at both strengths, and 0.95 times the new multiplier agrees
with the old one within 2 × 10⁻¹⁴.

Let `X` denote the demonstrations after the common multiplier
and `W` the original estimate. On these pairs the lower
strength has `X′ ≈ X / 0.95` and `W′ = 0.95 W`. Thus
`X′ W′ ≈ X W`. With exact whitening, scaling `X` alone by
a positive number would leave the inputs seen by the game
unchanged. Its export back to the original features would
multiply the fitted weights by 0.95. Regularization inside
the factorization, floating-point rounding and the training
path can break this argument. It also need not apply to
a change of fields or a multiplier hitting a limit.

As a supplementary test predict each 95% export by scaling
the matched 100% export by 0.95. Score with the original
drawings and **third** photographic bank to isolate the error
of substituting one fit for the other. This comparison buys
one full fit per request per price. It has a different
information budget from the forecasts made without seeing
any of these games. Still run both games. No other factor may
be tried on these 320 new test requests.

For each price check the 319 complete pairs, maximum absolute
coefficient difference and relative Frobenius errors, with
median, 95th percentile and maximum. Separately check the
equality of the scaled training targets and the actual
whitened inputs at the precision used by the released game.
On **all** 320 requests measure agreement for the joint
pass, both bank decisions and wrong effects. Report the
change in joint success relative to the original 100% fit
for both the forecast and the rerun. Call this a useful
substitute at a price if the paired 95% interval for the
difference between those changes is strictly inside ±2
points and at least 99% of requests have identical decisions
on all four indicators. Keep a separate count of byte-identical
and merely close coefficients. If it works, treat changes
in performance as evidence about strength calibration and
the cost of the search. They need not imply better learning.
Nothing here changes the raw 1× score of an actual export.

### Controls for applying a map without training

The comparison between the adaptive and fixed demonstrations
still uses the adaptive controls specified in the original
test. For the later **game versus estimate** tables apply
each method's own exact control. Treat the old fixed results
as descriptive if their own check fails. For placement report
quality preservation and change in wrong answers separately.
To say one can skip training require the matched direct map
to meet the same observed 1% wrong-location limit in addition
to preserving quality and having no increased wrong rate.

### How much did choosing different fields add?

The main adaptive comparison changes two things together.
We choose the 16 demonstration images from the estimated
map, and we also change the units in which we show that map.
A second reviewer suggested holding one of these fixed.
We have the original plans and pilot results but have not
scored the 3,040 adaptive fits. Leave that study untouched.

Keep the **original fixed fields**. Apply the adaptive rule's
multiplier to achieve a length of 13, with the same limits
of ¼ and 4, recomputed for these fields. This preserves the
supplied map. Keep the exact and stopped estimates from the
480 requests and run these two additional games per request,
**960 attempts** in all. Verify each purchase, selected
teacher, direction, map, field and training seed against the
fixed plan. Verify target length and scale from the same
16 training images. Keep the earlier definitions of both
banks, costs, error limits, paired intervals and missed
collections. Use only raw 1× for this additional comparison.

Measure the two steps **in this order** on each panel.

1. Hold the original fields fixed. Compare matching the
   training length with leaving the original units alone.
2. Keep the rule for matching length. Compare the adaptive
   fields with the original fixed fields.

For each step show the clean and paid changes separately.
The primary result for each step is the paid change. Credit
a gain only with the same five-point rule as before, using
the new method's own exact control and wrong-effect checks.
Also ask if using only the fixed fields with the new length
preserves the adaptive result, with the two-point rule and
the fixed method's own controls. Keep the two panels separate.
These are conditional effects along a path, with no test of
interactions or search over lengths on the new requests.

Before these 960 fits, run the two original calibration seeds
on each of the six exact maps with the fixed fields and
length 13. Freeze the 12 exports and predict the new fits
with the same two-error procedure as before. Score the two
predicted **paid** changes on each panel with the same
five-point interval criterion. This additional control gives
no right to replace the original comparisons.

## Can the inexpensive print teacher survive a new collection?

The last test changed the photographs used to judge the result
but kept four training collections per tint. The 32-positive
rule matched the desired shade in seven of eight requests on
the last set of subjects, versus five of eight on the earlier
set. The last blind reading is still in progress. Here we
change the training data and require a pass on **both** sets
with the same filter. We are testing the numerical shade.

Use [256 further descriptions](print-collections.txt) in eight
consecutive blocks of 32, each balanced across objects, animals,
landscapes and built environments. For each description buy
the same 384 × 384 suffix render as in the 32-positive method,
once for sepia and once for cyanotype. Assign one new noise
seed per subject, 1670000 through 1670255, shared by the two
tints. No neutral, alternate wording, replacement or external
reference. Count all **512 renders**, including rejected images.
Keep the pinned one-step generator and the existing automatic
grade. Use only older data to choose a second estimator.
Do not look at the new images or their scores before saving
the design and locking that choice.

Compare the original 32 graded positives with a plan chosen
on old collections at 16, 24 or 32 attempts. A method can
use only its paid prefix, in order. Apply the map itself
and also fit one released 0.20.0 game on the locked balanced
color chart. Compare with an exact-reference control per block
and tint. Each request gets one common training seed,
1680000 + 2 × block index + tint index, starting at zero with
sepia first. Keep the same color standards, dose tests, and
wrong-tint checks as in the 64-subject study. No new visual
claim follows from these numbers.

Use all eight collections per tint. The main score is how often
one game fit at 1× passes the shade check on **both** groups of
64 photographs, including at least eight per category of 16 in
each. Measure the direct estimate and its agreement with the
game separately. Save every selection, target and prediction
before training and the weights before opening new scores.
Report failures per group, disagreement between the two test
sets and per-tint counts. These are new training draws with
fixed test banks. Do not pool them with the earlier collections.

### Search older collections for the challenger

The new images are queued. Keep them out of the search.
Use all six **older** training collections per tint, including
the four that supplied the filters on the previous subject
test. Read only [the suffix colors](results/positive-bands.json)
and the [first two sets](results/positive-dev-bands.json).
To approximate shade success, apply the estimate before
clipping on the very first 64 photographs, IDs 88–151.
That bank is separate from the two used for the new games.
No new training, rendering or inspection during the search.

Within each block use the same 128 random subject orders for
both tints, seeded by 1690000 plus the block index. Use the
first 16, 24 or 32 subjects. Keep the same clear grade,
brightness bands and minimum of three contributions per band.
Compare the channel medians with means, means dropping a
tenth at each end, and means dropping a quarter at each end.
Round the number removed down, separately by band. Subtract
residual luma as before. As a second small change, keep all
the measured difference between the two bands or shrink it to
75% or 50%, preserving their midpoint. This gives **36 rules**.
With every rule, use the same formula for both tints. No
estimate gets the correct shade as input.

Keep 32, median, 100% as the original. Choose a **distinct**
challenger with no wrong-tint success in development. Rank
by the lower of the two per-tint success rates. Among the
challengers within three points of the best such rate,
take the cheapest. Resolve ties by higher worst rate, then
higher mean success, higher mean fraction of scenes passed,
then earlier entry in the order of statistics and differences
listed above. Report how it compared with the original.
At 32 count the full collection once per order to maintain
equal weight across conditions. Repeated orders and prefixes
do not constitute independent collections.

### Decisions on eight fresh collections per tint

Use the **same initializations** for the exact-reference game,
the original and the challenger within a request. The exact
chart and the candidate being credited must each pass on
at least six of eight in each tint with zero wrong successes.
Require that only the unit reference dose passes on both
sets of photographs. Apply the same checks to the direct
estimates when discussing their performance.

* A price cut must cost at most 24 renders, preserve every
  joint success of the original game, and meet those checks.
  A stronger result at either price requires at least two
  extra paired joint successes out of 16 with no net loss
  in either tint and the same checks. These are practical
  criteria for this small panel. Give wins and losses and
  the uncertainty on lost successes. Neither threshold
  establishes equivalence on new collections.
* For each rule ask whether its direct **displayed** estimate
  predicts all 16 joint game decisions. Also report the
  approximation available from the original **unrounded**
  fast screen on the first bank for these fresh collections.
  Save these fast predictions before the game fits. Distinguish
  errors in the estimated shade from errors in learning the map.
  Changes in agreement on the two display banks might also
  reflect subjects and rounding.
* No further changes to the rule or grading on these draws.
  Keep both methods even if the search fails to beat the
  original. The two-tint collections use paired subjects
  and random seeds, so report per-tint uncertainty separately.

### Lock the middle-half mean on the older collections

[Search table](results/collection-search.json) SHA-256
`e8ef62a54df4044c75acb0d3c4bfdfcc34dabb2039450fef1a7ec6d8470ad6ae`.
Keep **32** attempts. For each brightness band drop the
outer quarter of readings from each end, separately by
channel. Average the remainder and keep the full difference
between bands. The original median passed five of six older
collections for each tint. The new estimate passed six of
six in each. Full means and 10% trimming did too, but passed
fewer individual scenes. The best cheaper rule scored 711/768
on its worse tint across repeated orders. That misses the
97% cutoff. We are testing a possible improvement at equal
cost. Neither new method gets credit for a price cut.

The search used only the two old files for positive colors,
the previous standards and the old development scene statistics.
The new suffix renders are in progress. No new image or
measurement has entered this choice.

## Do the two original edits need a special grade on every pair?

The 24-start policy still asks for a check specific to the
requested effect on every eligible pair. Those checks score
both outlines, or the blue in highlights as well as shadows.
We have a separate five-vote procedure for binary location.
Here we have three grades. A dim proposal doesn't prove
the other group is right. Can we spend fewer **targeted**
grades while holding purchases and the training method fixed?

Keep the 24-start floor, eligibility, 16 selected pairs, the
adaptive length-13 method, unadjusted 1× test and joint
criterion. We still need the ordinary intensity, quality
and match scores on the paid proposals and the same neutral
features and pixel changes. Use the original noisy targeted
grades, 0, 1 or 2. Do not count the ordinary scores as saved.
All labels here are simulated.

### Search only the old development requests

Use the 320 draws at 830000 already used to choose the
floor and strength, the first photo bank and the same two
exact calibration errors. Select 16 with the coarse rule,
replacing effect-specific evidence with the original cutoffs
on intensity. Compare keeping and dropping the direction
bonus in this step. Use the [two-group split](modes.py)
on those 16. For each group order by decreasing intensity
or by decreasing centrality. Ask about the first zero,
one or two in each group, without replacing a missing
member. The higher mean grade wins. With tied means or
no questions, prefer the group with the higher mean **subject
match** over all its members. Break ties by larger group,
then group zero. A single unsplit set needs no questions.

Set the direction with up to the first six of the winning
group in that same order. Estimate size from the 75th
percentile of all 16 changes or the chosen subset, using
the same scaling limits. Compare nominal multipliers of
100% and 95%. This gives **48 rules**. Rank using total
predicted joint passes averaged over the two calibration
errors, then the worst of the ten conditions, then total
direct passes, then fewer grades and grid order. Enumerate
direction bonus present first, intensity first, zero then
one then two questions per group, all 16 first, 100% first.
Keep a winner for zero checks and one for a positive budget.

Advance to games if either winner predicts at least 93%
joint success, no condition below 80%, and at most three
points behind the higher of the two targeted stopped
predictions on average. Record the original coarse stopped
rule with no specific checks as a separate comparison.
If we advance, include both winners, the original coarse
rule at 100% and, if different, the positive-budget rule
with the questions removed and all other choices unchanged.
Keep the grades out of every operation before the callback.
A missing set always counts as a failure.

### Test a smaller grade budget with the same purchases

Use the 320 paired requests at 1270000 and the exact and
targeted stopped fits from the [strength trial](#test-95-teaching-strength-on-new-draws).
The new rules may see only the paid examples and answers
they buy. Lock the development choice, decisions and forecasts
before any game outcomes on these requests. Train at the
same seed as the earlier methods. Verify the paid prefixes
and labels through the live collector on every request.
The earlier 24-start and recovery comparisons stay unchanged.

Check the positive-budget winner first, then the zero-budget
one separately. Either can save targeted grades only if it
uses at most four per request and at most a quarter as many
in total, compared with grading all eligible proposals.
Against **each** of 100% and 95% stopped with full targeted
grading, require the lower bound above −2 points on drawings,
photos and their joint result, with no loss above five points
in any condition on any of these three outcomes. Use the
same third photo bank, exact controls and zero wrong-effect
checks as for the strength trial. These are gates on individual
comparisons. No combined confidence claim over the two winners.

Also give the joint gain over the original coarse policy,
and the effect of just adding the targeted checks back to
the otherwise identical rule. A gain uses the five-point
rule, including a positive paired lower bound and the same
condition and control checks. For each comparison ask if
the **whole** paired error interval against the two-seed
prediction falls inside ±5 points. Report the direct
estimates separately, on the same evaluation banks. This
study cannot tell us how well real graders would do.

### Lock two checks per group

The [development screen](results/grade-search.json) predicted
308.5 of 320 for asking up to four questions. The targeted
95% comparator had 305.5 and the original coarse policy had
264. Both winning rules drop the bonus for agreement, order
each group by intensity, measure size across all 16 and multiply
the estimate by 0.95. With no questions the same rule predicted
293.5. The zero-check winner is therefore the matched control.
This gives three additional games per draw, 960 attempts.
The 320 previously fixed requests and training seeds remain
unchanged. The strength games have not started.

### Can we stop asking for grades earlier?

This is a follow-up on the same four-grade choices. An
independent check of the locked schedule found 1,263
questions and only 24 different target maps from asking
versus skipping every question. We know those totals
and the predicted pass counts. The four-grade training
has not started. A high rate of unneeded checks after
the fact does not tell us which ones to skip.

Keep both groups and the same two planned questions per
group, or one if it is a singleton. Call the group that
would win a tie A. If A has a planned grades and B has b,
then A wins exactly when b times A's grade sum is at least
a times B's grade sum. Check that inequality using the most
unfavorable remaining scores for either group. Return early
only if **all possible completions** produce the same
decision. The tie rule stays fixed. This certificate uses
no distributional assumption. The time saving assumes
the same answer to a question regardless of its position
and the other questions shown.

Compare all 24 orders of A1, A2, B1, B2 on the old 320
development draws. Skip absent positions without charge.
Choose the order using the fewest grade calls, then the
earliest permutation of the listed order. Save it before
measuring early stopping on the 320 strength requests.
Compare always asking, stopping in the original order and
stopping in the chosen order. Also report how few judgments
could suffice in hindsight by minimizing separately per
request. Such an order cannot be selected using only the
answers bought at run time.

Require identical purchases, chosen 16, direction set,
estimate and demonstration for every request. Check against
the locked answers, using the public callbacks on full RGB.
Exhaustively test each order, each group size from one to
two and every possible grade assignment. Do not change or
refit any estimate as a result. Report the savings in
queries on these fixed answers separately from any
quality comparison against the fully graded policy.

## Can we stop as soon as 16 examples qualify?

The 24-start test taught the first game much more reliably
on adaptive examples. It missed one price criterion, and
neither two-fit forecast resolved that teaching effect to
five points on both panels. We have seen all those scores.
The short grading policy and order are already chosen. The
new graded game results are still unknown.

Change only the minimum number of starts within each price
comparison. At **16**, stop as soon as 16 examples qualify.
At **24**, continue until at least 24 subjects have been
tried. Keep the same cap of 32 subjects, delayed retries,
96 renders, and charge every failure. Use the winning
four-grade policy with early stopping on the two ordinary
edits, and the minority-protecting five binary checks on
placement. Both prices use the same grading procedure.
Record every targeted question separately from render cost.

Use the same 10 cells of 32 and 8 cells of 20 as the
[adaptive test](results/recovery-plan.csv). Start again at
1,710,000 and 1,730,000 respectively, plus 1,000 times the
zero-based cell number and then the offset within it. On
each draw train the same released 0.20.1 game at that seed
on four inputs. Use adaptive examples for the exact map,
for the 16-start estimate and for the 24-start estimate.
Also teach the identical 16-start estimate with the old
fixed examples. Replay both purchases from full pixels.
Keep raw 1× scoring, the drawings and the same third photo
bank. This changes the request draws, not the image library.
Include short collections as failures. Also score every
supplied map directly without a fit.

Use the earlier paired intervals and condition checks
separately on each panel. Require at least 10% fewer
renders in total for the cheaper method, lower bounds
above −2 points for drawings, photos and both together,
no cell below −5 on any of those, and no increase in
wrong effects. Require the exact adaptive control to
pass all but at most one draw per cell with no wrong
effects, and zero wrong effects for both paid methods
on ordinary edits or at most 1% each on placement.
Evaluate the same price test on direct maps separately.
For the teaching change require at least five points on
the joint test, a positive lower bound, the same checks
on every cell and the adaptive control, and no increase
in wrong effects. The failed *old* exact control on
outlines is already known. Do not infer that a poor
result on fixed examples indicts the estimated map.

### Can a small prior sample reproduce the teaching gain?

Extract just the first four requests per cell in the
previous adaptive test, retaining both paid fits at
matched seeds. This is 144 fit attempts for 72 requests,
15% of the cost by count of rerunning both presentations
on all 480. For each successful calibration collection
save the difference between the learned and supplied
weights in the trainer's decorrelated coordinates, using
the training textures and units from that fit. For a new
request add back each such error from the same edit and
presentation, undoing the transformation with the new
training inputs. Score each candidate on its drawings
and the **first** photo bank. Use the fraction passing
both. Use the same calibration draw on both sides of
each comparison, across conditions and across prices.
A short collection always predicts zero.

Freeze all predictions before the first new game fit.
Compare with just using the supplied map, the earlier
two-error forecast and carrying forward the observed
success rate per edit on these same few earlier requests,
scored on the first photo bank. The historical rate does
not distinguish prices. For each panel predict the
adaptive minus fixed gain at 16 starts, then separately
the 16 minus 24 change with adaptive teaching. Keep the
target of a whole paired 95% interval for prediction error
strictly inside ±5 points. For the new forecast require
both the interval holding calibration fixed and a second
one resampling the four historical requests within each
cell, sharing each draw across all new requests for its
edit. Resample the new requests within each cell in both
cases. Report failures at either price and timing including
the historical fits. These checks are per comparison.
Agreement on an average does not imply agreement on
individual game outcomes.

### Which fits can a paired comparison omit exactly?

The locked inputs show that many of the new comparisons
will feed the game identical data. This is apparent before
any of the graded or minimum-start fits. Compare four
questions versus none on the matched 320 requests and
16 versus 24 starts on the matched 480. Use the minimum
plan's **adaptive** presentation on both sides. Count one
short collection as a known zero without a fit. For each
pair compare the seed, evaluation task, sequence of input
textures, multiplier and complete supplied map. Use the
same recipe, environment and initial state for both.
Identical requests contribute zero to every paired
difference. Keep them in every denominator and resample.

Actually run just the changed graded pairs independently,
then compare their exported arrays with the main run.
For the minimum-start test extract the corresponding
exports from the main run. In both cases require equality
of every skipped pair's parameters and its test answers
on the original full runs. Recreate each paired difference
and its interval from only the retained rows plus known
ties. Report fit counts including the full control runs
separately. This shortcut applies to paired differences
under deterministic replay. It cannot estimate the two
absolute rates, certify zero wrong effects on skipped
draws, or approximate a changed input by a similar one.

## How soon does the game itself reveal the effect?

The direct fit cannot distinguish two ways of presenting
the same map. The previous miniature game changed the
spatial coordinates and missed the size of the change.
Try **less training** on the original full images. This
is a second forecast on the locked minimum-start study.
Its planned prices, choices and four earlier forecasts are
known. The 1,920 full fits have not started. Leave those
forecasts and tests in place regardless of this result.

Reuse the 144 historical examples specified above. Repeat
the original 128 updates and take snapshots at 8, 16 and
32, preserving the 128-step horizon, initialization, noise
sequence and all other settings. Require the final weights
to match all 144 stored results exactly. This lets us
charge for the complete calibration trajectories. Compare
with using the early weights unmodified.

Let W be the supplied map and H the snapshot. In the
trainer's decorrelated coordinates, project H onto W to
get a scalar dose d. Split H into dW and the remainder.
Predict the final map by

```text
[1 + a(d − 1)] W + b(H − dW).
```

Choose a and b from 0 through 1.25 in steps of 1/8.
This includes applying the map directly and stopping
without correction. Use one pair of coefficients for
fixed demonstrations and another for adaptive ones,
shared across all edits. At each step minimize the
fraction of misclassified joint passes on the old draws,
giving equal weight to the two panels. Break ties by
the smaller squared distance to (1,1), then smaller a,
then smaller b. Use the earliest step whose mean of
those two error rates is within one percentage point
of the best. Both predictions and calibration labels
use the first photo bank and the corresponding drawings.
No new training choices, strength changes or retries
come from this search.

Lock the rule, run the early prefix on all three paid
arms of the 480 requests and save their predictions
**before** fitting the full games. Score the full results
on the planned drawings and third bank. For each panel
the primary comparison remains adaptive against fixed
teaching at the lower price. Test 16 against 24 with
adaptive teaching separately. Require the **whole**
paired 95% interval for full gain minus forecast inside
±5 percentage points on each panel. Report disagreement
on individual outcomes and the same forecasts from the
uncorrected snapshots. Also check agreement against
the identical photo bank, scoring the early maps on
the third set as a diagnostic only. These intervals are
conditional on the chosen rule and calibration sample.

To call this a fast stand-in require at least twofold
savings in total CPU time for the 1,440 paid predictions
versus training the same 1,440 fits. Charge all historical
fits, startup and rule selection. Sum times over workers.
For like-for-like timing exclude the full exact controls
if timed separately. Otherwise use three quarters of the
1,920-attempt total as an explicitly estimated baseline.
In that case show steps and actual CPU totals separately
and do not claim an exact speed ratio. Keep all previous
comparisons regardless of which forecast does best.

## How many purchased examples does an estimated filter need?

The previous policies still bought 16 distinct pairs even
when they taught the resulting estimate on a **different**
set of 16 training textures. Treat these as two separate
counts. Could fewer real purchases buy a good enough
estimate to teach? The new question applies only where
we can compute a common filter and synthesize matched
demonstrations. Keep the earlier tests, where a shortage
of the required 16 examples still fails.

### Search on the original two edits

We know the two-price strength results, the protected
decisions from early stopping and the purchases and
predictions from the minimum-start comparison. We have
not scored the graded or minimum-start games. The new
search uses the 320 older development menus and the
first photo bank only. Hold out a new set of 1,000 seeds.

Buy the first **4, 6, 8, 10 or 12** eligible pairs on
different subjects. Stop immediately at that count,
trying retries only after all 32 starts. Cap the price
at 96 and count every rejected render. Buy up to four
targeted grades under the previously locked early stop.
Keep the previously selected grouping and tie rule. Use
the strongest 1, 3 or 6 examples in the winning group,
or all of it when smaller. Use the original fallback if
there is only one group. Compute the median coefficient
and vary the following choices.

- Use no shrinkage or reduce inconsistent coefficients by
  the earlier median absolute deviation rule with factors
  0.25 or 1.
- Keep the median's own length or use the 50th, 75th
  or 87.5th percentile of individual lengths, measured over
  all eligible pairs or over just the direction examples.
  Keep the earlier clamp on length correction.
- Multiply by 0.85 to 1.10 in steps of 0.025. Charge the
  same price for the same purchases, regardless of the rule.

This gives 3,465 candidates. Compare with the locked
16-pair policy with four early grades and 95% strength.
Predict a pass on both banks using the estimated filter
and separately with the two historical errors from
adaptive exact-map fits. Average the latter two outcomes.
To reflect the 95% rescaling test, apply the strength
factor to both the estimated filter and the error in
this forecast. Evaluate all rules by the same two
forecasts. Short purchases predict failure.

At each count choose the best minimum of the two total
predictions, then the higher overall mean, then the
larger minimum cell count. Break further ties by the
strength closest to 1 and then enumeration order. Among
the winners that lose no more than 1.5 points overall
and no more than five points in any cell against the
16-pair reference by either forecast, take the cheapest
by purchased pair count. If none qualifies, take the best
of the five by the same ranking and mark it as a miss
on development. Test that one challenger regardless.

### One decision on 1,000 new requests

Use 100 draws per condition and edit at seed 1,810,000
plus 1,000 times the cell index and the within-cell offset.
Compare the winner against the **16-pair** reference
above and against the earlier **96-render** method with
full targeted grading, six examples setting direction
and 95% strength. Include a separate exact-map control.
All four arms get the same seed, 16 training examples,
the locked adaptive design with training length 13 and
128 steps in release 0.20.1. Use the first fit at 1×
on both the new drawings and the third photo bank.
Count incomplete purchases as failures in every rate.
Replay purchases and grades with the RGB callbacks.

The primary question is whether the winner can **cut
average render cost at least 20% against the 16-pair
reference** while preserving quality. Require zero wrong
effects in either arm, at least 99 of 100 joint exact
controls in every cell and no wrong exact controls. The
paired 95% lower bounds must exceed −2 points on each
bank and jointly. No condition may lose more than five
points on any of those three outcomes. Cap the winner's
targeted grades at four per draw. Report grades separately
and give the corresponding decision against 96 renders.
Do not credit an improvement over 96 if only the first
test passes. Also give the 16 vs 96 comparison under
the same gates. Use these criteria for the direct filters
as well, keeping their conclusions separate. For each
contrast report whether both ends of the paired interval
for forecast error fall strictly within ±5 points.

### How far does the rescaling shortcut travel?

The old 95% check agreed on all decisions. Before any
of these new outcomes, designate the first 10 draws per
cell as an additional check. From the winning estimate
at its chosen strength, fit **two further games** at
multipliers 0.8 and 1.1 relative to that setting. Use the
same inputs to the demonstration chooser except for this
multiplier, including identical seeds. Check for changes
in selected textures. Compare each retrained filter with
multiplying the original learned weights. Report decisions
on each bank and jointly, wrong effects, coverage and
coefficient differences. To support skipping those fits
on this panel require no decision difference on either
bank or in the wrong-effect test. Zero differences over
100 draws puts the one-sided 95% upper bound below 3%
under independent sampling. Give results by multiplier.
This check cannot make the earlier 95% comparison fail.

### Does buying less help by itself?

The [winner](results/few-search.json) buys 12 pairs and
shrinks inconsistent coefficients with factor 1. The
16-pair reference has factor 0. Their other settings
match. The price comparison above changes both choices.
The four-arm plan is being generated. There are no
training results on these 1,000 requests yet.

For a separate attribution check cross the two counts
with both shrinkage factors on **all 1,000** requests.
Add only the two missing arms and leave the original
comparison unchanged. Require identical paid images,
selected pairs, grades, direction set and multiplier at
a fixed count. Recompute the adaptive examples from
each new filter. Use the same training and scoring on
each seed. Give paired intervals for 12 minus 16 at each
shrinkage and 1 minus 0 at each price. Give the paired
interaction on the joint outcome, the first price
difference at factor 1 minus that at factor 0. Reuse
the same price gates separately for each comparison of
12 and 16, without changing which policy advanced.

For the original four arms also test the effect of
clipping and rounding to eight bits, using the existing
[display procedure](display_check.py). Recheck each
price decision on the displayed outputs. For the two
additional strength settings report how well the scaled
and retrained filters agree on displayed decisions.
Keep the raw outcomes primary. The extra two shrinkage
arms are for attribution on the raw score only.

## Should we reuse an old print?

The 512 renders for the eight new collections per tint are
in progress. We have already scored first fits on both sets
of 64 subjects for four previous collections. Those results
are known. We have no new fits yet from the 512 renders.

For an **unchanged** request we could have bought one of
those previous collections and kept its filter. Take the
first, set1, which is known to pass with both the supplied
32-render estimate and the first game trained on balanced
charts. Freeze these four filters, two per tint. Show all
four earlier collections as a sensitivity check. Use the
existing exported weights and existing per-image responses.
Verify that they are the same on the two panels. Check
the original wrong-print and dose controls.

Compare each frozen filter once against the distribution
of the eight new collections for that tint. Count the
32 renders and one training once. Do not count a preset
used eight times as eight replications. A preset qualifies
for reuse on a fixed target here if it passes on both banks
with no wrong print on either, including the dose checks.
We know the old outcomes so this is an accounting exercise.
It gives no new estimate of the success rate on unseen data.

## Does a different requested shade need different teachers?

Keep the two broad print categories and vary the named
pigment or finish. Use eight **new requests**. Within each
row the other request is the deliberate mix-up.

| Family | One request | Other request |
| --- | --- | --- |
| Warm | rust red ink on ivory paper | golden yellow ink on ivory paper |
| Warm | deep chocolate brown ink on cream paper | delicate pale peach ink on white paper |
| Cool | vivid cobalt blue ink on white paper | deep turquoise ink on white paper |
| Cool | dark midnight blue ink on pale blue paper | delicate pale sky blue ink on white paper |

### Collections and costs

For each suffix, append a comma, a space, “monochrome
photograph printed in ” and the specified words to
[32 subject prompts](print-shades.txt) in order. Use
one-step SD-Turbo on CPU with the same pinned weights,
settings and resolution as the fresh training collections.
Use seed 1,940,000 plus subject index from zero. Each
shade shares the subjects and seeds. The first 16 per
request are training images. The last 16 are independent
subjects for establishing a reference. Publish receipts
for all 256 renders. Do not use the references to choose
teachers, calibrate strength, select a training seed or
decide which requests to include. Keep failed attempts.

We are asking if the generator supplies examples of a
reproducible look that the **same** game can pick up.
Numerical success measures agreement with other responses
from this generator, not human approval of the interpretation.

### Four ways to obtain a filter

Keep the two-band model, the original automatic grade
for the family (sepia for warm and cyan for cool), and
the 16 balanced training charts, 128 updates and release
0.20.0 from the preceding print experiment. No fresh
promotion or calibration.

1. **Specific.** Use only clear training images of the
   requested shade. Apply the previously chosen middle-half
   mean, discarding a quarter at each end rounded down.
   Require at least three measurements per band.
2. **All.** Use the same 16 images and the same rule
   without the clear-print grade. This isolates selection.
3. **Crossed.** Use the specific estimate from the other
   request in the row. Give it the same training seed as
   the right one. This measures whether mixing up which
   shade was requested matters at equal price.
4. **Preset.** Use the existing direct and trained set1 filter
   for the broad family. This is free after a single
   32-render purchase and one fit. Reuse means the old
   initialization is fixed too.

Include the exact reference as a separate ceiling. Train
each new case with the first initialization at 1,950,000
plus its zero-based request index in row order, left to
right. Bind the new estimates before using the second
half of the images. Keep these 24 training choices when
adding the eight exact controls. With either missing band
the corresponding filter is unavailable. Count the fit
as a failure, including when the target cannot be measured.
No crossing across broad families.

### Endpoints

Compute the reference by the earlier channel-wise **median**
on clear independent reference images for that shade.
Require three readings per band. Report the sample sizes.
For each filter require one fit at 1× to work on **both**
64-image sets, at 512 pixels after clipping and rounding,
with at least 52 passes including eight in each group.
Use the usual 25% strength, 15% orthogonal and minimum
reference energy rules. Count successes on the opposite
broad standard or untinted silver at 1× in continuous
RGB as wrong prints. Check that 0, 0.5 and 1.5 times
the exact reference fail and 1× passes on both banks.
Keep the [earlier banks](results/subjects.json) fixed.
Report direct and trained results separately.

Use all eight requests. Report how many are measurable
and how many crossed **reference** filters pass for the
other shade. Lost distinction is a limitation. To credit
the specific teachers require all eight measurable,
at least three of four joint passes per family from both
the exact control and specific arm, no wrong prints for
those arms, the dose checks, at least two extra successes
against both crossed and preset with no net losses in
either family. For the separate grading question use the
same gates against All. Use the same thresholds for the
direct estimates separately. No significance claim from
eight requests. Count differences on the paired requests.
Use first-bank continuous scores from the stored features
and direct two-bank displayed decisions to predict training
on each available new estimate. Give all errors and counts
with missing references or filters separately. Distinguish
an unseen name for a pigment from a new kind of edit.

### Check whether the named shade is visible

Before reading numerical outcomes, reserve the first
12 images of the third bank in order, three per group.
For each request compare the first trained specific map
with the broad preset, and separately the crossed map.
Show OFF and two full-strength outputs with randomized
sides and the requested wording. Hide methods, numerical
standards, references and other responses. Use three AI
sessions in separate randomized orders. Ask for a preference
for the **named look** with the same subject and framing.
Allow equal or indistinguishable, neither acceptable and
unreadable. A majority picking one side is a win, a majority
for the other a loss. Other responses are ties. An unavailable
map on either side yields no visual comparison, counted
separately. Retain identical pairs as ties. Report raw
votes and majority outcomes per request. Interpret only as
a check on visual specificity by these readers. Do not
substitute this for the numerical endpoints.

## Do the improvements still add up on the same 1,000 requests?

The initial 96-render ranking comparison, later changes
to the strength and demonstrations, and price tests use
different draws. Before starting the 12-pair or shrinkage
game fits, add a common starting point to the 1,000 new
requests at seed 1,810,000. We know the purchases, prices
and predictions. Keep their earlier gates, controls and
plans. This is an additional comparison of the combined
policies. It does not change the winner of a search.

Replay the original four 96-render ranking cases from
[the release comparison](release.py) on exactly the same
32-subject menu. All three paid policies train on actual
simulated examples from their chosen scenes, including any
undesirable changes. Count every short collection as a
failure. Include the original 16-scene exact control with
the same trainer and initialization. Do not tune strength.
Use ParticleGAN 0.20.1 with the unchanged 128 steps.
Record selection hashes, price, counts of eligible proposals
and predictions from the fast comparison at nominal strength
(the original ridge fit at 1×) before fitting.

1. Begin with the original rank on 24 subjects, three edits each.
2. Compare the same rank on 32 subjects, two edits each.
3. Compare the new agreement rank on those same purchases.
4. Use the frozen **full** 96-render result from the new
   study with the common estimated filter, 95% strength
   and adaptive examples. This step changes more than one
   aspect of the teaching method.
5. Also show the earlier 16-pair reference and the 12-pair
   winner from that study, keeping their true prices.
   These are the same attempts as before, not replications.

The **primary equal-price** change is step 4 versus step 1.
Also report the cheaper 12-pair method versus step 1, step 4
versus step 3, the original ranking gain of step 3 versus
step 1, and the two changes from step 1 to 2 and step 2 to 3.
Use the same raw joint test on drawings and third-bank
grayscale shapes, keeping the same bootstrap and cells.
Give separate drawing and shape results and all wrong-effect
counts, including for the two kinds of exact control.
Require at least 99/100 joint successes in every cell and
zero wrong effects with both corresponding exact controls.
If a control fails, show the measured differences but
withhold a general gain claim for that endpoint. Give the
same control decision for each bank separately.

Require at least five points of gain, joint 95% lower
bound above zero, no condition falling more than five
points on either bank or jointly, and no increase in wrong
effects. A cheaper win over the starting policy must also
save at least 20% of average render cost. It does not
establish preservation against the improved 96-render method.
For each contrast check whether the paired interval for
game minus forecast lies strictly within five points of zero.
Use the original ridge prediction for steps 1 to 3 and the
already frozen direct prediction for steps 4 and 5 on the
first photo bank and matched drawings. This measures the
end-to-end change under the locked choices. It is not an
estimate on new types of edit.

## Can an old game result correct a cheap estimate of a new gain?

We have seen the two locked [sets of forecasts](results/combined-plan.csv)
and their prices. No final game fit on these 1,000 requests
has been run. The preceding forecasts and decisions stay
in place. This extra forecast uses the archives and costs
no new training. Its aim is to answer whether we could have
estimated the full change using past errors.

Estimate the gain in **joint passes at raw 1×**. For each
policy add the old mean game minus fast discrepancy to its
new fast pass rate. Take differences on the percentage-point
scale without clipping or rounding either adjusted mean.
Equivalently, start from the old game change and add the
change in the fast contrast since then. This estimates
a difference in rates. It does not predict which individual
requests will succeed.

- For Original, Wider and Agreement, match the 240 original
  requests from the 0.20.1 replay. Include the later 160
  from the same replay on Original and Agreement. Match by
  the full ordered selection. The wider arm was absent on
  those 160. Use the ridge fit on the actual teacher pairs.
- For Full use the 320 Full · 95% cases. For the 12-pair
  and 16-pair candidates use the same 320 four-grade cases
  on an earlier 24-start collection. The latter two changes
  in collection, and the use of shrinkage, have never been
  measured on this panel. Both use their own new fast scores.
  Use direct application for all three adaptive policies.
- For every old request measure the archived trained map
  and its cheap counterpart on the matching drawings and
  the **first** bank of photographic shapes. Include every
  shortfall as a double zero. Use only old exports of the
  0.20.1 game and frozen inputs to build the forecast. The
  game on the new requests uses the **third** bank.
- Compare all old data with a smaller history using the
  first four requests per group of the original 240 and
  the first four per group of 320. This uses 40 requests
  for each of five methods, 200 attempts. Include two
  checks for the larger sample, using only old game rates
  or only the new uncorrected fast rates. Charge historical
  attempts separately from the cost of reading their exports.

Keep the same primary contrast, Full versus Original, and
the five remaining [combined contrasts](#do-the-improvements-still-add-up-on-the-same-1000-requests).
Also report 12 versus Full, 12 versus 16, and 16 versus Full.
For each comparison, resample requests within each of the ten
groups 10,000 times for the error in the forecast. Report
a fixed-history interval and one also resampling each old
experiment independently. Use the same draws across matched
arms, including the two methods borrowing the exact same
history. No multiplying the sample by the number of methods.
Require **both** 95% intervals strictly within ±5 percentage
points to claim that size of effect, conditional on the
banks. Report whether the corrected error beats the error
from the historical rates alone and from the uncorrected
cheap test on the primary change. Neither a corrected rate
nor a five-point interval establishes equivalence for the
two-point price decision.

## Does selection help when every method teaches on adaptive images?

The [original comparison](#do-the-improvements-still-add-up-on-the-same-1000-requests)
bundles changes to collection, demonstration and the estimate.
There is a particular problem with that comparison. When
we replayed old 0.20.1 controls on the first bank of photo
shapes, even perfect examples on the original drawings
worked on only 151 of 200 outline requests and 75 of 200
cyanotypes. Neither a new score nor a larger collection can
be expected to overcome a poor choice of training images.
We saw historical errors and the locked new purchases and
forecasts. None of the new 1,000 game results was available.

For each of the three original 96-render selections, take
the exact 16 pairs that the [combined plan](results/combined-plan.csv)
would have given the game. Keep every shortfall. Convert
the 16 to a single filter using precisely the ridge solver
that supplied their fast scores. Do not correct the strength
or reuse the desired change. Demonstrate the estimated filter
on the same adaptive fields and in the same units as the
finalists. Use the same 0.20.1 game, initialization and 128
updates as before. There are 3,000 new attempts. Keep the
adaptive exact control, the full 96-render estimate, and
the 12 and 16-pair estimates from the same 1,000 requests.
Include a check that reconstructs the 16 training pairs
from RGB pixels instead of products.

**The primary question is whether Agreement beats Original
under the common teaching method.** This tests the ranking
and acquisition changes with the estimator held fixed.
Report Wider versus Original and Agreement versus Wider,
Full versus Original and Agreement, and 12 versus Original.
Measure wins, losses, paired 95% intervals and worst cell
on both banks separately and together. Use the same
99/100 clean requirement, zero wrong controls, five-point
gain and condition limits, no increase in wrong effects and
the same 20% price requirement as the original comparison.
Use only the exact adaptive control for these comparisons.
Show the number of wins on jointly complete requests and
the contribution of changes in coverage. Count all attempts
in the main comparisons. Report the direct application of
the very same filters separately.

**Can the toy predict this version of the game?** Keep the
existing fast forecasts. Use the first-bank ridge and direct
joint decisions recorded before the 1,000 requests were
trained. The game endpoint remains the third-bank joint
result. Require the paired 95% error interval strictly within
±5 points, first on the primary change and separately for the
other five. Also report whether the old two-error approximation
does better, with exactly the published calibration cases.
For individual accuracy give the agreement on request status
and correct direction among the actual changes. Do not credit
an individual predictor on any comparison with fewer than
95% matches on either method or fewer than 80% of the changed
requests called in the correct direction. This extra check
shares all the requests with the original comparison. It
adds a control on how we teach a given selection. It does
not add independent replications.

## Can a reader put both names back on two prints?

The broad hue test could accept both related shades even
when the names are visibly distinguishable. An exact
reference reduces all clear images to two colors, which
can also erase distinctions visible in the original
generator outputs. We have specified the original blind
comparisons. This additional diagnostic uses the same
eight requests, four pairs, with no new renders or fits.
No new shade measurements or votes were available when we
specified it.

Give a different set of three AI readers two images and
the two names for a pair. Ask them to assign the first
name to the left or right image, using the other name
for contrast. Allow a tie if the distinction is too
small to judge and unreadable for a bad image. Do not
show OFF, a numerical target or the source of the image.
Use randomized order and independent balanced swaps of
the images and names. Keep the two members of each pair
on the same subject. Reuse the same noise seed for the
two original generations.

| What the reader sees | Subjects per pair | Which subjects |
| --- | ---: | --- |
| The generated reference images | 16 | Last 16 of 32, no grading |
| The two exact reference maps | 12 | First 12 of the third bank |
| Direct estimates of the two specific shades | 12 | Same 12 |
| The first game fits for the two specific shades | 12 | Same 12 |

Keep all 208 comparisons. If either map is unavailable,
record missing. If the displayed pixels are identical,
count a tie. Call a match with at least two correct
assignments. A majority in the other direction is a
reversal. Everything else is a tie. Report each stage
and each pair separately, including missing and ties in
the denominator. Compare the three map stages on the same
subjects as paired decisions. Compare those to the
generator only descriptively, since the subjects differ.
The direct and game views may be visually similar even
if the numerical test separates them. This measures
apparent differences to these readers. It is not a test
of human preference or a promotion rule.

## Do weak filter coefficients explain the remaining errors?

On the completed minimum-start comparison, 14 of the 15
misses on ordinary edits had usable estimates that failed
after training. A review of the outputs suggested checking
spill from minor features. We explored deleting whole rows
of the 13 by 3 coefficient matrix on the 320 old menus and
then 1,280 more **development** requests. These are ordinary
edits with seeds 2010000 + 1000 times the cell index plus
0 through 127. We saw the development results before
specifying the next test. No outcomes from the pending
1,000-request price test informed this choice.

We tried combinations of counts, changes in strength, soft
and hard cutoffs, a check for inconsistent coefficients
and restoring the length after pruning. The original
suggestion, removing rows below 15% of the largest, was
too weak. On the final sweep use the same four-grade rule
and median of up to six examples. Skip the previous
shrinkage. Set length from the 87.5th percentile across
all eligible examples, with the usual limits. Ask for
95% strength. After estimating this map, zero rows with
RGB norm strictly below half the maximum row norm. Keep
ties. Restore its length on the purchased inputs up to
a multiplier between 0.8 and 1.2. No use of the hidden
target is allowed for choosing rows, amount or teaching
examples.

On the 1,280, eight pairs at this cutoff were the cheapest
of 6, 8, 10 and 12 to beat the previous 12-pair estimate
on both fast measures. We chose one half for simplicity.
A cutoff of 0.55 produced one more predicted pass at eight.
Replay the comparison of these ten cutoffs on the same
development requests. Include the other counts even though
they were not chosen.

### New price and controls

Use 1,000 fresh requests with 100 per cell in the original
order. Seeds are 2110000 + 1000 times the cell index plus
0 through 99. Freeze receipts, estimated filters, training
inputs and predictions before any new fits. Keep the same
release 0.20.1, adaptive fields, units, seeds, 128 steps,
16 demonstrations and first-try raw 1× score on drawings
and the third photo bank. Count short purchases as failures.

- The primary comparison is **eight pruned vs the previous
  twelve**. Require at least 25% fewer renders and at most
  four targeted questions per request. Require zero wrong
  effects in both methods, at least 99 of 100 exact controls
  in every cell and zero wrong controls. Require the paired
  95% lower bound above −2 points on drawings, photos and
  their intersection, with no cell losing over five points
  on any of the three. Use 10,000 paired bootstrap resamples
  within cells. Report total grades separately.
- Test **six** pruned against the same twelve with a 40%
  price cut, only crediting this second saving if the primary
  comparison succeeds. Test against eight pruned as well,
  requiring 20% savings. Identify whether keeping twelve
  and changing the estimator improves the previous twelve.
- At eight, compare pruning with the identical unpruned map
  before teaching, keeping even the new percentile and
  strength unchanged. For an improvement use the existing
  five-point rule, a positive lower bound, the same clean,
  wrong and individual cell controls. Report how many
  failures involved spill, inadequate strength or both.
  Also report a stricter 10% spill limit as a diagnostic.
- Remove targeted grades at eight, breaking the group tie
  by subject match and size as before. To recommend skipping
  the questions require both the primary saving and the
  same quality preservation test against graded eight.
  Use the same game output when both versions have the
  same seed, supplied filter, input fields, scale and
  training tensors. Check exact equality before reusing
  anything. Keep both observations and account for all
  additional fits actually needed.
- Score the supplied maps separately. Compare all changes
  on the joint game outcome with the two earlier forecasts
  from the first photo bank. Require a whole paired
  95% error interval strictly inside ±5 points on each
  contrast for quantitative agreement. These comparisons
  are conditional on the chosen task family and pilots.

### Is it safe to forget the coordinate system?

Deleting coefficients assumes that the features themselves
mean something. At eight also rotate the **feature** axes
before deleting rows, undo the rotation and restore the
length in the original coordinates. Use the orthogonal
factor from QR of a 13 by 13 normal matrix with seed 42.
Without deletion this is the same map to roundoff. Compare
with plain and pruned **direct** application on the new test,
including applying the rule to an exact estimate. This is a
check on the scope of the estimator. It does not enter
selection, training or the price test.

## If the ink and paper are clear, do we need any new pictures?

The specific 16-image estimate on turquoise and sky blue
fell short with two clear examples each. All eight requests
had 16 measurable images without that grade. We know these
counts. We have not seen the independent reference results,
the new trained results or the preferences. Leave every
comparison in the named-shade experiment intact.

Test a different kind of teacher. An author specifies **two
colors** per name. These are manual interpretations of the
words, frozen here, without fitting colors to the pictures.
The effort of specifying a palette matters even though it
requires no image generation.

| Request | Ink RGB | Paper RGB |
| --- | --- | --- |
| Rust | #983B24 | #FAF1DC |
| Gold | #D4971A | #FAF1DC |
| Chocolate | #482516 | #F6E9D1 |
| Peach | #EFA580 | #FFFFFF |
| Cobalt | #123EA6 | #FFFFFF |
| Turquoise | #007E7E | #FFFFFF |
| Midnight | #102043 | #DDECF9 |
| Sky | #7FC3E8 | #FFFFFF |

Use display RGB divided by 255. Let Y be brightness with
weights 0.299, 0.587 and 0.114. If the ink exceeds brightness
0.35, multiply its three channels by the same factor to reach
0.35. Otherwise leave it alone. This protects some contrast
with white or pale paper even for a light pigment. At full
strength apply (1 − Y) ink + Y paper. At intermediate
strength interpolate from the unchanged input.

Train on sixteen balanced charts exactly as for the eight
named estimates. Use identical seed per name. Compare trained
results on the two 64-photo sets with the specified change at
raw and displayed 1×. Also check OFF and half strength.
Count a successful transfer only if both full-strength banks
meet the 52/64 rule and 8/16 in every group. Report numerical
fidelity to these **chosen colors** separately from fidelity
to a generator's interpretation. Only the latter can answer
how closely the system reproduced the generator.

For another blind test take the **next twelve** photos
of the third bank, positions 12 through 23 starting from zero.
Use three AI readers separate from both named-shade reviews.
Compare the trained swatches with the trained version using
all 16 generated images, the existing trained preset and
direct application of the same swatches. Show unchanged
and the two alternatives in independent balanced order per
reader, pair and request. Use the same preference choices
and majority as for specific vs crossed. Score all 96 per
comparison with ties, neither and missing in the denominator.

For a preference over training from generated pairs require
more than half of all 96 preferences for the swatches,
at least six of eight shades with more wins than losses
and no shade with more than two excess losses. Test this
rule separately against the preset. Direct application is
a diagnostic. Report both outcomes and per-shade counts
regardless. These are fixed, hand-interpreted color requests
and model readers. Do not extrapolate to a new concept,
an open-ended prompt, a native generative slider or people.

### Brightness check before the first swatch fit

The original chart builder requires the requested output
of each patch to have the same brightness as its input.
The two-endpoint maps above can change brightness. A check
before training found that subtracting the brightness change
from the chart center suffices for six requests. At full
chroma, gold and turquoise would require inputs outside
the display range.

Keep the original eight patches, two input brightness
levels, color variation of 0.15, layout, initialization
and 192 updates. To build the **inputs only**, center each
brightness level on the output hue at the input brightness.
Use the first of full, half and zero chroma for the center
that keeps all input colors in range. Record which was used.
Apply the original ink and paper map to those inputs to
make the **targets**, with no change of color or strength.
Leave all generator-derived methods alone. These charts
cannot be bit-identical to the previous chart construction
for a change in brightness. Evaluate the result against the
original specified change on both banks.

## Are extra votes useful when the estimated location can be taught?

In the [first test of extra votes](results/dispute.json)
the fixed teaching method failed even with exact targets.
Only six requests had any chance of working. We have since
measured two 160-request sets on which the adaptive game
learned the exact controls. At the original 24-start price
and five-question limit it passed 155, then 147, with
zero, then three, wrong-location passes.

Use all 320 of those **previously scored** requests. This
is a follow-up conditional on these examples. Keep the
24-start rule in both. Use the paid arm of the recovery
study and the later arm of the minimum-start study. Keep
the same third photographic bank, raw 1× and both groups
of the old selection. Earlier adaptive outcomes are known.
Before measuring the alternative group, lock its targets,
fields, units and initialization. Train at most one new
0.20.1 game per request to get the alternative result.
The two possible groups can use different teaching textures,
as required by the previously chosen adaptive method.
Use the same training seed. If no group split was possible,
reuse the earlier decision for all paths and charge no
questions. Keep any short collection in the denominator.

Apply the existing five and nine question rules as written.
Give each distinct answer pattern its probability under
the [original reader assumptions](#should-we-buy-more-votes-if-the-first-three-disagree).
Require the same decision criteria for 90% independent
accuracy. The old exact gate is at least 38 in 40 in every
cell and no wrong answer. Charge full review one question
per paid eligible edit. Use the same 10,000 paired bootstrap
draws within each of the eight cells and report whole-policy
averages. Check the actual simulated answers as well as
these expectations. Show the result for using each estimate
directly and whether it predicts this *difference* to within
the previous ±5 point interval. This tests an approximation
on already used data, with the reader model held fixed.
Report what happens with three persistent readers and one
persistent reader separately. A favorable vote calculation
does not justify assuming independence in practice.

## Can 17 grays calibrate a print whose colors are known?

The original ink and paper test passed four of eight requests.
Three fits were too weak. Chocolate had too much change in
other directions. In development on those eight, we tried
fitting one scalar by least squares on neutral grays and on
grids with a range of colors. Limiting the adjustment on
17 evenly spaced grays to ±15% gave eight joint passes
*before display conversion*. We selected the cap with the
answers in view. The original estimates and blind inspection
will stay unchanged.

### New colors and two ways to teach them

Use 16 fixed hues at k/16 of a turn in HSV, starting at
red, each with saturation 0.72. Use value 0.49 at even
indices and 0.80 at odd indices. The first eight have
warm paper #F7EFE3, the last eight white paper #FFFFFF.
Round to the nearest RGB byte per channel. Apply the same
ink brightness cap and the same input chart construction
as in the eight manually chosen inks. Keep the two 64-photo
banks. These are new requested colors and initializations
on familiar test subjects. They need no generator renders.
Before inspecting results, freeze both initializations and
teaching inputs. Fit three seeds per palette, 2230000 plus
ten times k plus 0, 1 and 2. Keep 0.20.0, 16 fields and
the 192-update budget.

- Start with the original balanced charts. For each trained
  map, calculate its RGB changes and the specified changes
  on 17 gray inputs from black to white inclusive. Divide
  their dot product by the squared length of the trained
  changes. Clip the scalar to [0.85, 1.15]. Use 1 for a
  zero length. The primary test compares this **calibrated**
  map with the identical fit before adjustment. Keep both.
  Use no evaluation photographs to choose the scalar.
- As a separate way to change the game itself, scale both
  the training inputs and their changes by a common factor.
  Set the largest singular value of a chart of RGB changes
  to 9.6, the length along a balanced chroma axis in the
  old chart. All 16 charts use the same patches. Clip this
  factor to [0.25, 4]. Compare the uncalibrated first fit
  with the original, and also report the calibration result
  on this new fit. Keep the output coordinates unchanged.
- Count a working fit when it matches the specified curve
  on both banks, in raw RGB and on display, at the assigned
  strength. Each bank needs at least 52/64 and 8/16 per
  group. For an improvement require at least 25 percentage
  points more successes across the 48 paired fits, a positive
  95% lower bound, and at least three more palettes passing
  on all three seeds. Report every win and loss, each
  seed separately, and direct application of the requested
  curve. This curve remains the simpler option whenever a
  learned adapter is unnecessary.
- As a diagnostic, treat the 17 raw gray changes together
  as a single RGB image. Score its direction and strength
  with the same 15% and ±25% tolerances. Measure its error
  in predicting the three gains above. Require the whole
  95% interval on the paired discrepancy strictly inside
  ±5 percentage points to count the forecast as close.
  This replaces evaluation only. It still needs each fit.
  Use 10,000 paired bootstrap draws of palettes with their
  three seeds kept together throughout. The intervals are
  descriptive for these fixed color choices.

## Can the first four edits tell us when to stop?

A policy that buys more pairs only on weak requests
could do better than a fixed target at the same total
price. We have the planned receipts and forecasts for
six, eight and twelve pairs on the [pruning
panel](results/sparse-plan.csv). Their game outcomes
are still unknown. We saw the aggregate predictions and
prices before posing this question. We used the earlier
1,280 development draws, with no access to the pruning
panel's game weights or the third photo bank, to design
the stopping rule. This will be a further comparison on
the same 1,000 draws. Keep the original decisions intact.

We explored group size, support, agreement, subject
match, intensity and several measures of strength. The
strength of the best early change was more informative
than agreement alone. On the same development draws we
tried thresholds on the mean, maximum, upper quantile and
mean of the largest two lengths, and combinations. We
looked at totals and losses per cell for the two cheap
scores. The reported development comparison reproduces
the fixed counts and the chosen thresholds. It is an
exploratory result.

### When to spend more

Use the same acquisition order, neutral and proposal
costs, eligibility checks, grouping, targeted questions
and sparse estimator. Stop before asking any targeted
questions. Fit a ridge map to each eligible pair and
measure each map's RGB change on the same set of all
eligible subjects bought so far. Use the square root of
the mean of the squared image lengths. These numbers
depend on the scale and size of our images.

1. At four eligible pairs stop if the **maximum** length
   is at least 15.
2. Otherwise at six stop if the **mean** is at least 11.
3. Otherwise at eight stop if the **mean** is at least 10.
4. Otherwise aim for twelve. A short purchase at any
   stage is a failure. Never exceed the 96-render cap.
   Never pay twice for a neutral or edit. Use at most
   four targeted questions after deciding when to stop.

On the 1,280 this stopped at four on 668, at six on 403,
at eight on 180 and at twelve on 29. The two fast scores
were 1,263 and 1,258, versus 1,262 and 1,256 at eight.
It cost 19,280 renders against 28,616 and 3,375 targeted
grades against 3,303. Keep these thresholds fixed.

### Same price, different allocation

Add only the missing 1,000 **four-pair** attempts.
Train the same 16 demonstrations with 0.20.1. For each
request, link the selected outcome to its fixed-count
counterpart before inspecting any of the game results.
Verify the full RGB callbacks, showing that the same
questions, paid subjects, proposals, targets and teaching
inputs suffice. Use each candidate's own purchases,
including failures and all paid grades, regardless of
which other attempts the experiment also trains.

- The primary comparison is against **eight pruned**
  with at least 25% fewer renders. Require the same
  preservation rules as in the eight-pair test on both
  banks and their intersection, including the exact
  controls and zero wrong effects. Separately check
  at least 50% savings over the previous twelve and
  at least 8% savings over six pruned, applying the
  same quality rules. Count every short purchase as a
  failure. Report grade costs separately. Report direct
  application separately too.
- Could we get the same return without seeing the first
  purchases? Compare with the highest mean joint success
  attainable at that render price by mixing whole fixed
  policies at four, six, eight and twelve, including
  their pure strategies. Use the new sparse estimator for
  all four. Use one common set of mixture fractions for
  all conditions and effects. Allow even the best choice
  made with the answers in hand. This is a retrospective
  comparison under a mean render budget, with no credit
  for unused price. Charge targeted grades separately.
  Compare with six on its own as well. For the matched
  price comparison require a positive lower bound on
  the trained gain, the same exact controls, zero wrong
  effects in the proposed rule and at most four grades.
  Keep the expected grade count of the best mixture
  visible. A gain here need not justify extra grades.
- Use 10,000 paired resamples within the ten cells.
  Recompute price, the best mixture and the difference
  in every resample. Report game minus forecast errors
  for the changes against eight, six, the previous twelve
  and the best mixture, checking the same ±5 point
  interval. The two inexpensive forecasts are from the
  first photographic bank, once with the map directly
  and once with the two earlier errors. Allow each its
  own best mixture.

## Can the ink examples teach a spatial change?

The [ink comparison](results/ink.json) ended at acquisition.
At equal cost, trying more subjects improved useful selected
pairs only from 25 to 26 out of 32 and tied on the second
collection. Both policies chose the same 16 subjects per
collection. They differ on six positive choices in the first
collection and four in the second. The earlier print filter
cannot draw lines. Here we allow a small spatial filter with
13 inputs per pixel and three additive RGB outputs. The goal
is to see whether using those positives improves finished
outputs over both a direct fit to the pixels and a good
hand-designed line filter.

**Scope.** Reuse the original AI selector's
[choices](results/ink-choices.csv), SD-Turbo renders, two
collections and prompt schedules. Never use the three
evaluation votes to construct a filter. Their earlier
aggregate results and the selector choices are known.
The earlier request is dark pen outlines with optional
hatching on light paper. Removing color alone is insufficient.
No new renders. The spatial filter is a separate readout on
the decoder output. This experiment does not train or update
the diffusion model.

### Cheap development first

Develop on the **first** collection using the 32 by 2
schedule. Freeze all candidates before asking for visual
scores. Use 24 neutral calibration photographs, the same
images used to check print strength earlier. Test the cheap
ridge fit on native-resolution features. Keep a tone-only
transfer, exact grayscale, unchanged output, direct paired
regression and an authored line filter as controls. Include
a transfer with the same method and training data but with
the positives replaced by the corresponding neutral images.
This checks whether positive teachers add anything to the
built-in spatial features.

For spatial candidates, local contrast gives each pixel
a rank from the most likely stroke to the most likely
background. Derive an RGB curve from brightness quantiles
of the **positive** examples and transfer the curve to
these ranks. Try thinner and broader features, light
versus typical prints and estimating ink coverage directly.
The spatial prior is a substantial assumption. It can
produce outlines without learning where to put them from
the teacher. The transfer uses the distribution of the
chosen positives. Permuting the positives within a
collection should leave the curve unchanged.

Choose using two separate blinded AI readers. For each
display ask for ink quality, same subject and shot, and
intact output. A useful vote requires clear dark strokes
forming recognizable contours, preserved subject and
framing, and no visible breakdown. Count unknowns as
misses. Give no credit to a posterized photograph, edge
halos, texture noise alone, a frame around a photo or
an empty white image. Maximize the smaller of the two
useful counts. Break ties by total useful votes, then
fewer failed preservation checks, then fixed candidate order.
Choose the best teacher transfer and the best authored line
prior separately. Training and evaluation of the finalists
will be separate from this search.

### What will count on new subjects?

Use the **second** collection for the main test. Keep both
96-render schedules. The original selector saw 64 positive
proposals in the wider plan and 72 in the balanced one.
Each fit uses 16 complete training fields of 64 by 64, with
features calculated at the native resolution *before*
sampling, and the same seed and released 0.20.1 recipe.
Compare one fit at 1× on 64 new subjects, the earlier
third photo bank. No assessment of ink on these photos
has been used for development. The development and test
collections and photos are disjoint. Only one new drawing
style and one new training set are represented.

- Blind three AI sessions separate from the two development
  readers to the methods. Require two complete useful votes
  on the same image. Keep failures, missing fits, unreadable
  cases and unchanged controls in the denominators.
  Include every photo, organized into the original four
  groups of sixteen. Report each reader, agreement,
  the majority and any requests that needed no new vote
  because they had exactly identical pixels.
- To claim a useful **trained** output require at least
  **52 of 64** and at least **8 of each 16**. Require
  exact OFF. Stop short of an absolute success claim
  if more than two unchanged or more than two grayscale
  controls pass.
- The first test is whether the wider selection with our
  learned transfer improves on learning the same pairs
  directly. Require at least 8 net additional useful
  outputs, a positive 95% lower bound and no group losing
  more than two. Require the absolute success test too.
- Separately test whether the chosen positives add value.
  Apply the same thresholds against **both** the direct
  authored prior and a game trained on that prior, and
  against a game using neutral examples in place of the
  positives. Keep each comparison visible. A good result
  on an authored contour filter is useful, even if the
  positive examples add nothing.
- Also compare the 32 by 2 and 24 by 3 policies and
  the first scheduled positive on the same selected
  subjects in the wider plan. These comparisons test
  selected training sets with the same estimated style
  construction. Apply the same thresholds for a gain.
  No claim that a test of one new training set estimates
  how often new collections would be better.
- Before the full fits, predict the transfer gain over
  direct paired training with cheap ridge fits. Compare
  **blinded visual outcomes** of both cheap outputs
  with the same contrast after training. Use paired
  10,000-resample intervals over subjects within the
  four groups. Require the entire 95% interval for
  game minus predicted gain inside ±5 percentage points.
  This is a test of predicting the gain on one style.
  It is separate from numerical agreement between fits.
- These are AI checks on synthetic images. Even unanimous
  votes do not establish human preference. Record all
  variants and failed controls. Do not select a new
  recipe on the 64 and count that as confirmation.

## Can one comparison replace the location questions?

In the [two adaptive panels](#are-extra-votes-useful-when-the-estimated-location-can-be-taught),
both location groups have an estimated edit before any
targeted question is asked. That gives us something we
can show the reader. Compare the two estimates **on
the same drawing**. Make a single choice before training.
This replaces the simulated answers about individual
proposals with judgments of two proposed changes.

This is a follow-up on the same 320 requests. The original
five-question results are known, including three wrong
locations. We have seen the saved decision traces. All 320
requests split into two groups. The alternative game fits
were already running when we specified this comparison.
Preserve all thresholds, paid renders, selection of 16,
two estimates, teaching method and seeds from that study.
Use the existing first fits for both branches. Count only
one training run per method in use, with both needed to
reconstruct the paths here.

1. Make one neutral from the drawing generator's first
   split, with frame and index drawn independently of the
   request. Show its two direct edits at raw 1× in random
   order. Clip and round the display to RGB and enlarge
   threefold by nearest neighbor. No test subjects, correct
   filter, strengths, simulated votes, scores or outputs
   of training enter these choices. Verify the unordered
   pair of filters against the two studies by digest.
2. Use three AI sessions in independent random orders with
   fresh left and right assignments. Each sees the neutral,
   both edits and a description. Choose the intended
   location. Count a tie or unreadable response as a
   failure on both banks. **A is primary**, B and C
   separate replications. Also show majority decisions
   requiring two votes for the same side. Never select the
   best reader. They use the same model family.
3. Include four clean comparisons and four identical pairs
   per request type outside the price test. The clean
   comparisons show the two exact edits. The identical
   panels show the same exact edit twice. Require at
   least 15 of 16 correct on each type of control per
   single reader, including ties on the identical pairs.
4. For the single-reader rule charge two displayed edits
   per question against one per individual simulated
   question. Require at least 40% fewer displayed edits
   than the actual five-question policy. This measures
   inspections. We do not assume a side-by-side comparison
   takes the same time as one yes or no. Count review
   controls separately. For the majority charge all
   six displayed edits, without early stopping.
5. Score unrounded 1× as before. Require at least 38
   exact controls per cell of 40 with no wrong location.
   Require **zero** wrong locations from the proposed
   method. Compare with the actual five-question outcomes
   using all eight cells. Require lower bounds strictly
   above −2 percentage points with no cell losing over
   five points, for the drawings, photo shapes and joint
   result. Use the previous 10,000 paired resamples. Test
   the rule on game fits and direct maps separately.
   Compare direct and trained joint gains with the usual
   ±5 point requirement on the whole paired interval.
   Give the hindsight joint ceiling over the two choices.

This contrasts two workflows. It changes who answers the
question and what is shown. It cannot isolate the effect
of the display alone. Bounds describe variation across
menus for these readings, conditional on the tasks.
The test asks about four unambiguous locations in a closed
pair. A collection offering neither location or requiring
a new kind of edit could behave quite differently.

## What if we improve the 16-pair reference too?

The [factorial check](results/shrink.json) gave 980
joint game successes out of 1,000 with shrinkage at 16.
The 12-pair result against that stronger reference
missed the preservation bound. This changes what we need
to compare before recommending a cheaper policy.

Reuse the 1,000 [sparse requests](results/sparse-plan.csv).
The cheap forecasts for that experiment and the adaptive
rule are known. Fitting the additional four-pair arm
has started. We have not inspected its weights or scored
any game outcomes from this panel. The seven-arm game
fits have not begun. Leave the earlier hypotheses as
written. This is a follow-up check against a higher price.

Add two arms with 16 eligible pairs. **Shrunk** keeps the
existing 75th percentile, shrinkage and 95% strength from
the earlier test. **Pruned** uses the same half-maximum
row cutoff, restoration, 87.5th percentile and strength
as the new eight. Require the same purchased pairs,
direction examples and questions between the two new
arms and a matching purchase prefix with the first 12.
Use the same training and scoring methods, game seed
and adaptive design algorithm as the smaller budgets.
Recheck purchases against the RGB callbacks. Record
both direct and two-error predictions before fitting.

1. Repeat the comparison of 12 with 16, both with
   shrinkage. Require at least 20% fewer paid renders.
   Report it separately from the first draw. Give the
   joint difference with both panels pooled at equal
   weight by resampling inside each cell of each panel.
   The pooled result is descriptive because the first
   test motivated this question.
2. Test whether **eight pruned** can replace **both**
   improved policies at 16 with at least 45% fewer
   renders. Each comparison has to pass. Also check 12
   pruned against both with a 20% saving. Compare the
   adaptive four-to-twelve rule against both with a
   60% saving, requiring eight to qualify before
   crediting the adaptive result. Give results for six
   against both at 55% savings as an additional diagnostic.
   Compare the two expensive plans to each other at
   equal render count without a preservation claim.
3. Use the same price limits on every test. Up to four
   targeted questions, at least 99 exact successes in
   each of the ten cells, no wrong effects from the
   exact control or either side. Require the 95% paired
   lower bound strictly above −2 points on each bank
   and jointly and no loss of over five points in any
   cell on any of these measures. Use the same 10,000
   bootstrap draws and also check the discrete bootstrap
   quantiles by convolution. Keep the simulation primary.
   Report successes and comparisons for direct use and
   the game separately, including short purchases.
   For each difference check whether direct and the
   two-error prediction track the game to within the
   earlier ±5 points over the whole paired interval.

A favorable result would apply to one simulated family,
with the same feature axes and the same test photos.
A more expensive comparison changes neither the limits
of the benchmark nor the cost of discovering the rule.

## Can two cheap checks predict a large training gain?

The [earlier comparison](RECOVERY.md#how-many-requests-changed)
had a large effect that the direct map alone could never
predict. Both sides used the same map. The two-seed
estimates also missed the five-point forecast requirement.
The previous experiments suggest an alternative. If the
trainer almost never learns an exact outline on the
fixed images, a good estimate alone is poor evidence
that the trained outline will work.

**Forecast.** Check the supplied estimate on the drawing
bank for the request and the **first** bank of photo
shapes. Then ask how often training on the exact target
works on those same two banks. Use the original two
calibration seeds for each edit and teaching method.
Return the product. A direct failure predicts zero. A
direct success predicts 0, ½ or 1 according to the two
clean fits. This is a heuristic. An exact failure need
not mean an approximate target will fail, and the two
tests can miss correlated errors. Do not use the requested
answer for collection, fitting the purchased filter,
designing its examples or setting its strength.

**Evaluation.** Apply it to the two eight-pair policies,
with and without targeted judgments, on the 1,000 sparse
requests. Their direct and two-error predictions are
already available. We saw the gains on earlier panels and
checked that the two exact calibrations for each teaching
method distinguished the edits on one example. Neither
of these eight-pair policies has been trained on the new
requests yet. Do not change the collector or the training
method from the price comparison. The two additional
arms must use the same purchased edits, estimate, 95%
strength and game seed as those policies but demonstrate
on the original 16 fixed textures in original units.
Each new fit uses the same 128 updates, 0.20.1 and
Unified v22 as the adaptive fit. When two inputs are
identical, share the fit only after checking the lesson,
actual training tensors, seed and configuration.

Freeze all forecasts before the new fits. Give direct
alone, the clean fraction alone and the earlier two-error
method the same tests. For the two-error method apply
each observed error to the estimate with the same 95%
scaling as in the price study. Score the games using the
third photo bank and the original drawing bank for each
request, first attempts at raw 1×. Retain every short
purchase and count wrong effects. Report the joint count
and the 95% paired interval for each gain.

| Change | Earlier policy | Candidate |
| --- | --- | --- |
| Teaching | Graded, fixed | Graded, adaptive |
| Asking | Ungraded, adaptive | Graded, adaptive |
| Both | Ungraded, fixed | Graded, adaptive |

Credit a quantitative forecast only if **all three**
changes gain at least five points in the game, the
predicted signs agree, and the whole paired 95% interval
for game minus forecast stays strictly inside ±5 points
on each. Keep forecasts and calibrations fixed. Use
10,000 paired resamples inside each of the ten cells.
Show the two remaining simple changes and the interaction
as diagnostics. Report errors on the individual arms
and by edit. A good average alone does not imply correct
calls on individual cases. Keep separate the question of
whether a location or ranking should be bought.

As a stress test, predict the gain for Agreement over
Original on the [retaught purchases](results/retaught-plan.csv).
It is a different estimator, with proposals of much more
variable quality. Their predictions are known but the
retaught games have not begun. Count all short collections
as failures in the joint prediction. The stress test has
the same sign and interval requirement, reported separately.

**Cost.** Rerun the eight exact calibrations and the
two policies' forecasts on one CPU host. Charge the toy
for drawing the requests, reconstructing estimates,
evaluating both teaching methods and the eight calibration
games, including process startup. Require at least a
fivefold saving against even the fixed games alone on
that host, after exact reuse. Record the cost of exploratory
work separately. This prices a new comparison of the
chosen methods. The original grid search, photo generation,
generating the third-bank scores and the additional stress
test are outside the speed comparison. No estimate of a
trained Anima effect follows from this test.

## Can a small color correction rescue sepia?

On the eight new sepia collections the first games using
the median passed on 3/8, as did the middle-half mean.
In all five misses the median positive estimate kept more
blue in the light tones than the reference. All 16 exact
controls passed across the two tints.

We treated those results as **development**. On the
previous six and these eight sepia collections we tried
amplifying the blue component of chroma in the lighter
band or both bands, by factors 1 through 1.25 in steps
of 0.05. We tried the four summaries from the price
search at 32, 24, 16, 12 and 8 renders, with 16 random
orders when using fewer than 32. We saw the continuous
results on **all three** photo banks. With 32 renders,
trimming the outer tenths and multiplying the blue
departure from gray by 1.05 in both bands passed on
both final banks for all 14. Among the candidates that
passed all 14 this gave the most passing images on the
first bank. We want to know whether this helps on new
teachers. This is deliberately tuned to one established
reference on familiar test images. It cannot establish
that the same correction helps an unfamiliar color,
a new photo distribution or an arbitrary request.

### Sixteen fresh sepia collections

Freeze the new captions, program and correction before
rendering. Use 512 new descriptions and diffusion seeds
2310000 through 2310511 in order. In each set of 32
rotate through still life, animal, landscape and built
environment, with each group supplying eight. Use the
same one-step 384 px SD-Turbo, suffix, broad print grade,
brightness bands and minimum of three readable examples
per band. Every call counts. No neutral or second attempt.
All variants on a collection use the exact same pixels or
the first 24 of them with no skipping.

Cross **median vs dropping the outer tenths** with **no
correction vs correcting the blue component** on all 32.
For each band, grade and aggregate as in the earlier
price search, center the three-channel estimate to
zero luminance, multiply the blue component by 1.05
if specified and remove any resulting luminance
shift. Use the original affine interpolation. At 24
compare the median with no correction and the trimmed
mean with correction. Include a seventh fit given the
exact target. No method except that control may use
the target at inference. Measure the estimate directly
as well as training on balanced charts at the locked
0.15 level, with the same 192 steps, learning rate
0.005, 0.20.0 and first seed 2320000 + collection index
for every variant in a collection. Freeze predictions
and all inputs before fitting.

The outcome is a successful first fit at 1× on **both**
displayed sets of 64. The 52/64 and 8/16 minimums and
wrong-print checks are unchanged. Keep all 16 collections,
including missing estimates. Require every exact fit to
pass on both sets and the exact dose checks to work
only at 1×. Require no wrong print from either side of
a qualifying comparison. No selection of a later seed
or change of strength after training.

1. Compare trimming plus correction with the uncorrected
   median at 32. Require at least 12/16 successes, at
   least four net improvements and a one-sided exact
   paired sign probability at most 0.05 on changed outcomes.
   Show counts gained and lost and paired 95% intervals.
   Report the two single changes, both conditional changes
   and the comparison at 24 as diagnostics.
2. Only if the main test passes, ask whether 24 with
   both changes beats the original median at 32 by the
   same rules while using 25% fewer images. Also report
   direct results. Give the upper 95% bound on the risk
   of a loss moving from corrected 32 to corrected 24.
   Sixteen requests cannot certify small losses.

For each arm predict with the first 64 photographs and
the unrounded rule, without any new training, as in the
previous price study. On a qualifying improvement require
the right direction, a difference within one success
of the measured gain, and correct pass or fail on at
least 15 of 16 collections on each side to call it a
useful screen. This small study cannot certify accuracy
to five percentage points. As a diagnostic, compare the
continuous estimate on the two evaluation sets to the
displayed estimate and to the trained result. This last
check has access to those test images. Record separate
costs for rendering, cheap search, predictions, fitting
and evaluation. Do not count reusing a successful earlier
print as a new trial.

## Resolve the update count for the named shades

The [original plan](#four-ways-to-obtain-a-filter)
says both **128 updates** and to keep the earlier chart
game. Those differ. The [earlier game](results/collections-plan.json),
[plan for the purchased examples](results/shade-plan.json)
and [plan for the exact controls](results/shade-controls.json)
all use **192**. We ran 192. We had seen the numerical
results and the name assignments at 192 when we noticed
the discrepancy. The shortage of clear cool reference
examples already rules out a numerical win for either
budget.

Keep the original results. Also run the stated **128**
for all 24 purchased and eight exact trials. Keep the
same inputs, learning rate, first seeds, training release,
charts, test sets, missing data and checks. Set 128 as
the actual training horizon. Keep the preset fixed as
specified. Record paired reader preferences at 128 using
the same 12 photos, alternatives and rating rule, with
fresh randomization. These are separate blinded readings,
so a difference could reflect the readers as well as the
weights. The later name matching and swatch tests are
separate diagnostics on the original 192-step fits. Do
not select the better-looking result across budgets.

## Can a reader identify one print without a second one beside it?

In the [paired name test](results/shade-names.json) all
64 pairs of generated images had the right majority.
The broad automatic grade excluded too many cool examples
to support the original numerical test. The specific
192-update fits won only 14 of 72 available comparisons
against their broad presets by eye. Relative comparisons
can reveal a distinction without showing either alternative
conveys the name on its own.

Here is a harder diagnostic and one attempt to improve
the teachers. Use **one** image at a time, without its
neutral or another shade. Supply four labels from the
same family in random order. Three blind AI readers
independently choose the closest color treatment or
abstain. Keep the eight existing requests. Use subjects
25 through 32 of the third evaluation bank for each
filter, eight pictures per name. These photos have not
been assigned in the earlier shade comparisons. Some
are shared with other studies. The readers may have seen
other subjects or prints from this research. Reuse the
same displayed image with the same set of labels only
once per reader, even if several methods or requests map
to it. Show no other information. Shuffle all cards
and each list of four choices separately per reader.

- Score the broad **preset**. All four names in a family
  give the same print on one subject, so at most one can
  be correct. This is a control on the scoring pipeline.
- Reuse the **specific** 192-update game and the **all**
  game at 16 positive attempts per request. The latter
  ignores the broad grade. Include its direct estimate.
- Use only the **first four** of the same 16 positives
  with no grade. Apply the same channel-wise middle-half
  mean on each brightness band. Require at least three
  observations per band. Keep all 16 charts, the earlier
  seeds and 192 updates. Include this direct estimate too.
  No generator or voter may choose which four to use.
- Compare to the saved **ink and paper** maps and their
  trained versions. These require someone to supply two
  colors and cost zero extra renders.
- As a separate check, use the **last eight** generator
  reference images for each shade. These were in the
  two-choice test. No grade. Their subjects differ from
  the eight used for testing the maps.

The four positives are the only new training input.
Keep the same 0.20.0 game throughout. Freeze exports
and a complete index of the 576 image requests before
rating. An image passes if at least two readers assign
the correct name. Keep all 64 attempts per method in
the denominator. Count missing, unreadable, uncertain
or split outcomes as misses. Report missing displays
separately, as well as results restricted to jointly
available outputs. Random guessing among the four names
is 25% per reader. That is different from the probability
that at least two readers guess correctly.

To count a useful increase from dropping the grade, require
at least 52/64 successes for All after training, at least
four per name, and at least eight more correct assignments
than Specific, including at least two more in each family.
Require a positive lower 95% paired bootstrap bound over
names. Report the analogous result for four positives.
Credit a 75% price reduction from 16 to four only if both
meet the 52 and four-per-name thresholds, the four-positive
version loses no more than two net results, and no name loses
more than two. This is a finite screening rule on eight
names. Give the interval without inferring equivalence.

For the paired changes, show intervals under two resampling
schemes, over names or over subjects, using 10,000 draws of
eight with replacement in each case. Keep the full result
matrix to expose repeated measurements. Ask whether the
direct output forecasts the gain of four versus 16. Credit
an accurate screen here only if the predicted change is
within one result and the majority pass status agrees on
at least 60/64 images for each method. Report both counts
even when no method qualifies.

This is recognition among four alternatives by the readers
available here. A filter can score well and alter a subject,
look unnatural or miss its numerical target. Retain the
original numerical and preference outcomes, including
the failed cool reference checks.

## How many purchases reveal two locations?

The [placement trial](RECOVERY.md#putting-the-same-color-in-the-right-place)
used sixteen eligible examples even when the two groups
were obvious. The weaker vote could still put the edit
in the wrong place. Test a smaller purchase, retaining
the nine-question rule and a separate check for wrong
locations. Also test the [two-part forecast](#can-two-cheap-checks-predict-a-large-training-gain)
on four different changes. Those earlier forecasts have
been recorded. Their new games have yet to be scored.

### Exploration

Use 96 development draws for each of the eight original
location cells with seeds 2480000 + 1000 times the cell
index + 0 through 95. Explore eligible counts six, eight,
ten, twelve and sixteen, stopping for evidence of two
well separated groups, minimum group size and the
strongest coarse signal in the weaker group. Also try
changing the length quantile from 75% to 87.5%, pruning
as in the eight-pair test, projecting out the other group
and reducing strength by 5%. Use the first photo bank.

The strongest simple combination used the higher
quantile, full strength and pruning. With up to nine
answers at sixteen, the cheap test predicted **763/768**
joint successes before training and **762** after adding
the two calibration errors one at a time and averaging.
At eight, with up to seven answers, it gave 719 and 709.
At six, checking again at eight, ten, twelve and sixteen
if needed, the chosen rule gave **762 and 758.5** at
**21.24** renders per request. That exploration truncated
the vote to five answers at six and seven at eight. To
keep the same protection as the more expensive purchase,
use the extension below on the new requests.

### Purchase and vote

Start one subject at a time as in the
[minimum-start test](#can-we-stop-as-soon-as-16-examples-qualify).
Keep failed proposals in the bill. Continue to 32 starts
and allow the original retries when necessary. Require
the same input eligibility. Fit the two groups of RGB
changes on the paid subjects. Rank without the direction
bonus. Use no location answers to check whether to stop.

- Stop at six, eight, ten or twelve if there are at
  least two members in each group, the strongest
  coarse intensity in **each** is at least 0.85 and
  some pair of fitted changes has cosine at most 0.5.
  Otherwise buy sixteen.
- Alternate central examples from the two groups,
  starting with the larger group. A positive vote backs
  that group. A negative backs the other. Stop when one
  leads by three or reaches five. At most nine checks.
  If six or eight examples run out before the decision,
  extend to ten. Recompute the groups, count each earlier
  answer once against its current group, then ask only
  about unseen examples. A short purchase fails. Use the
  original fallback if all responses are indistinguishable.
- Use the componentwise median of up to six strongest
  members in the preferred group. Match its length to
  their 87.5th percentile within the earlier scaling limits.
  [Drop small rows](#do-weak-filter-coefficients-explain-the-remaining-errors)
  and restore the estimated length within the same limits
  as the earlier pruning test. Do not weaken by 5%.

### Matched test

Use 125 fresh draws per cell, seeds 2510000 + 1000 times
the cell index + 0 through 124. No development purchase
enters the test. The four locations are the same as
before. For each the intended version occurs on either
one third or two thirds of proposals. Simulated votes
are independently correct 90% of the time. Record the
full trace of purchases and questions. Verify the
collector on actual arrays with the answers hidden
except during an explicit question.

Use these six arms. Keep the same seed for all 128-step
fits at 0.20.1 on the released game. Apart from Fixed
all use 16 adaptive demonstrations. No decision may
inspect the true map or either scoring bank.

| Arm | What it changes |
| --- | --- |
| Exact | Known answer to check whether training can work |
| Earlier | Sixteen, 75th percentile, no pruning, nine-question rule |
| Sixteen | Sixteen with the new estimator |
| Eight | Start at eight with the new estimator, extend to ten only for a dispute |
| Both | Buy until both groups look strong as above |
| Fixed | Teach the very same estimate as Both on the original fixed images and scale |

The primary comparison is **Both vs Sixteen**, keeping
the improved estimator. Require the same result against
Earlier. Require at least 40% fewer renders, at most
four answers on average and at most nine on any request.
Count all joint successes at 1× on drawings and the third
bank of photo shapes. Retain short purchases and all
failures. Keep 10,000 paired resamples inside the eight
cells. Require the lower 95% bound strictly above −2
percentage points on each bank and jointly, and no loss
over five points in any cell on any of the three tests.
Exact must work on at least 124 of 125 in every cell with
no wrong successes.

For each price comparison also require at most 1% observed
wrong locations in either method and the one-sided 95%
[upper bound](stream_readout.py) on **new** wrong locations
below 1%. Report actual gains and losses separately even
if this passes. A wrong success on either bank counts.
These conditions allow rare errors. Repeat separately
using the direct map. Report Eight as a diagnostic. If
the average price of Both is between Eight and Sixteen,
give the expected joint score of a mixture at the same
mean render bill. The mixture assigns prices independently
of each request. That comparison is descriptive.

Freeze predictions and receipts before fitting. Test
the transfer of the product of two checks on **Both vs
Fixed**. Use the two previous exact calibration seeds
per edit and teaching method. Compare the product with
direct, clean success alone and the two-error forecasts,
all on the first photo bank and the same drawings. Require
an actual gain of at least five points, a positive lower
95% paired bound and the full paired interval on actual
minus predicted gain strictly inside ±5 points. Report
the errors by location and on the price comparisons.
The argument applies to forecasting a teaching change,
including a bad way to teach a perfect estimate. The
reference must be learnable for a price claim. Report
CPU time including repeating the 16 calibration fits.
The test concerns these four exactly expressible edits
and simulated labels. It does not validate a human
review workflow or a generative slider.

## When does an eight-pair request need a second opinion?

This follow-up reuses the [eight-pair study](#do-weak-filter-coefficients-explain-the-remaining-errors).
The purchases, the two possible sets of demonstrations, the
number whose training inputs differ and their aggregate
forecasts are known. No game outcomes on this sample
were inspected before this decision. This is a new
question on the same requests.

### Choose when to ask

We explored indicators on the same 1,280 development
requests as the cutoff sweep. We looked at the difference
in mean subject match, group sizes, strongest and average
intensity, within-group agreement, lengths, separation,
combinations and the first answer. In particular, stopping
after a first top grade changed the preferred group once
without costing a direct success. A round rule using only
match and size plus that stop cost less than one check per
request on average and lost five net direct successes.
Record a final sweep around it. These are exploratory choices.

Use the same eight pairs, features, estimates, pruning
and adaptive teaching. Name the group that wins a tie
A. For a single group take the existing no-question rule.
Otherwise subtract B's mean match from A's. Add one tenth
of the difference in shares of the eight teachers. For
example, a 5-to-3 split adds 0.025. Use this sum as a
measure of confidence.

- **Selective** chooses A without checking at 0.10 or more.
  Otherwise ask about A's highest-intensity example. A grade
  of 2 selects A immediately. For 0 or 1 continue the
  ordinary [four-grade procedure](#can-we-stop-asking-for-grades-earlier),
  counting this first answer exactly once.
- **First** omits only the zero-question shortcut. Keep this
  comparison separate to show what happens without trusting
  the match scores so much.
- **Eight** and **No grades** are the two original controls.
  Both are already planned for the same 1,000 cases.

### What would justify asking less?

Freeze the decisions before opening any of those trained
outcomes. Check the live RGB collector with skipped answers
hidden. For each choice verify that the teaching images and
requested change match a pre-existing plan. Use its actual
first-try outcome at 1×. Keep everything paired by request
and seed, including short purchases and failures.

The primary comparison is Selective vs Eight. Require half
as many targeted questions or fewer in total, at most four
on any request, and no extra purchases. Use the same exact
control, zero wrong effects, lower bounds strictly above
−2 points on both banks and jointly, and worst-cell
loss of at most five points as for the eight-pair study.
Apply separately to the trained and direct versions. Report
First with a 25% saving requirement as a diagnostic.
Compare to assigning questions independently of the
request by mixing Eight with No grades at the same
mean question bill. Recalculate the fraction in each
of 10,000 paired resamples within cells. Report the
interval on the joint difference.

### Can we check the risk before training?

Count the times the decisions change the actual estimate.
With the same deterministic demonstration generator,
trainer, seed and test, any loss in raw binary success
requires a different estimate. For a second check without
training, take 1,000 new draws per cell with seeds
2610000 + 1000 times the cell index + 0 through 999.
Give the empirical worst possible loss and the
[one-sided 95% upper bound](stream_readout.py) on a
change. Check for an upper bound below two points overall
along with the same question savings. Do not count a
change as an observed failure.

Stress just the confidence in subject match by repeating
this decision check with the same purchases and groups
but replacing every match by one minus that match for
both policies. Keep all targeted answers fixed. A reversed
score is a deliberately adverse diagnostic. The bound
concerns differences from the four-grade rule, which
could itself be wrong. It assumes the answers are
unaffected by the order and number of questions.


## When does dropping a weak feature erase the requested edit?

A small RGB coefficient can matter on nearly every pixel.
An example is a faint paper color underneath a bright pair
of trails. A threshold applied only to coefficients can
delete a real part of the request. Can we protect these
parts while keeping the noise reduction on the previous
tasks? This is a test of target construction after collecting
eight pairs. Freeze it before observing the game outcomes
for these purchases.

### Development and decision

Reuse the 1,280 [development draws](#do-weak-filter-coefficients-explain-the-remaining-errors)
and make an additional version of each with a secondary
tint. We tried bounding the total change from deletion,
limiting the amount removed, checking each feature on
the purchased subjects and checking the variation across
examples. Record the last two sweeps and select the round
cutoffs below. The prediction with two errors still uses
the previous training errors for the primary effect
alone. We also started an exploratory check of the first
two development seeds in each cell with perfect teachers,
the unpruned estimate, deletion by coefficient alone and
a rule using only a 10% response guard. This checks
whether training on compound changes looks feasible.
These checks can inform the design. None enter testing.

Keep the full Eight grade procedure. Protect a coefficient
row from deletion if any of these conditions holds.

1. Its RGB length is at least 50% of the largest,
   as before.
2. On the eight subjects, the length of its response
   alone reaches 20% of the length of the whole estimate.
3. That response reaches 10% and the row looks consistent.
   Fit each of the up to six chosen examples separately.
   Divide by the length of the example's response on the
   same eight subjects, with a floor of 10⁻¹⁰. Take the
   coordinatewise median across the normalized filters.
   Require the RGB length of the median absolute deviations
   in the row to be at most a quarter of the RGB length
   of its median, using a floor of 10⁻⁹ on the latter.

Apply the original limited restoration of length after
deletion. No test images, target colors, dose labels,
true filters or extra grades enter this decision. Leave
estimation before deletion and all teaching settings fixed.

### Add a tint to the request

Use the 1,000 draws in the [eight-pair comparison](#do-weak-filter-coefficients-explain-the-remaining-errors).
Reuse their training seeds, neutrals, proposal identities,
failures, coarse scores and targeted answers. We know the
forecast totals for the original requests. This is a
matched modification of them. It measures what happens if
the questions still concern the primary effect. It does
not model how a new prompt would change the generator.

For a request with seed `s` use NumPy's default generator
at `9900000 + s`. Draw three independent uniform numbers
on [0.05, 1] and normalize the triple to unit length.
Use the next draw for a length.

- For trails, add the triple times a length uniform on
  [0.035, 0.095] times the available headroom (one minus
  gray). This gives a light wash over the darker areas.
- For cyanotype, subtract the triple times a length uniform
  on [0.025, 0.085] times gray. This changes the paper color.

In each candidate teacher, include the additional change
times the original dose of the intended primary effect,
times a fresh Gaussian factor with mean 1 and deviation
0.15 clipped to [0.5, 1.5]. This step belongs solely to
the simulator. Recompute the grouping of the measured
changes and ask for grades only on demand. Both the
primary effect and the specified tint enter the answer.
As before, use continuous RGB changes before display.

### Matched score

Use the frozen plain and coefficient-only eight-pair fits
on ordinary requests, plus a fresh protected fit. For
the version including the tint run four arms. Give one
perfect teachers as a control. Use the same paid examples,
grades and group for plain, coefficient-only and protected
targets. In all arms keep the same 16 adaptive demonstrations
per estimate, one run at 128 steps and ParticleGAN 0.20.1.
Check all paid choices from RGB callbacks. Count short
purchases as failures. Record predictions, training inputs
and costs before fitting the new arms.

- Primary. Require **at least five points more joint
  successes** at raw 1× for Protected vs Eight with tint,
  a positive lower 95% paired bound and no cell losing
  over five points on drawings, photographic shapes or both.
  On ordinary requests require preservation against Eight.
- To claim a benefit over leaving every coefficient alone,
  also require preservation against Plain in each panel.
  Apply the same five-point test for a gain over Plain.
  Keep wins and losses regardless of which tests pass.
- Use the same 52 of 64, eight per group, 75–125% dose,
  15% spill, 10,000 stratified paired resamples and strict
  preservation margin above −2 points as in the original
  eight-pair comparison. Require at least 99 perfect-teacher
  successes in each cell of 100 and no successes on the
  other primary edit on either bank for each comparison.
  Report the same tests separately for direct application.
- To see if the score even needs the tint, apply the exact
  primary alone. As a negative control apply the tint
  alone. Count joint successes for these omissions. Test
  how accurately the original direct and two-error
  forecasts predict the main gain using the same ±5 point
  criterion. Avoid generalizing from these two families of
  exactly representable effects.

### Check the cases where omitting the tint fails

In a replay of the readout with perfect control weights
before training, the exact primary effect alone passed
487 of the 1,000 tinted requests. Report a descriptive
breakdown of successes, wins and losses according to
whether the exact primary alone passes both banks.
This is an additional diagnostic on the frozen choices.
It does not affect the paired test or selection.

## Did we just use two lucky calibrations?

The original two seeds were also used in developing the
teaching rule. For Agreement over Original with adaptive
training, adding their errors predicts **35.4** of the
observed 36.1 points. That result is known. The raw
predictions for the eight-pair and location studies are
also known. Before scoring either study, add a sensitivity
check. It does not change any of the original decisions.

Take **all** 960 exact fits from the [earlier teaching
study](results/recovery-weights.csv), none on those two
seeds or any of the requests to be predicted. These are
160 paired seeds for each of two edits and 40 per location
for the four spatial edits. Each pair has the same seed
with fixed and adaptive teaching. They use precisely the
same target, schedule and training length as the original
calibration. This is historical data. Earlier experiments
have used it. Do not select among the fits.

Repeat the product and additive error forecasts for five
changes. Use Agreement over Original with the same teaching
method, then Teaching, Asking and Both from the eight-pair
study, then Both over Fixed on location. Keep the original
strength conventions, first photo bank and drawings. Verify
the original two-seed predictions with this calculation.
Freeze the two sets of historical forecasts for each
request before scoring the latter four changes.

For each change and forecast, give the gain using the
whole historical panel and its error with a 95% paired
interval over the test requests. Separately, keep those
1,000 requests and their fitted outcomes fixed. How often
would the predicted gain land strictly within five points
of the measured gain if we redrew two or eight calibration
seeds per edit? Sample with replacement independently per
edit from these empirical pairs. Share a draw across all
requests and arms of that edit. Sum the discrete distributions
of the gains by convolution. This varies the seed for each
edit independently, whereas the original two seed numbers
were used for every edit. It measures sensitivity to the
history available here. It is neither a probability that a
new method will work nor a substitute for the interval on
new requests. No new training cost or speed claim is based
on access to these additional fits.

## Does the trained image actually carry both changes?

The primary score on the tinted requests checks the combined
effect. We already know the direct scores and that the
primary alone can satisfy that score on 487 requests. Before
the tinted test games, add this diagnostic. Keep every
planned decision and forecast unchanged.

For each image regress the change in raw RGB jointly on
the two exact changes, the primary effect and the tint.
Use no intercept. Measure both coefficients in units of
the requested strengths. An image counts for this check
if it passes the original combined test **and** both
individual coefficients lie in [0.75, 1.25]. Apply all
three conditions to the same image before counting
52/64 and 8/16 in each of four groups, on both banks as
before. Count a missing fit, invisible change, or a
determinant at most 10⁻¹² of the product of the two
squared norms as a failure. Show the number of unusable
reference images and confirm the exact combined map and
each omission separately.

Report the direct and trained counts out of 1,000,
by primary edit and by method. Report paired gains for
Protected over Eight and Plain with this stricter reading.
Check how many choices relied on a group of one. The
dispersion of a single example is zero by construction.
We know from an audit of the plan that ten tinted groups
have one example. Preserve those choices. These diagnostics
test the interpretation of a joint success. They cannot
give a failed method credit in the original comparison.

## Can the game ignore unused inputs?

In the [two-component check](#does-the-trained-image-actually-carry-both-changes),
the supplied Protected filter directly reproduces both
requested strengths on 784 of 1,000 draws, even though
the combined image works on 990. We know those direct
numbers. The 1,000 tinted training outcomes are still
unknown. The next comparison adds four arms to those
same requests. It is conditional on the choices we made
after seeing the direct scores.

### Two ways to lose a faint detail

The first [20 exploratory requests](results/accent-pilot.json)
suggest a training problem. Even on exact maps, only five
runs out of 20 recovered **both** strengths on the drawings
and first photo bank. All 20 passed the combined check.
The linear adapter can apply 13 features, but the exact
change only needs three. A small erroneous weight on
any of the other ten could overwhelm a faint tint.

**Input mask.** For a supplied 13 by 3 filter, disable
an input feature only when its entire row is zero.
Derive this from the estimate alone on paid arms. Do
this after selecting and scaling the 16 demonstrations.
Do not change their RGB targets. Use the same initial
weights, data order, whitening code, game and 128 updates
as in the original test. Keep the 13 input columns. The
disabled columns are zero in the training input, including
the critic's condition. This changes the effective model
and the whitening transform. Never replace a learned
weight with the estimated coefficient. Verify the
inactive rows of the exported fit are zero without
postprocessing. Count all first attempts without a retry.

**Weighted estimate.** A noisy componentwise median can
combine the outlines of one example with the tint of
another at a different overall strength. Divide each
selected map by its own RGB response length measured on
all eight subjects. Average these directions, weighting
by squared length. This is a least squares fit of a
common direction to images with different strengths.
Use the same Protected test for weak rows, including
the original normalized dispersion and the same
87.5th percentile of the eight lengths at 95% strength.
Normalize the weighted direction after choosing rows.
Keep the same 0.8–1.2 bound for restoring length after
removing features. The weighted fit directly estimates
a unit direction, so it has no additional clip relative
to an unnormalized median.

### Development record

On the first 24 of the 128 development draws in each
of ten conditions, we screened 288 combinations of
direction, cutoff, scale and strength. Include Protected
and Plain. Use ordinary and tinted requests, direct
predictions and the earlier two additive errors scaled
by 0.95. Count a point for joint success on ordinary
requests, a point for combined success on tinted ones
and one for meeting both strengths there. Sum the direct
and mean error-added decisions. Break ties by original
order. The weighted estimate above scored highest. There
are only 240 paired requests in this exploration. Do not
use the 1,000 test scores to change the rule.

For training exploration, reuse the same 20 tinted
development cases as the earlier pilot. Run the mask
on exact maps and on the earlier simple 10% coverage
rule, and run the weighted estimate with and without
the mask. Use the first photo bank and the same seeds
as the original pilot. These fits are in progress. We
have seen early masked fits that improve on the exact
control.

### Matched comparisons

Keep the fixed tinted purchases, scores, grouping, grades,
training seeds and held-out drawings. The photo test is
the third bank. Add these **4,000 attempts**.

| Map supplied to training | All inputs | Active inputs only |
| --- | --- | --- |
| Exact | Earlier clean | New control |
| Protected | Earlier Protected | New fit |
| Weighted | New fit | New fit |

The primary question is whether the **mask on Protected**
increases the number of trained fits recovering both strengths.
Use the [separate dose test](#does-the-trained-image-actually-carry-both-changes)
on the same images as the combined one, with no re-estimation
of strength after training. Require at least ten points
more joint passes, a strictly positive paired lower 95%
bound and no condition more than five points worse.
Also require an improvement on the exact controls by the
same rule. For the combined score require preservation
on drawings and photos separately and together, a lower
bound strictly above −2 points and no condition losing
over five points. Each exact control must reach 99
combined passes per 100 in every cell. Require zero
wrong-primary successes on either bank. Keep the previous
10,000 paired resamples inside each of the ten cells.
Regardless of gain, separately report whether the exact
controls reach 99 per 100 in each cell on **both strengths**.
If they miss, do not treat their failures as faults of
collection or credit the system with reliable reproduction
of both effects.

Repeat for masking Weighted, and for the whole change
from Protected with all inputs to Weighted with the mask.
Compare Weighted against Protected with and without masking
and directly. Require the same tests for an estimation
gain with a five-point threshold and the appropriate
combined exact control. In the estimation comparisons
the exact control is shared. Report the counts of changes
in each direction. Claims about teaching are confined
to comparing actual training methods, including the new
feature restriction.

### Forecast the change before fitting

Each edit has ten historical exact tinted fits per input
method from the 20-case pilot. Use these as calibration.
For every new request, add each error in weights to the
supplied estimate, without rescaling it, then measure
both strengths against that request. Average the ten
outcomes. Also try the product of direct success and the
historical fraction of exact successes for this edit and
method. Use the calibration cases' own tints and test
drawings for that fraction. Include direct alone as a
control. All three use the first photo bank, and the
direct and additive predictions share the drawings with
the test. Freeze before training on the 1,000 cases.

For the primary comparison, require the original ±5
point criterion on the mean **and on each edit separately**.
The full paired 95% interval on actual minus forecast
must be strictly inside the limits. This is a stronger
check after the cancellation on [two edits](FEWER.md#could-the-cheap-test-show-the-full-gain-this-time).
Report the analogous check on the other changes. Fix
the development fits when resampling. These checks are
for forecasting an average, with known answers for
the simulated edits. They do not test a real slider
or establish accuracy on arbitrary individual requests.

## Does the sepia correction help at the same lower price?

**Why another test?** The [first comparison](results/sepia.json)
did not support a change. At 32 attempts, the median won
15 of 16 after training, the correction 14. On collection
five even the exact control failed. At 24 attempts the
correction also won 14, compared with ten when estimating
the median on the same 24. That last comparison was
exploratory. Record it as such even if the next test wins.

Use the 30 old collections as development. In each
collection take 16 random subsets at each lower budget,
with the same subset for all rules. Also measure the
complete sets. Use continuous RGB on the three earlier
photo banks. On banks two and three together, the
old correction predicted 88% at 24 compared with 68%
for the median. None of the other settings checked at
that budget improved the combined success count. These
predictions reuse the same sources many times. They
help choose a budget and cannot measure the uncertainty
on a fresh sample.

### A fixed cap of 24

* Keep the earlier two [24-attempt methods](sepia.py)
  exactly. Use the same paid observations. Fill two
  brightness bands from clear sepia positives, requiring
  three in each. Compare the median to a mean that drops
  the outer tenths and multiplies the blue departure
  from gray by 1.05 in each band. Keep failed requests
  in the denominator. Include the exact reference.
* Draw **48 independent collections** from the empirical
  library of [512 subjects](print-sepia.txt). For collection
  `j` from 0 to 47, randomly select six distinct subjects
  from each of the four categories with NumPy's default
  generator seeded by `[2410000, j]`. Interleave the
  categories in file order. Allow subjects to recur
  across collections. Use 24 new SD-Turbo noise seeds
  starting at `2420000 + 24 j`. Use the same one-step
  384-pixel suffix as before. This amounts to 1,152 new
  renders. The words, target color and photo banks are
  familiar. This tests new draws with new noise.
* Freeze all estimates and the cheap continuous RGB
  predictions on bank one before training. Keep the same
  balanced charts, game at 0.20.0, its 192 updates at
  learning rate 0.005 and one fit per arm. Training seed
  `2430000 + j` is shared across arms. Do not change the
  strength, try a second seed or exclude a miss even if
  the exact control fails. Record raw fits before testing.

### Decision before rendering

The primary outcome is success of a trained filter at
1× on **both displays**, exactly the [earlier check](#can-a-small-color-correction-rescue-sepia).
Each collection gets one vote. Require at least 36
of 48 successes, at least five net wins over the same-cost
median, and a one-sided exact paired sign probability no
larger than 0.05. Keep the previous controls. Require
48 of 48 successes on the exact reference, no wrong
print on either bank and all dose checks. If perfect
examples fail, report the operational counts and
withhold attribution of a training win to collection.
Also score the direct filter independently by the
same rule. A win with direct use alone can only
support using that filter directly.

Report a 95% paired bootstrap interval with the same
10,000 draws as before. Check the fast forecast using
the earlier tolerances scaled from 16 to 48 collections.
Require a positive predicted gain, an error of at most
three net passes and at least 45 of 48 correct decisions
per paid arm. Also compare the continuous and displayed
direct estimates on the evaluation banks with the game.
Keep the 32-attempt result separate. Even a win here
cannot establish that buying 24 beats buying 32.
