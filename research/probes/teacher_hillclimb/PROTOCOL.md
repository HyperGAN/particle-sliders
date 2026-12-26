# Does choosing better teachers increase first-try success?

26 December 2026. Frozen before the first selection search or new image readings.
The four prior Anima label totals, a difficult iris example, the counts of usable
candidates, and exploratory clean-learner checks are known. These informed the design.

## Decision

Choose 16 distinct positive/neutral pairs from a measured image collection.
Compare the shared image workflow's sequential acceptance with reselecting
from **exactly the scenes and options it paid for**, including the last batch.
Keep one positive per scene, positive gain, neutral, structural, quality and
matching checks. Log underfilled requests as failures. No new proposals or
extra fits for the challenger. The stock image collector and the historical
Anima workflow have different cutoffs. Replay each in its own setting.

## One primary measure

Report the percentage of synthetic requests where a single fit at its published
1× passes at least 80% of fresh scenes **and** at least half in each of four
framing groups. Balance groups with 16 examples each. A scene passes when
the intended response is within 25% of the full target and the norm of the
unwanted change is at most 15% of the target norm. Decompose the output
along the exact requested edit and its orthogonal complement. Require
bit-exact OFF. Half strength must land halfway in this linear task and is
not independent evidence. Count each independent request once. Report
scene success and damage separately. Fit one global strength per request
on a separate balanced calibration panel, shared grid and rule across arms,
and show uncalibrated results too. This privileged calibration measures what
collection can do with good calibration. Never choose strength per test case.

The cheap learner is a fixed linear adapter. Before search, require at least
95% working requests in each development family when *trained* with 16
clean, balanced examples. Require failure on zero and wrong-location
controls. Check the same ceiling on every reserved family and report failures.
Separately run the released ParticleGAN game on a smaller paired sample with
the same data and frozen settings. A cheap learner's gains alone cannot
qualify a production recipe.

Start from descending quality-adjusted effect gain. Climb one coordinate at
a time on development requests, with variations in absolute effect versus
gain, preservation weight, evidence from other treatments of the same scene
and framing coverage. Expose measured scores and framing only. The selector
never sees target errors, hidden example quality, simulator identity or
evaluation scenes. Compare to descending positive strength, descending
quality-adjusted gain, a random valid choice, shuffled signals and the
sequential incumbent. Run a separate search allowing one additional
concept-specific visual check. Keep its costs and results separate.

Use 64 development draws per family and 256 fresh draws per family at
confirmation, including unseen conditions with changed score reliability.
Freeze simulator details, seeds, search grid, tie handling and calculation
code before tuning. Commit the chosen rules before opening confirmation.
Resample whole paired requests within family 10,000 times. To advance the
primary zero-extra-reading winner, require at least +5 percentage points
versus sequential admission, a positive paired 95% lower bound versus both
sequential and descending case, and no family loss over 5 points versus
sequential. Report any failure. Other comparisons are diagnostic.

## Separate Anima check

Use five saved pools with all original scores. Four have prior blind effect
audits and the fifth, stained-glass irises, tests a known eyewear shortcut.
There are 702 positive treatments. For the visual audit take all positive-gain
treatments with passing structure, neutral score ≤0.35, quality and match
both ≥0.50, plus their distinct originals. This gives 236 options in 141
scenes. Keep the historical 16 per pool as the comparator. Also show results
restricted to the final historical positive-score floors. Relaxing only this
floor is a research comparison. It must never bypass the integrity checks.

For each effect, randomize the individual images with anonymous IDs and
hide treatment roles, scores, recipe, and selection. Three separate sessions
of the same AI model grade each image absent, partial, clear, or unreadable.
Reader A may supply a targeted check. Readers B and C are reserved for
evaluation. They never see one another's decisions. Keep refusals and
unreadable images in the denominator. Lock the selections before joining
the reserved ratings. Score an admitted pair a success when B and C both
see a clear positive effect and neither sees a clear effect at OFF, with all
four readings available. Report each reader, disagreements and per-effect
counts. Show the most such pairs possible with perfect hindsight, one per
scene. This ceiling cannot compete as a selector. Compare the toy decisions
without refitting. These are AI readings of the **teachers**, not human votes
or fresh native slider fits. A small number of concepts and correlated reader
errors preclude promotion. Keep all source images private.

A native release would need fresh unseen requests, equal collection and
training budgets, at least three native seeds, separate blind human reference
judgments of finished outputs, integrity checks and exported OFF/1× replay.

### Calculation lock

For family index i in the listed order in toy.py, develop on seeds
10000 + 1000i through +63 and reserve 100000 + 1000i through +255.
Use the first 24 reserved requests per family for the unchanged stock game,
paired to the fast fit. Report that subset separately. The two extra families
are absent from development. For the fast proxy solve a six-input linear
least-squares problem with fixed ridge 0.01. The stock comparison uses
the identical features, training pairs, calibration and test scenes and a
linear adapter, 96 full-batch steps, sigma 0.15, generator rate 0.0125,
critic rate 0.0375, no EMA. Clean inputs were used to size this training
budget. The game is fixed across policies. Do not replace a failing arm.

Stop the stream when the shared sequential collector fills or reaches 64
scene attempts. At each step evaluate all changes to one parameter over
the finite grid in policy.py. Take the candidate with the most working
sliders, then most passing scenes. Break ties by staying put, then by grid
order. Start each search at quality-weighted gain. Publish all distinct
settings attempted. A targeted check uses (positive grade − neutral grade)/2
or zero for an unreadable image. The simple review control adds four times
that number to quality-weighted gain. Use the same rules in Anima. Intervals
are the 2.5th and 97.5th percentiles of paired resamples of whole requests
within each family, with equal family weights. Scores describe this simulator
and its mix of cases only.

## Follow-up after fixed-pool confirmation

The first comparison found no wins in the misleading family and poor
transfer to the five archived pools. The archives offer little choice at
the original floor. Test whether we can spend the next render better.
This follow-up keeps every published first-stage result. It is a new
hypothesis with new random requests. The Anima replay is now exploratory.

**Active collection.** Match a 96-render limit, charging one for a fresh
neutral and one per attempted positive. Allocate to more scenes or more
treatments within a scene. Both arms have the same 64 authored contexts
available. Neither sees future readings. Preserve the validity gates and
16 different teachers. Compare against all three treatments on 24 scenes,
using the same frozen selector from the first search in both arms. Test the
existing-score and extra-review settings separately. Only the latter can
consult the ordinal check. Keep the primary measure, calibration, fast
learner and per-family weights. An incomplete selection is a failed request.

Start from three attempts with no early stop. Climb one coordinate at a time
over the maximum attempts (1, 2, 3), the quality-weighted gain at which to
stop trying the current scene (0, .20, .35, .50, .65, .80 or never), whether
to stop only after a targeted gain of at least .5 or 1 where available,
and whether to cycle through the supplied framing groups. Keep the first
search's tie rule. Randomize treatment order within each scene to avoid a
planted advantage from knowing which paraphrase is strongest. Use a fresh
64 requests per original development family (seeds 200000 + 1000i through
+63). Commit the chosen plans before testing all six families on 256 fresh
requests each (300000 + 1000i through +255). Compare paired working rates.
As in the original screen require a gain of at least 5 points, a positive
lower bound and no family loss over 5 points versus the matched fixed plan.

**Saved-image replay.** For each observed Anima pool allow 75% of its
recorded neutral plus positive renders, rounded down. Unknown, never
rendered images cannot be filled in. Use the broader same-integrity gate
for all arms and compare independent clear pairs in 16 slots. Count
unfilled slots as misses and report whether the full cache was collected.
Anima rejects some neutrals before attempting any treatments. Charge one
for those starts, preserving their positions. As a separate conservative
test, keep the original scene order and compare a within-scene early stop
to trying all three at the complete original budget. The latter answers
whether there were redundant renders. No claim of wall-time savings,
unseen images, new wording or training results follows from this replay.

### Additional transfer checks

The 96-render proxy test improved when balancing frames. Because framing
actually determines the correct response in that task, run two additional
checks before drawing conclusions. Use the first 24 requests of each family
from the allocation test with the unchanged 96-step released game and the
same fixed and active plans. Compare paired results to the fast solver on
those precise requests. This is a transfer diagnostic, not a fresh holdout.

On a new pixel task, the edit follows image content regardless of framing.
Use synthetic neutral drawings and two requested image operators, cyanotype
tones and paired prismatic outlines. Compare the **already locked** plans
without retuning. A shared linear filter trained on 16 matched pairs must
act on new shapes. Compute dose and spill in whole-image RGB space with
the same relative thresholds, calibration grid and 64-scene rule. Verify
against directly rendered pixels. Require ≥95% clean training success in
both families and reject no change, the wrong effect and a doubled dose.
Hold out 256 requests per effect using seeds 400000–400255 and 401000–401255.
Keep both positive and negative results. Archive a fixed example for each
effect using the first seed and a first held-out scene, never the best case.
This tests the simulation assumptions, not transfer to a diffusion model.

Pixel details were settled using clean controls and a check of reading ranges,
before trying the frozen selectors here. The two operators share a bank
of 13 intensity, edge and neighborhood features. Use floating point RGB
before display clipping, pooled least squares with 0.001 ridge, and the
first study's calibration and relative tolerances. Each request samples
a collection, calibration and disjoint-frequency test panel from a fixed
procedural bank. Seeds vary the proposed treatments and examples, not the
definition of each operator. Include the shared sequential baseline with
a 24-scene cap. The 96-render comparison is fixed versus active with each
locked selector. Filmstrip columns are OFF, sequential, fixed, active,
active with an extra reader and target. A missing fit gets a blank tile.

### Conservative replacement after reviewing the fixed-pool results

Post hoc question. Full reranking discarded some good Anima teachers and
a targeted check mattered in the pixel task. Test whether a **clear**
replacement alone warrants changing the stored choice. Prefer a candidate
the extra reader rates clear at ON and absent or partial at OFF. An
unreadable pair never earns this priority. Then prefer an incumbent, then
the highest original positive score, then input order. Enforce all the same
validity checks and distinct scene IDs. Use both historical and relaxed
positive floors. Never change an incumbent just because another partial
case scores a little higher. Report actual additions and losses against
the incumbent and rotate the three AI reading sessions so each supplies the
additional check once. Each comparison uses the two remaining readers as
its joint reference. The rotations reuse data and cannot be pooled as
independent replications. No further threshold selection on this archive.

### Paired preservation check

A's seven broader replacements increased clear pairs by five against B and
C. Four net gains came from sunlight, where the stored average scene match
fell. Keep A's choices unchanged and inspect the union of 80 incumbents
and seven alternatives in three new blinded sessions, D, E and F. These
are additional readings of **the same data by the same model family**.
They do not add independent subjects, human labels or fresh vibes.

Show each original and its positive together with roles known, in shuffled
order, with neither membership nor earlier grades. Ask separately about
effect at OFF and ON, scene match, and visible integrity. For a useful pair
require a readable OFF below clear, a clear positive, a preserved scene
and an intact positive in the **same** reading. Require two of three such
votes per pair. Count unknowns as non-passes. Report counts for each session,
unanimous agreement, and the majority on scene match and integrity separately.
Compare only the frozen proposals to their own baseline, with the same
rubrics and denominators on both sides. No policy tuning follows this check.

### Does protecting incumbents help a trained slider?

Apply the frozen clear-replacement rule from the archive to fresh synthetic
requests. Keep each sequential collector's **paid prefix** and use exactly
the same order of priorities as in the archive. Use the original ordinal
grades, since a difference of one grade alone cannot distinguish absent to
partial from partial to clear. Never change an already clear incumbent.
When capped below 16 incumbents, record a failure for both members of that
comparison. Also replay the two earlier full-pool selectors on that prefix.
Keep the same training, calibration, controls, first-try metric and +5 point
screen as in the active experiment. No search or optimization here.

Use 256 seeds per response family starting at 500000 + 1000i and 256 per
pixel effect at 510000 + 1000i. The latter keep the previous 24-scene cap.
Compare sequential against conservative replacement with the stock game
on the first 24 new response requests per family. Retain the sequential
input order when the entire cache is unchanged. For changed caches keep
retained teachers in their slots and insert the new ones in rank order.
Report mean substitutions and extra image grades, including valid options
that did not enter the final cache. As elsewhere, this is a test of a
policy on two specific toy distributions. No additional tuning on Anima.

### Sensitivity to calibration

After seeing the primary replacement results, repeat the same requests
with the same fits and record the uncalibrated 1.00 result as well as
calibrated spill. Require all previously saved trial fields to reproduce
exactly. This adds a diagnostic and cannot change the chosen rule. Show
the first held-out image in the first replacement trial of each pixel
effect (510000 and 511000), whether any fit succeeded or failed.

### Can the released trainer learn both complete RGB effects?

The first two toys separate the released vector game from image learning.
Bridge them with a separate full-image experiment. Give the pinned stock
game 16 true RGB response fields of shape 1 × 3 × 64 × 64, one per pair.
The adapter and critic each learn a 13-tap RGB filter from neutral pixels.
Decorrelate input features using only the 16 neutral maps and invert the
basis at export. Use the ordinary image penalty, a response scale of 16
and a full batch. No change to the upstream game. Check exports on held-out
shapes using the same pixel measure, including the nominal strength.

Pilot clean checks on seeds 901–903 exposed excess spill on cyanotype at
96 steps and rate 0.0125. Use **only clean teachers** to size the learner.
Try 96 steps at 0.0125, 128 at 0.00625 and 192 at 0.005 with a critic rate
three times the generator rate. Fixed sigma 0.05. Try the input basis
as is and after one fixed orthogonal rotation (seed 42) shared across
requests, scenes and effects. Develop on three seeds per effect (811–813).
Pick the cheapest setting with six clean successes, breaking ties by lowest
mean squared full-dose error on the panel. A fitted effect scored as the
other must fail. Publish every attempt. If none works, document that before
any other approach. Freeze the setting before the test. No policy refitting.

On 24 new requests per effect (520000–520023 and 521000–521023), use
the preceding paid-prefix design. Train clean, sequential, conservative
replacement and full reviewed selection. Compare replacement to sequential
as the main contrast. Keep unfilled requests as failures and preserve all
other controls. Cross-check these precise draws with the cheap learner.
Show the first held-out test scene on each first seed, including the learned
clean adapter. Require ≥23/24 working clean fits for each effect, zero
wrong-effect passes, a paired gain of ≥5 points with a positive lower bound
and no family loss above five points. These screens only qualify a toy.
