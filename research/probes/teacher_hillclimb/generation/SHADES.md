# Does the requested shade change which teachers we need?

[Main results](../../../../docs/research/teacher-generation.md) · [Original prints](PRINTS.md#when-should-we-reuse-a-print) · [Repeat the experiment](README.md#reuse-a-print-or-teach-a-particular-shade) · [Decision rules](PROTOCOL.md#does-a-different-requested-shade-need-different-teachers)

**For these named colors, get the ink and paper right
first.** When we chose the colors and applied the
two-color formula directly, blind AI readers identified
the requested shade on **64 of 64** photo prints. Learning
the same swatches reached 56. Learning from all 16 generated
positives reached 14. The independent set straight from
the generator reached 15. There were four choices per
picture, all warm or all cool.

This measures recognition by three AI readers with a
shared model family. We also test reproduction of the
generator's colors and reproduction of specified swatches.
The right answer to one question can miss the other two.

## What would count as learning a new shade?

Imagine someone who usually chooses cyanotype, then asks
for dark midnight blue on pale blue paper. Can we keep the
old filter? What happens if we accidentally train on sky
blue instead?

For each request, SD-Turbo generated 16 positives on
[the same subjects](print-shades.txt). Each style used
the same noise on a given subject. The [training estimates](results/shade-plan.json)
were fixed before we measured the remaining 16 subjects
per shade. Those give us an [independent reference](results/shade-controls.json)
for how the generator interprets each request. No teacher
and reference share a subject. The generator, brightness
bands and broad definition of a print are shared.

| Method | What goes into the filter | New renders |
| --- | --- | ---: |
| Specific | Only clear positives from the requested shade | 16 |
| All | Every measured positive from the same 16 | 16 |
| Crossed | Clear positives from the other shade in its pair | 16 |
| Preset | First saved sepia or cyanotype from the old study | 0 |
| Exact | The reference color for this request | Evaluation only |

The preset originally cost 32 renders per family. It keeps
its original initialization. The three new methods and exact
control use the same training seed within each request.
We fit the color change on 16 balanced charts with 192
updates of ParticleGAN 0.20.0, then evaluate the same fit on
two fixed sets of 64 photographs. The direct version applies
each estimated filter before training.

We use the same two brightness bands as before, centered
at 30% and 70% brightness. For the new estimates, take the
middle-half mean in each channel, dropping a quarter from
each end rounded down. For the references take the median.
Require three measurements per band for each filter.
The automatic clear grade checks for a coherent warm or
cool print. It does not know the shade name. We count
a missing filter or missing reference as a failure.

## Are the requests distinguishable?

Counts are usable measurements at low / high brightness.
A valid control requires a measurable independent target
and the correct result at **all four** test strengths on
both sets. The last column asks if the **other reference
map** works for this request. Yes means the two requests
can be confused by this test, even with exact maps.

| Shade | Specific | All | Reference | Valid control? | Other passes? |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rust | 16 / 16 | 16 / 16 | 16 / 16 | Yes | No |
| Gold | 14 / 14 | 16 / 16 | 16 / 16 | Yes | No |
| Chocolate | 15 / 15 | 16 / 16 | 16 / 16 | Yes | No |
| Peach | 12 / 12 | 16 / 16 | 13 / 13 | Yes | No |
| Cobalt | 5 / 5 | 16 / 16 | 1 / 1 | No | Missing |
| Turquoise | 2 / 2 | 16 / 16 | 2 / 2 | No | Missing |
| Midnight | 4 / 4 | 16 / 16 | 1 / 1 | No | Missing |
| Sky | 2 / 2 | 16 / 16 | 1 / 1 | No | Missing |

For all four warm shades, the independent references
passed the strength tests and failed when exchanged.
Only one or two independent subjects per cool shade
met the broad print grade in both bands. We needed
at least three per band. This leaves **no usable cool
reference** and rules out a win on the eight-shade
test. It tells us how the grade behaved, without
settling whether a person could see those differences.

## What worked on both sets of photos?

The same 1× filter must come within 25% of target strength
with at most 15% unwanted change on 52 of 64 photographs
in each set. Every group of 16 needs at least eight passes.
Use 8-bit displayed changes and keep weak examples. A weak
reference is one changing RGB by less than 1% root mean
square. We also check whether the unrounded filter passes
for the opposite print family or untinted silver.

Fast predicts success on the first bank using continuous
RGB for the three new methods. Direct and Game count [joint successes](results/shade.json)
on the second and third banks out of eight. Warm and Cool
split the game counts, four each. Wrong counts requests
that passed an unintended broad standard directly or after
training, respectively. Available counts filters, including
any that lack a measurable reference.

| Method | Available | Fast | Direct | Warm | Cool | Game | Wrong D / G |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact | 4 | — | 4 | 4 | 0 | 4 | 0 / 0 |
| Specific | 6 | 3 | 3 | 1 | 0 | 1 | 0 / 0 |
| All | 8 | 2 | 2 | 1 | 0 | 1 | 1 / 1 |
| Crossed | 6 | 0 | 0 | 0 | 0 | 0 | 0 / 0 |
| Preset | 8 | — | 0 | 0 | 0 | 0 | 0 / 0 |

These are counts of passing photographs on bank two / bank
three for each **game** fit. Bold means both banks passed.
A dash means a missing filter or reference.

| Shade | Exact | Specific | All | Crossed | Preset |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rust | **56 / 58** | 41 / 42 | 41 / 42 | 9 / 7 | 4 / 4 |
| Gold | **63 / 64** | 20 / 22 | 28 / 30 | 8 / 8 | 10 / 7 |
| Chocolate | **63 / 64** | **57 / 60** | **59 / 64** | 23 / 23 | 3 / 3 |
| Peach | **64 / 64** | 52 / 51 | 43 / 44 | 7 / 7 | 1 / 1 |
| Cobalt | — | — | — | — | — |
| Turquoise | — | — | — | — | — |
| Midnight | — | — | — | — | — |
| Sky | — | — | — | — | — |

Only chocolate passed after training on the selected
examples. Using every example worked for chocolate too.
The one extra pass over the crossed filter and the preset
fell short of the required two. All four warm shades were
learnable with the exact controls.

Peach missed by one photo on the third bank. Rust missed
on 23 and 22 photographs because of unwanted changes,
even though the strength was in range on every photo.
Gold showed excess change on 44 and 42. Using all the
examples for sky produced a silver print on both banks,
the only wrong broad effect.

### Which predictions missed?

The first column of names marks cases we cannot score.
The next two list every disagreement with the game on
the remaining cases.

| Method | Missing | Fast errors | Direct errors |
| --- | ---: | ---: | ---: |
| Specific | Cobalt, Turquoise, Midnight, Sky | Rust, Peach | Rust, Peach |
| All | Cobalt, Turquoise, Midnight, Sky | Rust | Rust |
| Crossed | Cobalt, Turquoise, Midnight, Sky | — | — |

Both shortcuts predicted three successes from the specific
examples. They identified chocolate, missed the failures on
rust and peach, and correctly rejected gold. We would have
made a bad training decision by accepting the fast wins on
those two shades. This comparison covers only the four
measurable requests.

## Do the new teachers give the closer match by eye?

Three AI readers saw the same 12 photo subjects per request
from the third bank. Each card showed the original and two
prints, in a [randomized order](shade_review.py). Readers
chose the closer match to the name with the same subject
and framing. They could also record a tie, neither or
unreadable. They were blind to which method made the print.
They used the same model, so the three votes are repeated
readings by AI. These counts cannot stand in for user ratings.

Each row gives **wins / losses / ties / unavailable** for
the trained Specific map against the alternative. A win or
loss requires two of the [three votes](results/shade-votes.csv).
An identical output or no majority for either side is a
tie. The last count means at least one map was unavailable.
[See all counts](results/shade-review.json).

| Request | Against preset | Against crossed |
| --- | ---: | ---: |
| Rust | 2 / 10 / 0 / 0 | 12 / 0 / 0 / 0 |
| Gold | 12 / 0 / 0 / 0 | 12 / 0 / 0 / 0 |
| Chocolate | 0 / 12 / 0 / 0 | 12 / 0 / 0 / 0 |
| Peach | 0 / 11 / 1 / 0 | 0 / 10 / 2 / 0 |
| Cobalt | 0 / 12 / 0 / 0 | 0 / 0 / 0 / 12 |
| Turquoise | 0 / 0 / 0 / 12 | 0 / 0 / 0 / 12 |
| Midnight | 0 / 12 / 0 / 0 | 0 / 0 / 0 / 12 |
| Sky | 0 / 0 / 0 / 12 | 0 / 0 / 0 / 12 |
| Total | 14 / 57 / 1 / 24 | 36 / 10 / 2 / 48 |

**A specific teacher can beat a mix-up and still lose
to the old preset.** The 192-update filter trained on
each named shade won 36 to 10 against crossed teachers
on 48 available comparisons, with two ties. Against the
broad preset it lost 57 to 14, with one tie and 24
unavailable. Only gold won consistently against both
alternatives. Peach went the other way, with no majority
wins against either. These are 12 views of a single fit
per request.

## Can a reader put the names back on the prints?

If the generator shows a clear difference but the exact
reference maps look alike, we have lost information in the
way we describe color. If the estimated maps show it and
the trained filters lose it, that points to a training
problem. We [checked four stages](results/shade-names.json).
Three other AI readers saw two pictures and the two names
in separate random orders. The task was to match the first
name to a picture. They could choose a tie or unreadable.

The generator column uses all 16 independent reference
subjects for each pair, without the clear-print grade.
The other three columns use the same 12 photos as the
previous test. Reference uses the exact color maps.
Direct and Trained use the specific teaching images.
The subject sets differ between the generator and the
other stages. We can only count paired changes among
the last three columns.

Counts give **correct / reversed / tie / unavailable**.
Two of the [three votes](results/shade-names-votes.csv)
must agree to count a match or a reversal. A missing
map gives no comparison. Identical displays count as ties.

| Pair | Generator | Reference | Direct | Trained |
| --- | ---: | ---: | ---: | ---: |
| Rust and Gold | 16 / 0 / 0 / 0 | 12 / 0 / 0 / 0 | 12 / 0 / 0 / 0 | 12 / 0 / 0 / 0 |
| Chocolate and Peach | 16 / 0 / 0 / 0 | 12 / 0 / 0 / 0 | 12 / 0 / 0 / 0 | 12 / 0 / 0 / 0 |
| Cobalt and Turquoise | 16 / 0 / 0 / 0 | 0 / 0 / 0 / 12 | 0 / 0 / 0 / 12 | 0 / 0 / 0 / 12 |
| Midnight and Sky | 16 / 0 / 0 / 0 | 0 / 0 / 0 / 12 | 0 / 0 / 0 / 12 | 0 / 0 / 0 / 12 |
| Total | 64 / 0 / 0 / 0 | 24 / 0 / 0 / 24 | 24 / 0 / 0 / 24 | 24 / 0 / 0 / 24 |

The readers assigned the names correctly in **64/64**
generator comparisons, including all 32 cool pairs. Each
map stage got the same **24/48**. Every available warm pair
had a correct majority at all three stages. None of the
cool pairs could be shown with both maps available. There
were 407 correct assignments in 408 individual readings.

This changes how to interpret the missing cool references.
The generator did convey a difference the readers could
identify. The broad print grade excluded too many examples
to measure it with the original procedure. Seeing the
difference between two labeled alternatives also asks
something different from preferring one print to a preset.
A match in this test doesn't imply a close numerical match
or a preference for that filter.

## Does the number of updates change the decision?

The [protocol](PROTOCOL.md#resolve-the-update-count-for-the-named-shades)
specified 128 updates and referred to the preceding chart
recipe. The preceding recipe used **192**. We originally
ran 192 as recorded in the [saved plan](results/shade-plan.json).
We saw those numerical results and the name assignments
before catching the discrepancy. We then ran **128** as a
separate horizon. Only the number of updates changed for
the new fits. Both runs keep the earlier preset unchanged.

The table counts successes out of eight on both displayed
banks, followed by blind preferences for Specific out of
96 comparisons against each alternative. New randomized
ballots were used for 128 updates. Changes in preference
can also reflect the readers.

| Updates | Exact | Specific | All | Crossed | Preset |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 | 4 | 0 | 1 | 0 | 0 |
| 192 | 4 | 1 | 1 | 0 | 0 |

| Updates | Against | Win | Loss | Tie | Missing |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 | Preset | 10 | 37 | 25 | 24 |
| 128 | Crossed | 24 | 0 | 24 | 48 |
| 192 | Preset | 14 | 57 | 1 | 24 |
| 192 | Crossed | 36 | 10 | 2 | 48 |

The additional fits took 238.78 CPU seconds for
the paid examples and 63.81 for the exact controls.
Preparing the blind comparison took 163.59. Measuring
both banks and computing the numerical results took
193.79 more. This excludes
repeat fits and reader time. See the [128-update tests](results/shade128.json)
and [preferences by name](results/shade128-review.json).

**The preset still won more comparisons.** At 128 updates,
the named teachers won ten of 72 available comparisons
and lost 37, with 25 ties. Against the crossed teachers
they won 24, lost none and tied 24. The single Specific
success on chocolate at 192 was absent at 128. The
unfiltered teachers passed chocolate at both lengths.
Even with exact examples only four of eight shades
passed at either length. Missing teachers limit both
visual comparisons. Neither training length supports
a general recommendation to collect new teachers for
each named shade.

## What if we can specify the ink and paper directly?

For these eight requests, a person could choose a dark
ink and light paper, then interpolate between them using
the original brightness of each pixel. We [specified
two colors per shade](results/swatch-plan.json) before
training. This uses **zero generator renders**. It does
take someone who can interpret the names and make the
choice. A fit that reproduces our colors may disagree
with the generator's interpretation.

[Use the formula directly](README.md#choose-ink-and-paper)
if that is the desired effect. It blends between the two
endpoints in display RGB, with a brightness cap of 0.35
on the ink to protect contrast. We also tried teaching
the same map on 16 color charts. The targets may change
brightness. To stay in range we centered the **inputs**
on the output hue at the original brightness and used
half the center chroma for gold and turquoise. The targets
always use the requested curve.

Both columns of counts give the first and second 64-photo
tests in order. A [working transfer](results/swatch.json)
requires both raw and displayed changes to meet the same
52/64 and 8/16 limits on both sets. This test asks only
whether training reproduced the specified change.

| Shade | Requested ink | Paper | Chart chroma | Raw | Display | Both? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust | #983B24 | #FAF1DC | 1.0 | 64 / 64 | 64 / 64 | Yes |
| Gold | #D4971A | #FAF1DC | 0.5 | 64 / 64 | 64 / 64 | Yes |
| Chocolate | #482516 | #F6E9D1 | 1.0 | 42 / 44 | 40 / 42 | No |
| Peach | #EFA580 | #FFFFFF | 1.0 | 11 / 11 | 11 / 11 | No |
| Cobalt | #123EA6 | #FFFFFF | 1.0 | 64 / 64 | 64 / 64 | Yes |
| Turquoise | #007E7E | #FFFFFF | 0.5 | 3 / 0 | 3 / 0 | No |
| Midnight | #102043 | #DDECF9 | 1.0 | 64 / 64 | 64 / 64 | Yes |
| Sky | #7FC3E8 | #FFFFFF | 1.0 | 19 / 16 | 19 / 16 | No |

**Four of eight** learned curves passed. Peach, turquoise
and sky were too weak. Chocolate added too much unrelated
change. No half-strength output reached the full-strength
threshold on any photograph. OFF exactly reproduced every
input. Repeating the eight fits gave identical weights.

### Which print did the readers prefer?

We used the next twelve photographs, keeping these
comparisons separate from the two earlier ones. Three
other AI readers from the same model family each saw
288 cards. Each card showed the original and two
unlabeled prints. The [vote record](results/swatch-votes.csv)
contains the individual choices. The [summary](results/swatch-review.json)
compares **the trained ink** with learning from all 16
generated positives, reusing the old preset, and applying
the two chosen colors directly.

The columns count **wins / losses / ties / unavailable**.
To prefer trained ink over the preset or learned positives,
we require more than 48 wins overall, a positive margin on
at least six shades and no deficit larger than two on any
shade. Direct application is a separate check on whether
training itself helps.

| Learned ink vs | All 16 | Preset | Direct ink |
| --- | ---: | ---: | ---: |
| Rust | 12 / 0 / 0 / 0 | 12 / 0 / 0 / 0 | 12 / 0 / 0 / 0 |
| Gold | 12 / 0 / 0 / 0 | 12 / 0 / 0 / 0 | 0 / 12 / 0 / 0 |
| Chocolate | 0 / 12 / 0 / 0 | 0 / 12 / 0 / 0 | 0 / 12 / 0 / 0 |
| Peach | 12 / 0 / 0 / 0 | 12 / 0 / 0 / 0 | 0 / 12 / 0 / 0 |
| Cobalt | 12 / 0 / 0 / 0 | 12 / 0 / 0 / 0 | 0 / 12 / 0 / 0 |
| Turquoise | 12 / 0 / 0 / 0 | 12 / 0 / 0 / 0 | 12 / 0 / 0 / 0 |
| Midnight | 12 / 0 / 0 / 0 | 7 / 5 / 0 / 0 | 0 / 12 / 0 / 0 |
| Sky | 12 / 0 / 0 / 0 | 12 / 0 / 0 / 0 | 0 / 12 / 0 / 0 |
| **All** | 84 / 12 / 0 / 0 | 79 / 17 / 0 / 0 | 24 / 72 / 0 / 0 |

**The trained ink beat both alternatives on seven of eight
shades, yet missed the rule against each.** It won 84 of 96
against learning from all 16 generated examples and 79 of
96 against the preset. It lost all twelve comparisons on
chocolate to both. The photos show twelve uses of one
filter per shade. They do not give twelve separate training
attempts.

**Keep the direct version if the colors are known.**
It won 72 of 96 against the trained version and gives the
specified change by construction. The readers favored the
trained version on rust and turquoise. In particular, the
trained turquoise passed on zero photographs from the
second bank. Matching a name by eye and reproducing the
requested curve can give different answers.

## Can you tell which print was requested from just one picture?

We tried removing the broad grade, then cutting the
purchase to the **first four** of the same 16 positives.
The chart training still uses the same 16 teaching pairs
and 192 updates. We also showed the two direct estimates,
the preset and the ink and paper versions. All use the
same eight additional test photographs. The last row is
a separate check on eight other subjects from the
generator. Those images also appeared in the paired
name test.

Three AI readers each saw one copy of each distinct
image in shuffled order with four shuffled descriptions,
all warm or all cool. They saw no input or comparator.
Two or more readers had to choose the requested name.
Missing outputs and split votes count as misses.
One guess has a 25% chance. The majority would succeed
15.625% of the time under independent uniform guessing.
These readers share a model family, so that calculation
is only a reference.

The [rule](PROTOCOL.md#can-a-reader-identify-one-print-without-a-second-one-beside-it)
requires **52/64** correct with at least four of eight
for every name. The cheaper purchase also has to stay
within two of 16 overall and lose at most two per name.
Each cell below the totals counts names recovered out
of eight pictures.

| Method | Majority | Missing | Each reader | Pass? |
| --- | ---: | ---: | ---: | ---: |
| Broad preset | 16 | 0 | 16 / 16 / 16 | No |
| Specific | 16 | 16 | 16 / 16 / 16 | No |
| All 16 | 14 | 0 | 8 / 17 / 14 | No |
| First four | 16 | 0 | 16 / 21 / 16 | No |
| Ink and paper | 56 | 0 | 53 / 59 / 52 | No |
| 16 direct | 16 | 0 | 8 / 16 / 16 | No |
| Four direct | 16 | 0 | 16 / 19 / 16 | No |
| Ink direct | 64 | 0 | 64 / 64 / 63 | Yes |
| Generator | 15 | 0 | 16 / 15 / 16 | No |

| Method | Rust | Gold | Chocolate | Peach |
| --- | ---: | ---: | ---: | ---: |
| Broad preset | 0 | 0 | 8 | 0 |
| Specific | 0 | 0 | 8 | 0 |
| All 16 | 0 | 0 | 8 | 0 |
| First four | 0 | 0 | 8 | 0 |
| Ink and paper | 8 | 8 | 8 | 6 |
| 16 direct | 0 | 0 | 8 | 0 |
| Four direct | 0 | 0 | 8 | 0 |
| Ink direct | 8 | 8 | 8 | 8 |
| Generator | 0 | 4 | 8 | 0 |

| Method | Cobalt | Turquoise | Midnight | Sky |
| --- | ---: | ---: | ---: | ---: |
| Broad preset | 0 | 0 | 8 | 0 |
| Specific | 0 | 0 | 8 | 0 |
| All 16 | 0 | 6 | 0 | 0 |
| First four | 0 | 0 | 8 | 0 |
| Ink and paper | 8 | 8 | 8 | 2 |
| 16 direct | 0 | 8 | 0 | 0 |
| Four direct | 0 | 0 | 8 | 0 |
| Ink direct | 8 | 8 | 8 | 8 |
| Generator | 0 | 3 | 0 | 0 |

The intervals below are in percentage points. Each
comparison resamples eight names or eight photographs
10,000 times. The final column counts correct calls for
each method on cases where both images were available.
All other counts include missing images. A correct call
can still have the wrong strength or unwanted changes.

| Change | Gains / losses | Names | Photos | Both available |
| --- | ---: | ---: | ---: | ---: |
| All 16 vs Specific | 6 / 8 | [−37.50, +28.12] | [−7.81, 0] | 8 vs 16 of 48 |
| First four vs Specific | 0 / 0 | [0, 0] | [0, 0] | 16 vs 16 of 48 |
| First four vs All 16 | 8 / 6 | [−28.12, +37.50] | [0, +7.81] | 16 vs 14 of 64 |
| Four direct vs 16 direct | 8 / 8 | [−37.50, +37.50] | [0, 0] | 16 vs 16 of 64 |
| Ink direct vs All 16 | 50 / 0 | [+50.00, +100.00] | [+75.00, +82.81] | 64 vs 14 of 64 |
| Ink and paper vs All 16 | 42 / 0 | [+37.50, +90.62] | [+59.38, +71.88] | 56 vs 14 of 64 |
| Ink direct vs Ink and paper | 8 / 0 | [0, +31.25] | [+7.81, +17.19] | 64 vs 56 of 64 |

The direct outputs predicted a change of **0**
correct calls when cutting 16 to four. After training the
change was **+2**. Correctness agreed on
**62/64** images for 16 and
**64/64** for four. We required the
change to be within one and at least 60 matches in each.

The eight new fits used 146.66 CPU seconds,
plus 0.46 for the plan and 100.50 for the
displays. Collecting and scoring used 3.09
more. These times exclude rendering, repeat fits and
reader time. See the [votes](results/identify-votes.csv)
and [every majority choice](results/identify.json).

**Direct ink was the only method to pass.** It recovered
all 64 names, including all eight sky blues. The trained
version got 56 overall but just two sky blues. It missed
our four-per-name minimum. The 16-example estimate and
its cheaper alternative both scored poorly. This test
gives us no basis to substitute the first four.

Only 15 generator images were named correctly. That is
a problem for the supply of teachers. A filter that
reproduces the generator perfectly could still miss what
a reader expects from the name. The distinction also
matters for the cheap test. It got most trained outcomes
right, but the small error of two images still exceeded
the requirement on the effect of cutting the purchase.

## Can 17 gray patches fix a weak fit?

For each trained filter, run 17 grays from black to white
through it and through the requested curve. Choose the
one multiplier that makes their changes as close as possible
in squared RGB error, then limit the adjustment to ±15%.
On the original eight this would take **four to eight**
joint passes before display conversion. We tried several
calibration charts and chose the cap after seeing those
errors. That was development.

We [fixed another 16 colors](results/ramp-plan.json)
and three training seeds each to check that idea. The
[protocol](PROTOCOL.md#can-17-grays-calibrate-a-print-whose-colors-are-known)
also compares another way of teaching the filter. Keep
the chart, target, optimizer and steps fixed, and change
the **units** of both inputs and training changes. We
set the length along the largest axis of the RGB changes
to 9.6, matching the length along either color axis of
the old balanced chart. We still evaluate the resulting
map in the original units.

**Calibrated** uses the multiplier after ordinary training.
**Rescaled inputs** changes the units during training and
leaves the fit at its original strength. **Both** applies
the multiplier to that fit too. Count all 48 attempts and
require a match on both banks before and after converting
to display RGB. The photographs are familiar and the
requested colors and training seeds are new.

To qualify we required a gain of at least 25 percentage
points, a positive lower bound and at least three more
colors working on all three seeds. The 95% intervals
resample whole colors. **Gray** treats all 17 patches as
one test image. It measures how closely this small test
predicts the [observed change](results/ramp.json). It
still needs a fit. The last column checks whether the
entire error interval stays strictly inside ±5 points.

| Method | Seed A | Seed B | Seed C | Total / 48 | All seeds / 16 | Gray / 48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 14 | 13 | 14 | 41 | 13 | 39 |
| Calibrated | 15 | 16 | 16 | 47 | 15 | 48 |
| Rescaled inputs | 16 | 16 | 16 | 48 | 16 | 47 |
| Both | 16 | 16 | 16 | 48 | 16 | 48 |

| Change | Won | Lost | Gain [95% interval] | More all three | Passed? | Gray gain | Actual − gray [95% interval] | Inside ±5? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both vs Rescaled inputs | 0 | 0 | 0 [0, 0] | 0 | No | +2.08 | −2.08 [−6.25, 0] | No |
| Both vs Original | 7 | 0 | +14.58 [0, +33.33] | 3 | No | +18.75 | −4.17 [−14.58, +4.17] | No |
| Rescaled inputs vs Original | 7 | 0 | +14.58 [0, +33.33] | 3 | No | +16.67 | −2.08 [−12.55, +8.33] | No |
| Calibrated vs Original | 7 | 1 | +12.50 [−2.08, +31.25] | 2 | No | +18.75 | −6.25 [−18.75, +4.17] | No |

Here are the counts per ink, out of three. The endpoints are the requested colors before the brightness cap.

| Ink | Paper | Original | Calibrated | Rescaled inputs | Both |
| --- | ---: | ---: | ---: | ---: | ---: |
| #7D2323 | #F7EFE3 | 3 | 3 | 3 | 3 |
| #CC7039 | #F7EFE3 | 3 | 3 | 3 | 3 |
| #7D6623 | #F7EFE3 | 3 | 3 | 3 | 3 |
| #BACC39 | #F7EFE3 | 3 | 3 | 3 | 3 |
| #507D23 | #F7EFE3 | 3 | 3 | 3 | 3 |
| #4BCC39 | #F7EFE3 | 3 | 3 | 3 | 3 |
| #237D39 | #F7EFE3 | 3 | 3 | 3 | 3 |
| #39CC95 | #F7EFE3 | 3 | 3 | 3 | 3 |
| #237D7D | #FFFFFF | 3 | 2 | 3 | 3 |
| #3995CC | #FFFFFF | 2 | 3 | 3 | 3 |
| #23397D | #FFFFFF | 3 | 3 | 3 | 3 |
| #4B39CC | #FFFFFF | 3 | 3 | 3 | 3 |
| #50237D | #FFFFFF | 3 | 3 | 3 | 3 |
| #BA39CC | #FFFFFF | 0 | 3 | 3 | 3 |
| #7D2366 | #FFFFFF | 3 | 3 | 3 | 3 |
| #CC3970 | #FFFFFF | 0 | 3 | 3 | 3 |

**Rescaling the training units was the best simple change.**
The rescaled fit worked on all 48 attempts, across all 16
colors. The 32 independent repeats of seed A, one per
color and training scale, reproduced the filters exactly.
The original training did better on the new colors than
it had on the eight used for development. Only seven
misses remained to fix. Correcting all seven gained
14.6 points, below the required 25. The gain came
from three colors, and the lower bound reached zero.

Calibration saved all seven misses but introduced one
new failure on teal (#237D7D). It added no passes to the
rescaled fit. The gray test missed the ±5-point interval
criterion on every comparison. It was useful for finding
an idea quickly. I would still score the finalists on
photographs.

Applying each requested map directly passed on all 16.
That is a check that the reference can achieve the stated
goal. It also gives the simplest approach when the user
already knows the colors and can apply the filter directly.

## Which step took the time?

[CPU seconds](results/collections-time.json) sum the time
used by workers on the first machine. Generation includes
model loading and two extra checks against cached renders.
Plan includes measurement and prediction. Display checks
all 64 images in each of the two evaluation sets, including
controls. The game columns include the cost of setting up
the trainer. The counts include missing fits.

| Panel | New renders | Generate | Plan | Fit game | Display |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 collections | 512 | 20,115.1 | 24.7 | 995.7 | 677.9 |
| 8 shades | 256 | 10,250.5 | 20.8 | 492.7 | 243.9 |
| 8 swatches | 0 | 0.0 | 0.0 | 164.2 | 123.2 |
| 16 new inks | 0 | 0.0 | 1.5 | 1,662.4 | 747.2 |

The training receipts cover 48, 32, 8 and 96 attempted first
fits, respectively. The original ink specification was made by
hand and its preparation time is excluded. Times exclude repeated training checks,
preparing the rating packs, and time spent reviewing outputs.
None of the experiments pays again for the evaluation photos.

## What would I use?

- **Exact colors available.** [Use the two-color
  formula](README.md#choose-ink-and-paper). A direct
  preview makes a wrong color easy to replace. It uses
  no extra generator or training run.
- **Only a name available.** Compare the intended
  examples with nearby alternatives on several subjects.
  A generic cyanotype grade can admit a completely
  different blue. Check that the name can be recovered
  from the generated teachers themselves.
- **A learned filter is required.** Try changing the
  training scale before collecting more. Keep the
  exact color control and evaluate on fresh photographs.
  Recognition alone can overlook a weak response.

[More print experiments](PRINTS.md) · [Main recommendations](../../../../docs/research/teacher-generation.md)
