# Can the trainer keep a faint second edit?

[Main results](../../../../docs/research/teacher-generation.md) · [Original tints](SPARSE.md#when-does-a-small-coefficient-matter) · [Decision rules](PROTOCOL.md#can-the-game-ignore-unused-inputs) · [Repeat the comparison](README.md#teach-with-only-the-active-inputs)

**The trainer kept both changes more often when it had fewer
inputs to fit.** On 1,000 simulated two-part requests with a
faint tint, disabling channels the supplied filter left unused
raised first-try success from **338 to 618**. It left the
purchase, the estimated filter and all 16 RGB teaching targets
unchanged. We counted 318 gains and 38 losses. The ordinary
combined count slipped from 985 to 980.

We also tried giving the trainer the **exact** filter. The
same restriction helped even more, from 408 to 829. That
still leaves 171 failures with the right answer in hand.
These are controlled image filters with 13 known features.
We have no corresponding test for a generator's hidden features.

## Two possible sources of error

In a [two-part request](SPARSE.md#did-both-instructions-come-through-at-the-requested-strength),
trails on the edges of a subject can be easy to see even
when a wash across the rest of the image is too faint.
The first check is whether the **estimate from eight pairs**
contains both changes. If it does, can the **trained filter**
still reproduce them?

1. **Estimate the direction across examples.** Protected takes
   the median of each coefficient. That can put the outlines
   of one example and the color of another together at
   incompatible strengths. Weighted measures how much each
   example's fitted filter changes the eight subjects. If the
   length of that change is `s` and the filter is `w`, fit one
   direction `sum(s w) / sum(s²)` across the selected examples.
   Stronger examples carry more weight. This can backfire
   when the strongest example is wrong.
2. **Disable unused inputs during training.** For example,
   an exact trails-and-wash filter uses only three of 13
   inputs. If the supplied filter has a whole row equal to
   zero, feed zeros in that channel for every demonstration,
   including the input to the critic. Use the estimated filter
   for this decision on every paid arm. There is no look at
   the answer and no rounding of small coefficients.

Both estimators use the same [rule for retaining weak rows](accent.py).
Weighted then scales the result to 95% of the 87.5th percentile
of the eight lengths. Limit compensation for deleting rows to
0.8–1.2×. Weighted no longer needs the earlier clip relative
to the unnormalized median. These are changes to the whole
[estimator](support.py). The comparisons below cannot
attribute its effect to weighting alone.

The mask leaves the 16 target RGB changes intact. The same
0.20.1 code, whitening procedure, initial weights, example
order and 128 updates now see a different input. The resulting
whitening transform and the effective model can change. The
[readout](support_readout.py) checks that disabled rows of
the trained filter stay zero. No one copies the target into
the fit or edits the weights after training.

## What the cheap screen selected

We [tried 288 variants](support_search.py) on the first 24
development requests per condition, in ordinary and tinted
versions. The score counts joint passes for the ordinary
request, the combined tinted change and both requested
strengths. Each gets a direct point and the mean of two
predictions with earlier training errors added. That gives
1,440 points across 240 paired requests. The photos are
from the first bank.

| Estimate | Ordinary | Tinted | Both strengths | Total |
| --- | ---: | ---: | ---: | ---: |
| Plain | 233 / 222 | 231 / 219 | 153 / 96.5 | 1,154.5 |
| Protected | 235 / 235 | 234 / 236 | 193 / 150.5 | 1,283.5 |
| Weighted | 236 / 235.5 | 235 / 236.5 | 208 / 150.5 | 1,301.5 |

Each pair shows direct / mean prediction with errors.
The [nearest alternative](results/support-dev.json) lost by
half a point. No weighted estimate hit the compensation
limit on development. The early predictions use two past
errors scaled by 0.95, before collecting new calibration
fits. On the strictest outcome **only the direct score**
distinguished Weighted from Protected in this screen.

## Could the game lose a correct tint?

We reused 20 exploratory tinted requests, two from each
condition. Each entry counts successes on both drawings
and the first photo bank. The left count tests the
combined change. The right also tests **both strengths**.

| Supplied map | Direct | Trained with all inputs | Trained with mask |
| --- | ---: | ---: | ---: |
| Exact | 20 / 20 | 20 / 5 | 20 / 16 |
| Simple 10% coverage | 20 / 16 | 20 / 8 | 19 / 12 |
| Weighted | 20 / 19 | 20 / 6 | 20 / 16 |

The [80 new fits](results/support-pilot.json) reuse seeds
from the [original pilot](results/accent-pilot.json).
Simple 10% coverage was an early candidate. It differs
from Protected. We had seen these cases when we chose
the mask, including early improvements on the exact
control. The next comparison uses separate training seeds.

## The matched test

The [4,000 new lessons](results/support-plan.csv) reuse the
same 1,000 tinted requests as [the earlier test](SPARSE.md#two-versions-of-the-same-requests).
The earlier fits use all inputs with Exact and Protected.
Add those two with a mask, then train Weighted with and
without one. There is one fit per method and request.
Each paid method uses 22,306 simulated renders and 2,581
targeted questions in total. All use the same pairs and
answers. The estimate of the edit changes which demonstrations
are chosen. Masking a fixed estimate keeps those choices
and their RGB targets constant.

**Primary test** — Does masking Protected improve recovery
of both strengths by at least ten percentage points?
Require a positive paired lower 95% bound and no condition
losing over five points. Apply the same test to the exact
control. Preserve the combined score on each bank and their
intersection, and allow no passes for the wrong primary
edit. Each exact control must get at least 99 combined
successes per 100 in each condition. We also report whether
the controls clear that bar on the harder two-strength test.

The [other comparisons](results/support.json) repeat the
ten-point rule for masking Weighted and for making both changes.
For comparing estimators at fixed inputs, require a five-point
gain with the shared control. All intervals use 10,000 paired
resamples within the ten conditions, with fixed photo banks
and no correction for the other comparisons. We knew the
earlier direct test results before adding this comparison.

**Counts out of 1,000.** Combined requires both banks to
pass the original check. Drawings, photos, their intersection
and the worst condition require the primary effect and the
tint at 75–125% on the same images, as well as passing the
combined check. Each condition has 100 requests.

[Replaying all 1,000 paid selections](results/support-callbacks.json)
with actual RGB pairs and the grade callback reproduced
the weighted filters within 4 × 10⁻¹⁴ per coefficient.
Weighted kept an average of 3.010 inputs and Protected
3.011. No weighted correction reached the length limit.
This checks the implementation. It cannot tell us
whether a reader would have answered the same way.

A second CPU reproduced all eight spot checks of the trained
weights exactly, one per method and effect. We independently
checked the combined score and the two strengths from pixels
for all 4,000 direct filters and their 4,000 trained versions.

| Result | Map | Combined | Drawings | Photos | Both banks | Worst / 100 | Wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | Exact | 1000 | 1000 | 1000 | 1000 | 100 | 0 |
| Direct | Protected | 990 | 831 | 787 | 784 | 60 | 0 |
| Direct | Weighted | 992 | 901 | 863 | 862 | 75 | 0 |
| Trained | Exact, all | 1000 | 824 | 428 | 408 | 29 | 0 |
| Trained | Exact, masked | 999 | 980 | 830 | 829 | 78 | 0 |
| Trained | Protected, all | 985 | 598 | 352 | 338 | 9 | 0 |
| Trained | Protected, masked | 980 | 770 | 641 | 618 | 55 | 0 |
| Trained | Weighted, all | 993 | 620 | 340 | 329 | 13 | 0 |
| Trained | Weighted, masked | 983 | 796 | 674 | 655 | 60 | 0 |

**Direct application gained 78 passes.** On trails
with a wash, Weighted improved from 447 to 461 of 500.
On cyanotypes with a paper tint it rose from 337 to
401. An independent check from RGB pixels, projecting
out the primary effect before measuring the tint and
vice versa, reproduced every direct count. The combined
score moved by two passes. Looking at it alone would
have hidden most of the gain.

| Result | Change | Won | Lost | Both strengths [95% interval] | Worst cell | Qualified? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | Weight | 104 | 26 | +7.8 [+5.6, +9.9] | +1 | Yes |
| Trained | Mask exact | 481 | 60 | +42.1 [+38.4, +45.702] | +24 | Yes |
| Trained | Mask Protected | 318 | 38 | +28 [+24.9, +31.1] | +5 | Yes |
| Trained | Mask Weighted | 362 | 36 | +32.6 [+29.4, +35.7] | +11 | Yes |
| Trained | Both changes | 363 | 46 | +31.7 [+28.5, +34.9] | +1 | Yes |
| Trained | Weight with mask | 133 | 96 | +3.7 [+0.8, +6.6] | −6 | No |
| Trained | Weight without mask | 73 | 82 | −0.9 [−3.3, +1.502] | −10 | No |

For the original combined check, the last three columns apply the preservation test across drawings, photos and the intersection. A lower bound of exactly −2 points fails that test.

| Result | Change | Combined [95% interval] | Lowest bound | Worst cell | Preserved? |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | Weight | +0.2 [0, +0.5] | 0 | 0 | Yes |
| Trained | Mask exact | −0.1 [−0.3, 0] | −0.3 | −1 | Yes |
| Trained | Mask Protected | −0.5 [−1.4, +0.4] | −1.6 | −3 | Yes |
| Trained | Mask Weighted | −1 [−1.9, −0.2] | −1.9 | −4 | Yes |
| Trained | Both changes | −0.2 [−1.2, +0.8] | −1.5 | −2 | Yes |
| Trained | Weight with mask | +0.3 [−0.4, +1] | −0.6 | −1 | Yes |
| Trained | Weight without mask | +0.8 [+0.2, +1.5] | −0.1 | −1 | Yes |

**Masking Protected passed the primary test.** The joint
gain was 28.0 points with a paired 95% interval of 24.9–31.1.
The benefit varied by effect. Trails with a wash improved from
268 to 334 of 500, a gain of 13.2 points. Cyanotype with a
paper tint went from 70 to 284 of 500, a gain of 42.8 points.
The mask reduced success on the combined check by six on trails
and gained one on cyanotypes. All combined lower bounds stayed
above the specified −2 points.

On exact controls the weakest condition went from 29 to 78
successes out of 100 on the strict test. Even the masked
control **missed the 99 per 100 reliability check** for
both strengths. The simpler combined control met that
requirement. The gap between the two shows why we count
the requested components separately.

**The highest count was 655 with Weighted and the mask.**
Changing both the estimate and the training inputs gained
31.7 points over the starting method. But in a matched
comparison with the mask already on, changing the estimate
alone added only 3.7 points. It lost six in the worst cell.
We required a gain of five points and a loss of at most
five in any cell. Without the mask, Weighted lost nine successes
overall. This is why we recommend testing the restriction
first. The direct advantage of the estimator did not predict
what the game would learn.

## Did the cheap test predict how much training helped?

For each edit we have ten earlier exact fits with all
inputs and ten with a mask. Predict the change in recovery
of **both strengths** three ways.

* Apply the estimated filter directly. This always predicts
  zero change when the only change is masking.
* Add the errors of the ten matching fits to the estimated
  filter one at a time. Check the ten outcomes and average.
* Multiply the direct pass by the fraction of the ten exact
  fits that recovered both changes on their original requests.

[All predictions](results/support-plan.csv) use the first
photo bank. The trained result uses the third. Direct and
error-added predictions share the test drawings with the
trained result. Hold the calibration fits fixed when
resampling requests. The error is trained minus predicted,
in percentage points. Require the full paired 95% interval
to lie strictly inside ±5 points **overall and for each
edit**. The primary comparison is Mask Protected.

| Change | Method | Trained | Predicted | Error [95% interval] | Trails error | Print error | All within ±5? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mask exact | Direct | +42.1 | 0 | +42.1 [+38.4, +45.702] | +33.6 [+27.8, +39.4] | +50.6 [+46, +55.4] | No |
| Mask exact | Add errors | +42.1 | +42.67 | −0.57 [−4.39, +3.13] | −15.16 [−21.02, −9.34] | +14.02 [+9.22, +18.84] | No |
| Mask exact | Multiply | +42.1 | +55 | −12.9 [−16.6, −9.298] | −26.4 [−32.2, −20.6] | +0.6 [−4, +5.4] | No |
| Mask Protected | Direct | +28 | 0 | +28 [+24.9, +31.1] | +13.2 [+9, +17.6] | +42.8 [+38.2, +47.4] | No |
| Mask Protected | Add errors | +28 | +31.9 | −3.9 [−6.73, −1.08] | −15.56 [−19.64, −11.42] | +7.76 [+3.74, +11.74] | No |
| Mask Protected | Multiply | +28 | +44.06 | −16.06 [−19.09, −13.02] | −40.32 [−44.68, −35.839] | +8.2 [+3.9, +12.4] | No |
| Mask Weighted | Direct | +32.6 | 0 | +32.6 [+29.4, +35.7] | +15 [+10.8, +19.2] | +50.2 [+45.4, +54.8] | No |
| Mask Weighted | Add errors | +32.6 | +36.38 | −3.78 [−6.9, −0.75] | −16.96 [−21.1, −12.78] | +9.4 [+4.92, +13.8] | No |
| Mask Weighted | Multiply | +32.6 | +48.21 | −15.61 [−18.79, −12.51] | −40.32 [−44.6, −35.88] | +9.1 [+4.5, +13.502] | No |
| Both changes | Direct | +31.7 | +8 | +23.7 [+20, +27.4] | +8.4 [+3.595, +13.4] | +39 [+33.6, +44.4] | No |
| Both changes | Add errors | +31.7 | +35.96 | −4.26 [−7.17, −1.4] | −16.86 [−20.82, −12.84] | +8.34 [+4.12, +12.5] | No |
| Both changes | Multiply | +31.7 | +49.96 | −18.26 [−21.47, −15.08] | −44.82 [−49.4, −40.12] | +8.3 [+3.92, +12.62] | No |
| Weight with mask | Direct | +3.7 | +8 | −4.3 [−7.6, −1.1] | −4.8 [−9, −0.6] | −3.8 [−8.8, +1.2] | No |
| Weight with mask | Add errors | +3.7 | +4.06 | −0.36 [−3.11, +2.45] | −1.3 [−4.56, +1.94] | +0.58 [−3.88, +5.08] | No |
| Weight with mask | Multiply | +3.7 | +5.9 | −2.2 [−5.27, +0.83] | −4.5 [−8.54, −0.44] | +0.1 [−4.5, +4.72] | No |
| Weight without mask | Direct | −0.9 | +8 | −8.9 [−12, −5.7] | −6.6 [−10.8, −2.4] | −11.2 [−15.8, −6.6] | No |
| Weight without mask | Add errors | −0.9 | −0.42 | −0.48 [−2.7, +1.77] | +0.1 [−2.88, +3.22] | −1.06 [−4.34, +2.26] | Yes |
| Weight without mask | Multiply | −0.9 | +1.75 | −2.65 [−5.05, −0.17] | −4.5 [−8.08, −0.86] | −0.8 [−4.04, +2.6] | No |

**None of the three checks recovered the primary training
gain accurately enough.** Adding earlier training errors came
closest overall. It predicted 31.9 points for a measured 28.0,
but the error interval extended to −6.73. It overstated the
gain on trails by 15.56 points and understated the gain on
cyanotypes by 7.76. On the exact control the pooled error was
only −0.57 points while both per-effect errors exceeded 14
points in opposite directions.

One secondary comparison met the ±5 rule. Adding errors
forecast a 0.42-point drop for weighting without masking,
against a measured 0.9-point drop. This narrower result
does not validate the shortcut for changes to training.

## Does the mask change which units to use?

The [earlier search](RECOVERY.md) picked 13 for the typical
length of a training change. That choice assumed the trainer
could use all 13 input features. After seeing the pilot
mistakes we checked **the same 20 exact masked fits** at 11,
15, 9 and 17 as well. The early results suggested overshoot
at 13 for trails and undershoot at 15, so we added 14.
We left the [1,000-request test](results/support-plan.csv)
unchanged.

For each setting we also [added the ten errors](support_units.py)
per edit to the other 220 development requests used in
the direction search. Average the ten outcomes and sum
across requests. These are development forecasts. We
already used the 220 when we chose Weighted. We have
no new trained outcomes on those 220 here.

Each pair shows combined / both strengths. The first
column of [results](results/support-units.json) is from
actual training on perfect examples. The other two
estimate what would happen with perfect or purchased
examples on the remaining development cases.

| Training length | Trained, exact / 20 | Forecast, exact / 220 | Forecast, Weighted / 220 |
| ---: | ---: | ---: | ---: |
| 9 | 15 / 11 | 166.3 / 115.7 | 142.3 / 82.7 |
| 11 | 19 / 9 | 203.8 / 115 | 124.5 / 67.3 |
| 13 | 20 / 16 | 220 / 195.5 | 215.9 / 154.9 |
| 14 | 20 / 17 | 220 / 196.2 | 212.8 / 151.5 |
| 15 | 20 / 15 | 220 / 191.5 | 202.5 / 141.7 |
| 17 | 20 / 11 | 212.4 / 148.9 | 152.6 / 97.5 |

**Keep 13 for now.** At 14 one more exact fit kept
both strengths. On the estimated filters the predicted
count fell by 3.4 of 220. Even on these development cases
we have no clear case for paying for another full
comparison. A unit that works well for a perfect example
can leave less room for error in what we estimated from
the purchases.

## How should this affect a slider?

Measure the main effect and the smallest requested detail on
the same held-out subjects. Include a case where you can supply
the right change directly. If the detail survives in the target
but disappears after fitting, test what the adapter can learn
before collecting more examples. Here we could prove that
some inputs contributed exactly zero to the supplied change.
For a dense neural representation we would need a separate
way to establish that a feature is safe to omit.

[Trained scores](results/support.csv) · [Direct scores](results/support-estimates.csv) · [Trained filters](results/support-weights.csv) · [Earlier fits](results/accent.csv) · [Paired tests and forecasts](results/support.json)
