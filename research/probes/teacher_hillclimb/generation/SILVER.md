# Can a slider learn from a grayscale copy of the original?

**A grayscale target alone did little for this adapter.** The
frozen encoder and decoder could display a qualifying black-and-white
print on 24 of 32 subjects. The other eight started too close to
silver. After fitting on grayscale targets, each slider managed
**one success out of 32**. It was the same subject both times.

For a known black-and-white conversion, apply the filter directly.
For a learned effect, first check whether the chosen model features
and training procedure can reproduce an example with a known answer.
These results concern one SD-Turbo attachment. They give no estimate
of the effect on a trained Anima or Illustrious XL slider.

## What changed?

Review produced 25 useful silver teachers out of 32 across the
two lists. Neither trained slider qualified on a single subject.
I chose this case after seeing [that result](FIELD.md), then
[fixed one comparison](SILVER_PLAN.md) before trying the new targets.
The 32 test subjects and the original results were already familiar.
We have one seed and two training lists on the same subjects.

Take the same 16 reviewed scenes in each list. For each neutral,
convert the displayed image to gray with the usual 0.299, 0.587 and
0.114 weights for red, green and blue. Round to 8 bits. Encode that
picture with the model's own frozen VAE, using the mean of the
posterior without sampling. Give this clean sample to the trainer
in place of the generated positive. At inference, the fitted branch
sees the neutral features. It gets no gray picture or encoder.

This comparison changes what the model should produce for a given
input. It keeps the training order, features, game, seed, update count,
export and four strength choices. A matched image removes changes
to the pose or subject in the original positive. The encoder can
introduce reconstruction differences. We cannot separate those
contributions here.

## Can the model display the answer?

The direct controls use the answer on the 32 test images. The
first simply converts each neutral to gray. The second passes the
gray result through the encoder and decoder. A qualifying silver
print needs a readable image, matching layout and little residual
color. Neutrals that start too close to silver still count in
the denominator. Each control uses full strength.

| Control | Valid / 32 | Clear and intact / 32 | Mean gain |
| --- | ---: | ---: | ---: |
| Convert to gray | 24 | 24 | 0.6916 |
| Encode and decode | 24 | 24 | 0.6739 |

**The encoding worked on every eligible subject.** All 32 displayed
images in each control met the silver appearance rule. Eight neutrals
already scored over 0.35. The other **24 of 32** qualified in both
controls. The encoder and decoder reduced mean gain from 0.6916
to 0.6739, with no change in who passed. This checks the requested
print and the scoring path on these images. The control gets to use
the correct gray image of each test subject directly.

## Can the training procedure learn it?

Use each model's chosen strength on all 32 subjects. Count the
same [clear, intact prints](FIELD.md#what-reached-the-image)
and quality-weighted mean gain as before. The last column counts
successes on the same subjects as the encoded control.

The encoded control must pass on 16 subjects and retain at least
three quarters of the direct conversion's successes. Each fit must
then recover half the encoded successes on those same subjects,
add at least eight clear prints and improve mean gain. Both fits
must pass. We keep the original reviewed comparisons and their
selected strengths.

| List | Strength | Valid / 32 | Clear and intact / 32 | Mean gain | Encoded hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1× → 1× | 18 → 18 | 0 → 1 | 0.1127 → 0.1198 | 1 |
| 2 | 1× → 1× | 16 → 17 | 0 → 1 | 0.0907 → 0.1081 | 1 |

Each arrow goes from a reviewed, generated positive to an
encoded copy of the neutral in grayscale. **Both fits missed the
rule.** They needed at least 12 of the 24 successful encoded
controls. Only subject 610, storm clouds over a dry lake bed,
crossed the threshold. The mean gain improved a little on both
lists. The original and new fits all chose 1×, so the change in
performance came at the same strength.

We independently encoded all 32 training targets again and checked
that each stored target matched. The starting weights, neutral inputs,
scene order and training settings matched the original fits. Neither
export adjusted the trained weights. All 19 tensors in each export
matched the final checkpoint. We checked all 64 control images, 32
development outputs and 64 test outputs against the receipts and
recomputed the scores from pixels.

These tests locate a problem between supplying an aligned example and
delivering the learned change. They cannot separate the choice of
features, encoding of the target, capacity of the branch or the
training procedure. Replacing more examples on its own is a low
priority for this particular failure.

## Repeat the check

From the root of a full checkout, check the public tables with
the [lightweight environment](README.md#recalculate-from-the-public-data).

```sh
m=research.probes.teacher_hillclimb.generation
python -m "$m.silver_readout"
```

To refit, follow [the field setup](FIELD_RUN.md#fit-the-released-training-loop)
through capture and the zero check. Use the same CPU environment and one
thread. The two fits share the main comparison's data and training code.
The commands below write the control runs in separate subdirectories.
The fits use the original development and test scoring path.

```sh
for group in first second controls
do
  "$py" -m "$m.silver_fit" "$group" "$model" "$cache" "$work/states" "$work/fits" "$work/decoded"
done
"$py" -m "$m.silver_readout" --collect "$cache" "$work/fits" "$work/decoded"
```

The final command verifies each PNG against its saved hash and
recomputes the measurements. It checks the two ordered lists,
target receipts, development choices and holdout counts against
[the published results](results/silver.json). Exact weight hashes
may depend on the CPU and software versions. Keep images and weights
private.

[Main comparison](FIELD.md) · [Control code](silver_fit.py) · [Scoring](silver_readout.py)
