# Can the same trainer learn silver from aligned examples?

This diagnostic follows the [main comparison](FIELD_PLAN.md).
We chose silver after seeing that review gained eight useful
teachers but neither list yielded a clear, intact silver print.
The 32 test subjects and the previous scores are known. This
is a check on one failure, with no further search.

## Change one training input

Use both reviewed silver lists in [their saved order](results/field-menu.json).
Keep the 16 OFF images, neutral features, initial weights, batch
size, seed, 448 updates, Vibe export and strength selection.
Replace each positive clean sample with the frozen VAE encoder's
posterior mode for **that same neutral image in grayscale**. Work
from the displayed neutral, take 0.299 red + 0.587 green + 0.114
blue, round to the nearest 8-bit value, and repeat it in all three
channels. Encode from [−1, 1] at the original resolution. As in the
original experiment, multiply the clean sample by 0.18215 for
training and divide by that factor for decoding. No sampling.

This gives the trainer the desired result on the original subject
without a second generation. It also introduces an encoding step.
The intervention changes the whole target, including any incidental
changes to pose, image layout and reconstruction. It cannot assign
credit to one of those factors.

## Decide before running the check

Fit **two** sliders, one per reviewed list, on the same CPU stack.
Select on the same four development subjects and the same four strengths.
Score each fit on all 32 subjects, including any already close to silver.
Use the original clear, intact success count and quality-weighted mean
gain. Pair with the reviewed fit for the corresponding list. A failed
fit would earn zero successes. Report both fits separately.

Check two direct controls on the same 32 subjects. Apply the grayscale
conversion to the displayed neutral. Then encode that gray picture and
decode the resulting clean sample with the frozen VAE. These controls
use the known answer on each image and do not require training.

Call the task reachable through this encoding if the second direct
control retains at least three quarters of the first control's
successes, with at least 16 successes itself. Call the new training
targets promising here if **each** learned slider hits at least half
of the successful encoded controls on those same subjects, adds at
least eight successes over its reviewed fit, and improves mean gain.
If the encoded control works but training falls short, check the
attachment and training procedure before expanding the example pool.

This test uses prior knowledge of a simple filter. A direct conversion
is available in that case. It cannot show that a similar target exists
for an arbitrary request, that a trained slider is necessary, or that
Anima or Illustrious XL would respond the same way.
