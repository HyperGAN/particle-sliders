# Does teacher review improve the delivered slider on a real image field?

This preregistration follows the collected SD-Turbo menus and blind teacher
ratings. It precedes fitting any adapter to these native features. The data
are reused from the earlier experiments. The new measurement is how the
learned change looks **after** decoding.

## Decision

Keep review optional unless evidence supports recommending it more widely.
A gain in teacher ratings alone cannot answer the question. Evaluate all
three print requests in each of the two existing collection blocks, even
when the review changes no teacher or the fit fails. Report all six paired
differences. The primary count is clear, intact changes on 32 subjects per
fit, with the same subjects used in all six comparisons. Report both blocks
separately and do not treat the 192 comparisons as independent observations.

## Intervention and control

Use the archived `visual_agreement` shortlist, 32 neutrals, two attempted
edits per scene and 16 original selections per request. Keep all hard gates
from the print study. Run the Vibe 0.5.0 paired reviewer with the measured
ON effect as priority and the previously stored reader D useful answers as
binary scores. Sort by scene and then action in both arms. No new teachers
and no new paid judgments. In the two blocks review changes 7 and 3 silver
selections, 0 and 1 sepia, and 2 and 3 cyan. The unchanged selection is a
control. The complete requests are bound in [the menu](results/field-menu.json).

## Fit and measure

* Verify the archived OFF and ON renders exactly, including unrounded RGB.
  Capture the **neutral** input to SD-Turbo's final U-Net convolution. Attach
  one rank-16 shared-net branch to predict a residual in four channels at
  the same spatial positions. Add it to the predicted clean sample before
  the frozen VAE. Use the paired positive's clean sample at identical noise
  as the target. One denoising step gives the same input on both paths.
  There is no separate explicit cue in this archive. Duplicate each row
  for the two positions of the single-step pair and group them for export.
* Use the Vibe training loop and stock Joint2 game with the Illustrious
  starting rates (0.00075, 0.009, 0.03), seed 1, batch two, 448 updates
  on a 1,024-step horizon, no EMA, and `paired-up-v2`. Record any identity
  fallback. Use the existing print contrast and clipping test to screen
  intermediate decoded images. That check cannot tell if a face is broken.
* Apply the exported weights on CPU. Try strengths 0.25, 0.5, 1 and 2
  on the four reserved scenes 64–67. Choose most successes, then highest
  mean valid quality-weighted gain, then lowest strength. Score once at
  that setting on subjects 600–631. A failed fit contributes zero.
* A success requires [the print measurements](palette.py) to pass validity,
  a readable OFF below clear and ON at grade 2. This includes contrast,
  clipping, OFF strength ≤0.35, positive gain and both layout scores ≥0.5.
  Count every assigned subject. Give invalid pairs zero in the secondary
  measure, otherwise use (ON − OFF) × quality. Show paired wins and losses
  and both arms' means. Do not change the decision rule to rescue a tie.

The model, attachment, targets and automatic color criteria differ from the
shipping Anima and Illustrious XL hosts. This is an intermediate transfer
test of learning through a frozen decoder. Only independent measurements on
those hosts can establish the effect on their finished sliders.
