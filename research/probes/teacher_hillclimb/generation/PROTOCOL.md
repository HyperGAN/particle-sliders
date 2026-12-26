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

