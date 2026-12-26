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

