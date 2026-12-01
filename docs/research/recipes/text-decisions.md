# Two-choice GLiDE decision sliders

## Scope

GLiDE-0.4B makes one choice from the first two logits of its frozen encoder's 255-way readout. The primary concept favors an accurate concise reply. The secondary concept favors acknowledging uncertainty when the facts leave a question open. Each scenario appears twice with the options swapped. These are authored synthetic cases.

### Scorer

The intended margin is the logit for the intended option minus the other logit. Average its ON−OFF change over both orders of each target scenario, then equally across scenarios and seeds. Report the binary choice-rate gain alongside that margin. An order-consistent pair selects the same content in both presentations. Collateral counts all ON/OFF decision flips on correctness and unrelated rows. Top-label ECE uses objective correctness controls, 10 equal-count bins, empty bins of zero weight, and a row-ID tie break. The scorer compares OFF with the unwrapped readout on the same hidden states, dtype and batch shape.

Five matched training seeds are required. A candidate must increase mean margin by at least the larger of 10% of the reference margin and its sample standard deviation, with positive paired gains on at least four seeds. Mean binary gain must hold, order agreement can fall by at most one scenario, collateral can rise by at most one row, ECE can rise by at most .01, OFF must be exact, and margin at 0, .5 and 1 must be nondecreasing on at least four seeds.

## Baseline

The product reports four tied original recipes. A6 registered the lowest discriminator rate, then lowest bank rate, before scoring. That chooses **arm 04** as the study reference. The comparison preserves the product's four-way tie. Each historical recipe used normalized-v3 with residual64 critic, G .001, batch 8, RAW512, horizon 512, strength 1 and seed 7.

| Historical arm | D | Bank | RAW sha256 |
| --- | ---: | ---: | --- |
| 04 | .003 | .003 | `217fc35beacb3e622e38fc6f6d9a7ea05d59da39c011eebe708f844c787f7c5d` |
| 05 | .003 | .03 | `bbe5e93f140fab957eeb3807db77faa6a0cd1b8985f8f203a0b6dcdc142cf6ce` |
| 06 | .018000000000000002 | .003 | `e44f656594f94dd40cd5c2f02b2b6243c9b1aef06f8116d54ea518d08c00e454` |
| 07 | .018000000000000002 | .03 | `9cc611049cddfd22c06a3856ffd4f08775f8e00670367a791f3a636336d66a5b` |

The historical source was `29075f79269d1976071575e9d0ce8d569458fc3b`, core 0.13.0 and ParticleGAN 0.9.5. Its synthetic-label cache hash was `a614394667fa35027cde522a9ab272c3a80f38d9c3a421206d41a684dc6b0671` and readout hash `46a3b9d898195ee3ab75f54d9dd6c344d7380dc9406f97be9c6b24aee5dff9d3`. All four original main DEV choice gains were 1.0. Replaying arm 04 on its saved export gave target margin −1.66971 OFF and +0.70464 ON, gain +2.37435, order agreement 8/8, 0/4 correctness flips, 1/24 unrelated flips, and correctness ECE .02850 OFF and .40622 ON. The four ordered correctness rows represent two scenarios. [Archived native replay](../receipts/A6/native-historical-glide-arm04-s7.json) · [Product's historical comparison](https://github.com/HyperGAN/glide-particle-sliders/blob/3719eace/docs/finished-output-rate.json)

| Historical dataset | Prior use | A6 assignment |
| --- | --- | --- |
| `concise-preference-v1.json` | Original experiment-v1, label probe, ridge control, residual/normalized ablations, continuation and HPO-v5 plan/results/selection and seed11. TEST was previously inspected. | Use 52 train rows and the 16 main plus 4 control development rows. Exclude legacy test. |
| `concise-fresh-v2.json` | Fresh-confirmation-v4 plan/results for the preselected normalized/residual model on 80 fresh rows. | Exclude from selection and confirmation. |
| `concise-fresh-v3.json` | HPO-v5 fresh plan/results for the anchor and tuned seed7/11, also used for previews. | Use the 24 unrelated rows as development controls only. |
| A6 concision | New held-out scenarios. | Held-out 16 target, 10 correctness and 6 unrelated rows. |
| A6 uncertainty | New train, development and held-out scenarios. | Train 24 target and 6 controls. Development and held-out each have 16 targets, 10 controls and 6 unrelated rows. |

The current cohort uses core 0.15.2 at `ec1161f5d74481be3540cb0dfa63d0e8f8b54e90`, ParticleGAN 0.11.1, model revision `6bda7ab91aeb36dcad6d27828a8871e548c7fc71`, CPU FP32, rank/alpha 8, a 128×4 particle bank and no weight EMA. Each pair of batch sizes uses the same frozen cache per concept. Primary training uses the prior authored-label offset (+1.5 on the preferred logit, −1.5 on the other). Secondary training uses the frozen positive instruction's native teacher logits. [Frozen split hashes](https://github.com/HyperGAN/glide-particle-sliders/blob/ab2ac8090476f731b58619c0a62c92fddb0e8e6f/research/goal-A6/data/freeze.json) · [Historical report index](https://github.com/HyperGAN/glide-particle-sliders/blob/3719eace/reports/index.json)

## Recommended recipe

Current five-seed decision pending.

## Native receipts

Current research fits and split-specific scores pending.

## Interaction check

Development selection pending.

## OFF and strength

The archived seed-7 OFF was bit-exact. Current five-seed OFF, monotonicity and live-check results pending.

## Secondary and transfer

The uncertainty concept has its own native teacher, development controls and new held-out rows. Cross-architecture transfer is untested.

## Tried and rejected

The plain readout backend constructs a conditional16 critic. Substituting it for the normalized-v3/residual64 study reference also changes the critic. The v2 critic-shape arm was excluded under the A6 brief. The 9B recurrent steering package is outside scope.

## Open questions

The shipped live-check constructs a plain v1 readout and protocol. A6 records its actual result separately from the research v3 replay on the real encoder.
