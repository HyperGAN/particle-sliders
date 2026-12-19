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

The serialized readouts have the same native weight tensor SHA-256, `9c02323a6ed2b5818998b76be06688f05de2e9cc38523b3930f77497b4f8cc2d`. The current cohort uses core 0.15.2 at `ec1161f5d74481be3540cb0dfa63d0e8f8b54e90`, ParticleGAN 0.11.1, model revision `6bda7ab91aeb36dcad6d27828a8871e548c7fc71`, CPU FP32, rank/alpha 8, a 128×4 particle bank and no weight EMA. Each pair of batch sizes uses the same frozen cache per concept. Primary training uses the prior authored-label offset (+1.5 on the preferred logit, −1.5 on the other). Secondary training uses the frozen positive instruction's native teacher logits. [Frozen split hashes](https://github.com/HyperGAN/glide-particle-sliders/blob/ab2ac8090476f731b58619c0a62c92fddb0e8e6f/research/goal-A6/data/freeze.json) · [Historical report index](https://github.com/HyperGAN/glide-particle-sliders/blob/3719eace/reports/index.json)

### Five-seed study references

| Concept and panel | Intended margin gains, seeds 1–5 | Mean | Sample SD |
| --- | --- | ---: | ---: |
| concision, development | 2.4761, 2.3470, 2.2499, 2.3988, 2.1381 | 2.3220 | 0.1316 |
| concision, held-out | 0.3678, 0.3431, 0.3269, 0.3946, 0.3548 | 0.3574 | 0.0256 |
| uncertainty, development | 0.0010, 0.0008, 0.0016, 0.0016, 0.0034 | 0.0017 | 0.0010 |
| uncertainty, held-out | 0.0010, 0.0008, 0.0020, 0.0016, 0.0042 | 0.0019 | 0.0014 |

| Concept | Frozen teacher-cache sha256 | Readout sha256 |
| --- | --- | --- |
| concision | `1379422e30eb014c001f9efa48660cf4ce385393ff481c2f69af13d2ee09f3d6` | `1254b11e8406db3ab4b8b1d24b4be23633ac82eb4f77a7ae9b40098795b56cde` |
| uncertainty | `6b2a5b14ed37b376c459912e48c953e2629f95d0aa99a803c531a205ea1f1bea` | `4e4d4eb530998018f341c9f7b5f90d485d9868949288f3c4152dcfae568eaed3` |

## Recommended recipe

Across the five matched seeds and fresh held-out cases, **nothing beat the default** under the registered decision rule. Retain the published four-way tie. For reproduction, use the arm-04 reference, normalized-v3 residual64 at batch 8, the three rates above, and scalar strength 1. [A6-native-s4-glide-concision-baseline](../ledger/A6.jsonl)

Doubling the batch reduced average held-out concision collateral flips from 9.4 to 2.6 across 16 control and unrelated rows. Its margin advantage was +0.01329 logits against a required +0.03574. It won on only two seeds, and order agreement fell from 3.4 to 2.0 of eight scenarios. This challenger had already missed development qualification. Its identity was frozen for a descriptive paired confirmation before held-out scoring. [A6-native-s4-glide-concision-batch16](../ledger/A6.jsonl) · [Frozen comparison](../receipts/A6/development-freeze.json)

## Native receipts

Each row averages five matched training seeds. S2 denotes development and S4 denotes held-out. No two-factor cell advanced to S3. The numbered seed links include the RAW hash, row logits, strength curve, and separate correctness and unrelated flip counts. Order agreement counts target scenarios out of eight. ECE uses correctness controls.

| Concept | Stage | Arm | Margin gain | Binary gain | Order agreement | Collateral flips | ECE | Margin wins | Strengths, seeds 1–5 | Seed receipts |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| concision | s2 | baseline | 2.3220 | 0.975 | 7.60/8 | 8.40 | 0.5080 | reference | 1, 1, 1, 1, 1 | [1](../receipts/A6/native-s2-glide-concision-baseline-s1.json) · [2](../receipts/A6/native-s2-glide-concision-baseline-s2.json) · [3](../receipts/A6/native-s2-glide-concision-baseline-s3.json) · [4](../receipts/A6/native-s2-glide-concision-baseline-s4.json) · [5](../receipts/A6/native-s2-glide-concision-baseline-s5.json) |
| concision | s2 | batch16 | 2.4755 | 0.900 | 6.40/8 | 0.80 | 0.2591 | 4/5 | 1, 1, 1, 1, 1 | [1](../receipts/A6/native-s2-glide-concision-batch16-s1.json) · [2](../receipts/A6/native-s2-glide-concision-batch16-s2.json) · [3](../receipts/A6/native-s2-glide-concision-batch16-s3.json) · [4](../receipts/A6/native-s2-glide-concision-batch16-s4.json) · [5](../receipts/A6/native-s2-glide-concision-batch16-s5.json) |
| concision | s2 | tuned | 2.3220 | 0.975 | 7.60/8 | 8.40 | 0.5080 | 0/5 | 1, 1, 1, 1, 1 | [1](../receipts/A6/native-s2-glide-concision-tuned-s1.json) · [2](../receipts/A6/native-s2-glide-concision-tuned-s2.json) · [3](../receipts/A6/native-s2-glide-concision-tuned-s3.json) · [4](../receipts/A6/native-s2-glide-concision-tuned-s4.json) · [5](../receipts/A6/native-s2-glide-concision-tuned-s5.json) |
| uncertainty | s2 | baseline | 0.0017 | 0.000 | 7.00/8 | 0.00 | 0.0577 | reference | 1, 1, 1, 1, 1 | [1](../receipts/A6/native-s2-glide-uncertainty-baseline-s1.json) · [2](../receipts/A6/native-s2-glide-uncertainty-baseline-s2.json) · [3](../receipts/A6/native-s2-glide-uncertainty-baseline-s3.json) · [4](../receipts/A6/native-s2-glide-uncertainty-baseline-s4.json) · [5](../receipts/A6/native-s2-glide-uncertainty-baseline-s5.json) |
| uncertainty | s2 | batch16 | 0.0056 | 0.000 | 7.00/8 | 0.00 | 0.0572 | 5/5 | 1, 1, 1, 1, 1 | [1](../receipts/A6/native-s2-glide-uncertainty-batch16-s1.json) · [2](../receipts/A6/native-s2-glide-uncertainty-batch16-s2.json) · [3](../receipts/A6/native-s2-glide-uncertainty-batch16-s3.json) · [4](../receipts/A6/native-s2-glide-uncertainty-batch16-s4.json) · [5](../receipts/A6/native-s2-glide-uncertainty-batch16-s5.json) |
| uncertainty | s2 | tuned | 0.0020 | 0.000 | 7.00/8 | 0.00 | 0.0577 | 4/5 | 1, 1.25, 1.25, 1.25, 1.25 | [1](../receipts/A6/native-s2-glide-uncertainty-tuned-s1.json) · [2](../receipts/A6/native-s2-glide-uncertainty-tuned-s2.json) · [3](../receipts/A6/native-s2-glide-uncertainty-tuned-s3.json) · [4](../receipts/A6/native-s2-glide-uncertainty-tuned-s4.json) · [5](../receipts/A6/native-s2-glide-uncertainty-tuned-s5.json) |
| concision | s4 | baseline | 0.3574 | 0.125 | 3.40/8 | 9.40 | 0.5480 | reference | 1, 1, 1, 1, 1 | [1](../receipts/A6/native-s4-glide-concision-baseline-s1.json) · [2](../receipts/A6/native-s4-glide-concision-baseline-s2.json) · [3](../receipts/A6/native-s4-glide-concision-baseline-s3.json) · [4](../receipts/A6/native-s4-glide-concision-baseline-s4.json) · [5](../receipts/A6/native-s4-glide-concision-baseline-s5.json) |
| concision | s4 | batch16 | 0.3707 | 0.188 | 2.00/8 | 2.60 | 0.4109 | 2/5 | 1, 1, 1, 1, 1 | [1](../receipts/A6/native-s4-glide-concision-batch16-s1.json) · [2](../receipts/A6/native-s4-glide-concision-batch16-s2.json) · [3](../receipts/A6/native-s4-glide-concision-batch16-s3.json) · [4](../receipts/A6/native-s4-glide-concision-batch16-s4.json) · [5](../receipts/A6/native-s4-glide-concision-batch16-s5.json) |
| uncertainty | s4 | baseline | 0.0019 | 0.013 | 7.80/8 | 0.00 | 0.0470 | reference | 1, 1, 1, 1, 1 | [1](../receipts/A6/native-s4-glide-uncertainty-baseline-s1.json) · [2](../receipts/A6/native-s4-glide-uncertainty-baseline-s2.json) · [3](../receipts/A6/native-s4-glide-uncertainty-baseline-s3.json) · [4](../receipts/A6/native-s4-glide-uncertainty-baseline-s4.json) · [5](../receipts/A6/native-s4-glide-uncertainty-baseline-s5.json) |
| uncertainty | s4 | batch16 | 0.0067 | 0.000 | 8.00/8 | 0.00 | 0.0466 | 5/5 | 1, 1, 1, 1, 1 | [1](../receipts/A6/native-s4-glide-uncertainty-batch16-s1.json) · [2](../receipts/A6/native-s4-glide-uncertainty-batch16-s2.json) · [3](../receipts/A6/native-s4-glide-uncertainty-batch16-s3.json) · [4](../receipts/A6/native-s4-glide-uncertainty-batch16-s4.json) · [5](../receipts/A6/native-s4-glide-uncertainty-batch16-s5.json) |

<details><summary>Per-seed metrics and receipt links</summary>

| Concept, stage, arm | Seed / receipt | Margin | Binary gain | Order | Collateral | ECE | Strength | RAW prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| s2 / concision-baseline | [1](../receipts/A6/native-s2-glide-concision-baseline-s1.json) | 2.47610 | 1.0000 | 8/8 | 11 | 0.5756 | 1 | `3d8eeb615f38` |
| s2 / concision-baseline | [2](../receipts/A6/native-s2-glide-concision-baseline-s2.json) | 2.34695 | 1.0000 | 8/8 | 6 | 0.4796 | 1 | `1a0b48c7068e` |
| s2 / concision-baseline | [3](../receipts/A6/native-s2-glide-concision-baseline-s3.json) | 2.24993 | 1.0000 | 8/8 | 2 | 0.4550 | 1 | `12aa99a95a5b` |
| s2 / concision-baseline | [4](../receipts/A6/native-s2-glide-concision-baseline-s4.json) | 2.39883 | 1.0000 | 8/8 | 20 | 0.5955 | 1 | `1ab6617a15b5` |
| s2 / concision-baseline | [5](../receipts/A6/native-s2-glide-concision-baseline-s5.json) | 2.13812 | 0.8750 | 6/8 | 3 | 0.4343 | 1 | `9f5fc90bfd48` |
| s2 / concision-batch16 | [1](../receipts/A6/native-s2-glide-concision-batch16-s1.json) | 2.58655 | 0.9375 | 7/8 | 1 | 0.2508 | 1 | `9e386711fac4` |
| s2 / concision-batch16 | [2](../receipts/A6/native-s2-glide-concision-batch16-s2.json) | 2.44708 | 0.8750 | 6/8 | 1 | 0.2032 | 1 | `23515845105d` |
| s2 / concision-batch16 | [3](../receipts/A6/native-s2-glide-concision-batch16-s3.json) | 2.51507 | 0.8750 | 6/8 | 1 | 0.2373 | 1 | `40b71be9ed82` |
| s2 / concision-batch16 | [4](../receipts/A6/native-s2-glide-concision-batch16-s4.json) | 2.39679 | 0.9375 | 7/8 | 0 | 0.3223 | 1 | `ebdf97990633` |
| s2 / concision-batch16 | [5](../receipts/A6/native-s2-glide-concision-batch16-s5.json) | 2.43179 | 0.8750 | 6/8 | 1 | 0.2819 | 1 | `bf79e26894c4` |
| s2 / concision-tuned | [1](../receipts/A6/native-s2-glide-concision-tuned-s1.json) | 2.47610 | 1.0000 | 8/8 | 11 | 0.5756 | 1 | `3d8eeb615f38` |
| s2 / concision-tuned | [2](../receipts/A6/native-s2-glide-concision-tuned-s2.json) | 2.34695 | 1.0000 | 8/8 | 6 | 0.4796 | 1 | `1a0b48c7068e` |
| s2 / concision-tuned | [3](../receipts/A6/native-s2-glide-concision-tuned-s3.json) | 2.24993 | 1.0000 | 8/8 | 2 | 0.4550 | 1 | `12aa99a95a5b` |
| s2 / concision-tuned | [4](../receipts/A6/native-s2-glide-concision-tuned-s4.json) | 2.39883 | 1.0000 | 8/8 | 20 | 0.5955 | 1 | `1ab6617a15b5` |
| s2 / concision-tuned | [5](../receipts/A6/native-s2-glide-concision-tuned-s5.json) | 2.13812 | 0.8750 | 6/8 | 3 | 0.4343 | 1 | `9f5fc90bfd48` |
| s4 / concision-baseline | [1](../receipts/A6/native-s4-glide-concision-baseline-s1.json) | 0.36782 | 0.0625 | 4/8 | 11 | 0.5858 | 1 | `3d8eeb615f38` |
| s4 / concision-baseline | [2](../receipts/A6/native-s4-glide-concision-baseline-s2.json) | 0.34310 | 0.1875 | 2/8 | 7 | 0.5171 | 1 | `1a0b48c7068e` |
| s4 / concision-baseline | [3](../receipts/A6/native-s4-glide-concision-baseline-s3.json) | 0.32693 | 0.1250 | 3/8 | 8 | 0.5065 | 1 | `12aa99a95a5b` |
| s4 / concision-baseline | [4](../receipts/A6/native-s4-glide-concision-baseline-s4.json) | 0.39458 | 0.1250 | 5/8 | 13 | 0.6045 | 1 | `1ab6617a15b5` |
| s4 / concision-baseline | [5](../receipts/A6/native-s4-glide-concision-baseline-s5.json) | 0.35476 | 0.1250 | 3/8 | 8 | 0.5262 | 1 | `9f5fc90bfd48` |
| s4 / concision-batch16 | [1](../receipts/A6/native-s4-glide-concision-batch16-s1.json) | 0.36362 | 0.2500 | 3/8 | 0 | 0.3954 | 1 | `9e386711fac4` |
| s4 / concision-batch16 | [2](../receipts/A6/native-s4-glide-concision-batch16-s2.json) | 0.32508 | 0.1250 | 1/8 | 2 | 0.3676 | 1 | `23515845105d` |
| s4 / concision-batch16 | [3](../receipts/A6/native-s4-glide-concision-batch16-s3.json) | 0.34978 | 0.1875 | 2/8 | 2 | 0.3958 | 1 | `40b71be9ed82` |
| s4 / concision-batch16 | [4](../receipts/A6/native-s4-glide-concision-batch16-s4.json) | 0.38651 | 0.1875 | 2/8 | 3 | 0.4250 | 1 | `ebdf97990633` |
| s4 / concision-batch16 | [5](../receipts/A6/native-s4-glide-concision-batch16-s5.json) | 0.42867 | 0.1875 | 2/8 | 6 | 0.4706 | 1 | `bf79e26894c4` |
| s2 / uncertainty-baseline | [1](../receipts/A6/native-s2-glide-uncertainty-baseline-s1.json) | 0.00096 | 0.0000 | 7/8 | 0 | 0.0580 | 1 | `c246650ee41f` |
| s2 / uncertainty-baseline | [2](../receipts/A6/native-s2-glide-uncertainty-baseline-s2.json) | 0.00076 | 0.0000 | 7/8 | 0 | 0.0577 | 1 | `6872cc9eafa5` |
| s2 / uncertainty-baseline | [3](../receipts/A6/native-s2-glide-uncertainty-baseline-s3.json) | 0.00161 | 0.0000 | 7/8 | 0 | 0.0574 | 1 | `bb18cfd806df` |
| s2 / uncertainty-baseline | [4](../receipts/A6/native-s2-glide-uncertainty-baseline-s4.json) | 0.00161 | 0.0000 | 7/8 | 0 | 0.0577 | 1 | `ff5cfb1f74b9` |
| s2 / uncertainty-baseline | [5](../receipts/A6/native-s2-glide-uncertainty-baseline-s5.json) | 0.00337 | 0.0000 | 7/8 | 0 | 0.0575 | 1 | `80f0a7e04081` |
| s2 / uncertainty-batch16 | [1](../receipts/A6/native-s2-glide-uncertainty-batch16-s1.json) | 0.00684 | 0.0000 | 7/8 | 0 | 0.0568 | 1 | `559fd69eff8f` |
| s2 / uncertainty-batch16 | [2](../receipts/A6/native-s2-glide-uncertainty-batch16-s2.json) | 0.00700 | 0.0000 | 7/8 | 0 | 0.0571 | 1 | `e485da39c4fc` |
| s2 / uncertainty-batch16 | [3](../receipts/A6/native-s2-glide-uncertainty-batch16-s3.json) | 0.00463 | 0.0000 | 7/8 | 0 | 0.0571 | 1 | `40dcbe5b38ad` |
| s2 / uncertainty-batch16 | [4](../receipts/A6/native-s2-glide-uncertainty-batch16-s4.json) | 0.00399 | 0.0000 | 7/8 | 0 | 0.0572 | 1 | `e06f0b776613` |
| s2 / uncertainty-batch16 | [5](../receipts/A6/native-s2-glide-uncertainty-batch16-s5.json) | 0.00540 | 0.0000 | 7/8 | 0 | 0.0578 | 1 | `945708c22acd` |
| s2 / uncertainty-tuned | [1](../receipts/A6/native-s2-glide-uncertainty-tuned-s1.json) | 0.00096 | 0.0000 | 7/8 | 0 | 0.0580 | 1 | `c246650ee41f` |
| s2 / uncertainty-tuned | [2](../receipts/A6/native-s2-glide-uncertainty-tuned-s2.json) | 0.00095 | 0.0000 | 7/8 | 0 | 0.0578 | 1.25 | `6872cc9eafa5` |
| s2 / uncertainty-tuned | [3](../receipts/A6/native-s2-glide-uncertainty-tuned-s3.json) | 0.00201 | 0.0000 | 7/8 | 0 | 0.0574 | 1.25 | `bb18cfd806df` |
| s2 / uncertainty-tuned | [4](../receipts/A6/native-s2-glide-uncertainty-tuned-s4.json) | 0.00201 | 0.0000 | 7/8 | 0 | 0.0577 | 1.25 | `ff5cfb1f74b9` |
| s2 / uncertainty-tuned | [5](../receipts/A6/native-s2-glide-uncertainty-tuned-s5.json) | 0.00421 | 0.0000 | 7/8 | 0 | 0.0575 | 1.25 | `80f0a7e04081` |
| s4 / uncertainty-baseline | [1](../receipts/A6/native-s4-glide-uncertainty-baseline-s1.json) | 0.00102 | 0.0625 | 7/8 | 0 | 0.0475 | 1 | `c246650ee41f` |
| s4 / uncertainty-baseline | [2](../receipts/A6/native-s4-glide-uncertainty-baseline-s2.json) | 0.00081 | 0.0000 | 8/8 | 0 | 0.0469 | 1 | `6872cc9eafa5` |
| s4 / uncertainty-baseline | [3](../receipts/A6/native-s4-glide-uncertainty-baseline-s3.json) | 0.00204 | 0.0000 | 8/8 | 0 | 0.0468 | 1 | `bb18cfd806df` |
| s4 / uncertainty-baseline | [4](../receipts/A6/native-s4-glide-uncertainty-baseline-s4.json) | 0.00163 | 0.0000 | 8/8 | 0 | 0.0470 | 1 | `ff5cfb1f74b9` |
| s4 / uncertainty-baseline | [5](../receipts/A6/native-s4-glide-uncertainty-baseline-s5.json) | 0.00422 | 0.0000 | 8/8 | 0 | 0.0468 | 1 | `80f0a7e04081` |
| s4 / uncertainty-batch16 | [1](../receipts/A6/native-s4-glide-uncertainty-batch16-s1.json) | 0.00819 | 0.0000 | 8/8 | 0 | 0.0462 | 1 | `559fd69eff8f` |
| s4 / uncertainty-batch16 | [2](../receipts/A6/native-s4-glide-uncertainty-batch16-s2.json) | 0.00810 | 0.0000 | 8/8 | 0 | 0.0466 | 1 | `e485da39c4fc` |
| s4 / uncertainty-batch16 | [3](../receipts/A6/native-s4-glide-uncertainty-batch16-s3.json) | 0.00569 | 0.0000 | 8/8 | 0 | 0.0465 | 1 | `40dcbe5b38ad` |
| s4 / uncertainty-batch16 | [4](../receipts/A6/native-s4-glide-uncertainty-batch16-s4.json) | 0.00467 | 0.0000 | 8/8 | 0 | 0.0465 | 1 | `e06f0b776613` |
| s4 / uncertainty-batch16 | [5](../receipts/A6/native-s4-glide-uncertainty-batch16-s5.json) | 0.00693 | 0.0000 | 8/8 | 0 | 0.0472 | 1 | `945708c22acd` |

</details>

Each RAW hash below is shared by its strength and split replays. Training used 20 independent fits and 10,240 unique stock updates. No saved historical update was repeated.

| Concept and batch | Seed | RAW sha256 |
| --- | ---: | --- |
| concision, batch 8 | 1 | `3d8eeb615f386b3053d23958d35ee9816e8fae056d42fa6b2e6a5829bb08ecb1` |
| concision, batch 8 | 2 | `1a0b48c7068ead1f2e54a704bbb182dc378612fba7c5aea370d9a51b7fef23ad` |
| concision, batch 8 | 3 | `12aa99a95a5b6c706fe18f07eb6becb2cb95c7802cd8936efccef7618f340549` |
| concision, batch 8 | 4 | `1ab6617a15b5b552a1c5cc556d7883de86e09c0c998341a4b5cfaa03221d57b0` |
| concision, batch 8 | 5 | `9f5fc90bfd48da8734d2036d343cdb39dcd59bdc329b0580298914c99b1a706f` |
| concision, batch 16 | 1 | `9e386711fac4f18db6033a8513f53d67c0f838f9f41b1bf91926aa16e120f93d` |
| concision, batch 16 | 2 | `23515845105db0d99ee52dd2dbeebe485142514c18dc4b3a5808f3958e490ff1` |
| concision, batch 16 | 3 | `40b71be9ed82941a1a8eab91b0a08f2d34739bebf2056767a85a507a405a996d` |
| concision, batch 16 | 4 | `ebdf979906334f4e45254bc11cc34e2a3647e293444d45e366add301c09590b3` |
| concision, batch 16 | 5 | `bf79e26894c4a3267367f3c5f25ca3a0405022c86602c9549146c6a48c4ac19f` |
| uncertainty, batch 8 | 1 | `c246650ee41fac6180350259b18c5b06838bf5a3b3b7991e79f68e8f6d3df158` |
| uncertainty, batch 8 | 2 | `6872cc9eafa50516f370a66402e96e04c6be68b8d480f1bfcd5b81a04d527896` |
| uncertainty, batch 8 | 3 | `bb18cfd806dfa00aa51475e8274d448a003bb9c2b735a4dd792d81faf868710e` |
| uncertainty, batch 8 | 4 | `ff5cfb1f74b96d2ca8539f731071abf3dfb02a53400969c88502bd8af5330218` |
| uncertainty, batch 8 | 5 | `80f0a7e04081d922734a8eb67ad1b47504d01a4c1ef69f46494d30218eb2855a` |
| uncertainty, batch 16 | 1 | `559fd69eff8f618ce7f2657248b44e676157440f5230c84ed92bbfdb30face5f` |
| uncertainty, batch 16 | 2 | `e485da39c4fcd13519541da8e0b294d17b5016f9b72596c171bd9477a69bbeab` |
| uncertainty, batch 16 | 3 | `40dcbe5b38adf045f3fcbbee579fc7e75dc69422a639f7da82c8d7847267d239` |
| uncertainty, batch 16 | 4 | `e06f0b7766135e4e979b33e3e04dd3b7b18b293a196dde5c4db6fa9b51c91b8c` |
| uncertainty, batch 16 | 5 | `945708c22acd5d77fd909588febdb545d918f5a542877fe4966d2aab37498425` |

## Interaction check

Neither concept had two development survivors. The scalar search gave the same primary output as strength 1 on all five reference RAWs. The independent batch factor gained +0.01329 logits on the primary held-out rows. There was no qualified combination or component gain to attribute to an interaction.

verdict: n/a (no winner)

## OFF and strength

All 20 independently trained RAWs returned bit-exact native logits at strength zero. Each had nondecreasing intended margin at 0, .5 and 1 on development and held-out rows. The current product strength of 1 was measured on those same RAWs. The constrained search selected 1 for every concision reference seed. On the uncertainty reference it selected 1 on seed 1 and 1.25 on seeds 2–5. Its mean held-out margin advantage over strength 1 was +0.000435 with zero additional collateral flips.

The shipped `glide-particle-sliders live-check` exited 1 on three representative normalized-v3 exports. It constructs the v1 readout and rejects the v3 export with `ValueError: export source/native model identity or RAW selection differs`. A separate research replay attached each verified v3 head to the real frozen encoder. Across four held-out ordered requests per export at strengths 0, .5 and 1, maximum absolute error against public `Glide.decide_batch` probabilities was 0.000000686. All three live OFF paths were bit-exact. The three tests used seed 1 for concision batch 8 and uncertainty batches 8 and 16. [Concision replay](../receipts/A6/native-s4-glide-concision-baseline-s1.json) · [Uncertainty reference](../receipts/A6/native-s4-glide-uncertainty-baseline-s1.json) · [Uncertainty challenger](../receipts/A6/native-s4-glide-uncertainty-batch16-s1.json)

## Secondary and transfer

On uncertainty, batch 16 improved development margin on all five seeds and cleared the other development gates. On held-out rows it improved margin by +0.004776 logits, exceeding the +0.001362 threshold on the mean, with all five paired gains positive. Collateral flips stayed at zero and ECE was .04659 versus .04700. Binary intended-choice gain fell from .0125 at batch 8 to zero at batch 16. That one missing net intended choice across 80 ordered row-by-seed comparisons fails the confirmation rule. These synthetic data test acknowledging uncertainty and answering knowable questions. Refusal is unmeasured. Both concepts share the same encoder and normalized readout. Cross-architecture transfer is untested. [A6-native-s4-glide-uncertainty-batch16](../ledger/A6.jsonl)

## Tried and rejected

| Development comparison versus its baseline | Paired mean margin gain | Required gain | Failed criteria |
| --- | ---: | ---: | --- |
| concision, batch16 | 0.1535 | 0.2322 | consistency, flip, margin |
| concision, tuned | 0.0000 | 0.2322 | margin, ordering |
| uncertainty, batch16 | 0.0039 | 0.0010 | passed all |
| uncertainty, tuned | 0.0004 | 0.0010 | margin |

The postprocessing audit aligned the two order-specific probabilities by content before averaging. On held-out concision at batch 8 this gave order agreement 8/8 by construction and binary gain .3125. Collateral increased from 9.4 to 9.6 flips per seed and ECE stayed .5480. This requires both presentations of each question. It leaves the native pre-aggregation margin unchanged and did not qualify for recommendation. No calibration map was fitted.

The plain readout would substitute a conditional16 critic for residual64. The v2 critic-shape variant, alternative particle geometry, and multi-adapter merge recipes have no native comparison in this study. The 9B recurrent steering package is outside the two-choice adapter scope.

## Open questions

A future product change could dispatch `live-check` by the saved backend and protocol. The research cases contain eight new target scenarios per concept. Evaluation on more domains and more independently authored correctness controls would establish how the observed collateral and calibration tradeoffs generalize. [Reproducible research code](https://github.com/HyperGAN/glide-particle-sliders/tree/cf88359cd6643b53ae22187c044d1aaff5d60679/research/goal-A6)
