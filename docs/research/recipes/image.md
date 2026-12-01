# Image slider recipe

## Scope

Anima Turbo v1.1 at 512², ten Euler steps and CFG 1. The source snapshot is Anima 9f0e1879d6645ca1afdbb56704a156ffa4939dca, which locks shared core f9418834c71c65f85ccddfd9ba501d3741882cbb and ParticleGAN 0.12.0. Historical PG 0.11.1 training is identified below. December 1, 2026.

## Baseline

Use **late-cues RAW192** as the fresh-fit Final Boss comparator. The product sets this recipe for new training. The original published slider used early α 1.15625 on a distinct-Boss metric. Its ten gains were 1.734375 seven times, 1.117708470556506, then 0.578125 twice. For A1, freeze the training recipe and search one constant alpha using working Boss v4. This gives effect credit until the edit reads as a boss, weights it by drawing quality, single intact figure and retained scene color, then discounts repeated designs using both image orders. Use both presentation orders for the repeated-design judgment. Keep the original source-to-target order for teacher admission, which asks whether the target strengthens the intended effect. The full formula is in the pinned product's `lumen_studio/study/working_score.py` and `design_score.py`.

| Component | Released training reference | Finished-output evidence |
| --- | --- | --- |
| Final Boss | G 0.00075, D 0.009, particle 0.03. RAW192, soft foreground 1, background 0.45, 35% explicit cue at the last three positions. Cache `e4e7cdbe6dcb59776835681bfc585baaa63db7811a98880eb20639fb9fdf6e31`. | PG 0.11.1 released RAW, native seed 1 development. Re-selected constant α 1.3828125 gives 20.1904/100. |
| 1990s anime | G 0.000375, D 0.018, particle 0.03. RAW192, cache `3a8a06f616cd1ec93d2671b3758bd4e349e66978c1cfa50b11c12f69ff56f1b5`. | Reference α 1.5, mean matched gain +0.20500 on four earlier confirmation cases. Treat these as development for A1. |

The 101 ranked RAWs have sidecar metadata for 99 seed-1 checkpoints and two seed-2 checkpoints. All matched 192-update Boss rows in the two baseline cache cohorts use seed 1. The eight pre-registered A1 Boss prompt/seed pairs have zero overlaps with the published 12-character panel. See docs/research/receipts/A1/retained-cohort.json. There are no three matched fresh-fit training seeds for either baseline in this audit. The between-seed standard deviations are unmeasured. The board's exact continuation and later portrait fork began at RAW512 and do not define a fresh 192-update comparator.

## Recommended recipe

**Keep the current default.** In the available A1 evidence, nothing beat the default under the three-seed held-out rule. No candidate completed that comparison. This leaves superiority undecided.

| Seat | Comparator setting | Evidence and product control |
| --- | --- | --- |
| Targets | Preserve late-cues and the 0.45 background floor at the released rank. | A1-native-s0-anima-boss-raw192. Product `--boss-targets late-cues` selects the field. |
| Rates and budget | Keep the rates and 192 updates listed above. Match the scoped initialization seed and optimizer horizon. Select RAW weights. | A1-native-s0-anima-boss-raw192 and A1-native-s0-anima-anime-reference192. `--g-lr`, `--d-lr`, `--particle-lr`, `--steps`; research wrapper `--seed`. |
| Judge and strength | Working Boss for Final Boss, per-case ON−OFF gain for anime. Search α on development only and freeze it on the same RAW. | A1-native-s0-anima-boss-raw192 and A1-native-s0-anima-anime-reference192. Product `selection-objective.json`, `training-selection.json` and `confirmation-selection.json`. |

## Native receipts

Retained native fits below all used training seed 1. The eight Boss characters are development for A1. The counts are structural fail / unresolved, independent of the score.

| Development arm | Score /100 | Fail / unresolved | Mean scene recolored | Constant α | RAW SHA-256 |
| --- | ---: | ---: | ---: | ---: | --- |
| Released late-cues, 192 updates | 20.1904 | 0 / 2 | 55.0% | 1.3828125 | `9df8182c5af19f87c9c7b9298838f2d084be3dc17e0a761e550055e2cf55c5c4` |
| PG 0.12.0 short late-cues control, 48 | 0.0000 | 1 / 0 | 22.9% | 0.75 | `d2032870430e96540c22e631031509aa0048e77c22ef37cef8a7573bbcfa766c` |
| Late-cues parent, 512 | 33.7349 | 0 / 1 | 35.2% | 1.25 | `d3b828cfa4bccf0c20dc11587ed1080cc3eda2684a424e0079b334ed15e2b377` |
| Exact continuation, 524 total | 37.4246 | 0 / 1 | 41.8% | 1.421875 | `06d30289cd5e0e446cc48459a7bedfba64f897d2307ebfd38ee29aecf459b10d` |
| Portrait-24 warm fork, 704 total | 46.5041 | 0 / 4 | 29.1% | 1.375 | `684a42c45646a74dc6b6438eacea082873cabed50c1635aee1178e797b0876c7` |

Working-score rows above are recorded in the ledger as A1-native-s0-anima-boss-raw192, A1-native-s0-anima-boss-control48, A1-native-s0-anima-boss-parent512, A1-native-s0-anima-boss-continued524 and A1-native-s0-anima-boss-portraits704.

The four-case anime RAW is `020cf43bf7f888edab85e09c2f1f3b88bec73869dafa3af0da697bfa58378e09`. A case-level re-read uses the exact PNG bytes. Constant α 2.25 on this same RAW gives +0.19500. All four OFF PNGs match the registered reference. The corresponding entries are A1-native-s0-anima-anime-reference192 and A1-native-s0-anima-anime-replay192. See docs/research/receipts/A1/retained-anime.json.

For the released RAW192, parent, continuation and warm fork, the product scorer recovered all 96 Jev and 64 Mercury decisions per eight-case ranking from the bound requests. The short control had 96/96 Jev and 32/64 Mercury hits. Its published zero recomputes from archived case and pair readings, but a fresh replay from typed responses remains unavailable. See docs/research/receipts/A1/retained-boss.json.

## Interaction check

verdict: n/a (no winner)

Held-out winner gain and the component-alone gains are unmeasured. The CPU matte × width interaction does not supply these values.

## OFF and strength

The historical working-score alphas in the table apply the listed scalar on all ten steps of their own RAW. A fresh native GPU replay of the released RAW192 reproduced the certified reference ON image and both stored OFF PNGs (ranger 552242 and smith 552243) byte for byte. All ten effective gains were zero. See docs/research/receipts/A1/native-s0-anima-released-off.json. The historical RAW512 fork separately records eight exact OFF images. A1-native-s0-anima-released-off records this development check. The search trace on the anime RAW contains the half and full reference strengths on the same four cases. The archived 22-point Boss search omits the exact half-strength. See docs/research/receipts/A1/retained-boss-strength.json. The three-seed monotonicity check remains unmeasured.

| Historical development strength | α 0 | Half reference α | Full reference α |
| --- | --- | --- | --- |
| Final Boss, selected working score | 2/2 fresh GPU renders match archived OFF | 0.69140625 unmeasured | 1.3828125, search 28.0967/100 |
| 1990s anime, mean matched gain | no separate scored α0 probe | 0.75, +0.1475 | 1.5, +0.2150 |

All three nonzero anime search observations (including α 2.25 at +0.2400) passed the stored integrity check. On the same RAW and four search cases, the original nine-arm timed comparison found a best early gain of +0.21083 at α 1.0 and best late gain of +0.17500 at α 1.5. Constant α 1.5 scored +0.21500 and was selected. All nine settings passed the recorded structural checks. Each measured ten-step schedule and matched case gain is in docs/research/receipts/A1/retained-anime-schedules.json. Search and independent confirmation means use different cases. See docs/research/receipts/A1/retained-anime.json.

## Secondary and transfer

Klein at cc1aead2140fa9c48d6068b95604bf5a621bd948 provides native training and finished-image rendering. Its checkout lacks a native Vibe host. Supra at 6a30c6eb6ea6583e9a196a6b6b20442f0e1f470d supplies both training and a native Vibe host at 256², so it is the provisional secondary. Anima has no qualified winner to transfer. Supra, Krea2, Iris and MOSS comparisons remain unmeasured.

## Tried and rejected

A1-321 misses the existing Final Boss ordering. FG45 ranks fourth early, and the cue blend ranks fifth at constant strength. A1-378, A1-383 and A1-387 support crossing matte floor and rank in a future native experiment. The current product field accepts background floors only up through 0.45, so higher settings require a separately identified research field. The 48-update native control failed structure on one character and reports zero. The higher-scoring later continuations have different budgets or targets, unresolved drawings and one training seed. None earns an A1 adoption.

## Open questions

The remaining scientific question is whether a target-floor and rank combination improves both the pre-registered held-out score and the damage checks. The two held-out panels are frozen on the product research branch. The current Anima trainer binds both the teacher instructions and the runtime identity. Seven unique Boss/anime teacher manifests recovered from the two campaign archives use a prior runtime. The two baseline manifests match the current teacher instructions. For each concept the stock detector passed all three calibration cases (intact, broken and split). Offline admission recovered 12/12 eligible anime development OFF images and 8/12 Boss images, with four missing Jev responses. See docs/research/receipts/A1/entry-preflight.json. New paid judging and actual spend are $0.
