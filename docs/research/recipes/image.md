# Image slider recipe

## Scope

Anima Turbo v1.1 at 512², ten Euler steps and CFG 1. The source snapshot is Anima 9f0e1879d6645ca1afdbb56704a156ffa4939dca, which locks shared core f9418834c71c65f85ccddfd9ba501d3741882cbb and ParticleGAN 0.12.0. Historical PG 0.11.1 training is identified below. December 1, 2026.

## Baseline

Use **late-cues RAW192** as the fresh-fit Final Boss comparator. The product sets this recipe for new training. The original published slider used early α 1.15625 on a distinct-Boss metric. Its ten gains were 1.734375 seven times, 1.117708470556506, then 0.578125 twice. For A1, freeze the training recipe and search one constant alpha using working Boss v4. This gives effect credit until the edit reads as a boss, weights it by drawing quality, single intact figure and retained scene color, then discounts repeated designs using both image orders. The full formula is in the pinned product's `lumen_studio/study/working_score.py` and `design_score.py`.

| Component | Released training reference | Finished-output evidence |
| --- | --- | --- |
| Final Boss | G 0.00075, D 0.009, particle 0.03. RAW192, soft foreground 1, background 0.45, 35% explicit cue at the last three positions. Cache `e4e7cdbe6dcb59776835681bfc585baaa63db7811a98880eb20639fb9fdf6e31`. | PG 0.11.1 released RAW, native seed 1 development. Re-selected constant α 1.3828125 gives 20.1904/100. |
| 1990s anime | G 0.000375, D 0.018, particle 0.03. RAW192, cache `3a8a06f616cd1ec93d2671b3758bd4e349e66978c1cfa50b11c12f69ff56f1b5`. | Reference α 1.5, mean matched gain +0.20500 on four earlier confirmation cases. Treat these as development for A1. |

There are no three matched fresh-fit training seeds for either baseline in this audit. The between-seed standard deviations are unmeasured. The board's exact continuation and later portrait fork began at RAW512 and do not define a fresh 192-update comparator.

## Recommended recipe

**Keep the current default.** In the available A1 evidence, nothing beat the default under the three-seed held-out rule. No candidate completed that comparison. This leaves superiority undecided.

| Seat | Setting for the next matched comparison | Evidence and product control |
| --- | --- | --- |
| Targets | Preserve late-cues and the 0.45 default floor at matched rank. Cross floor and rank as an experiment. | A1-378, A1-383 and A1-387, toy scope. Product `--boss-targets late-cues` selects the released field. The current product adapter permits a configurable background floor only up through 0.45. The 0.65/1 comparison needs a separately identified research field. |
| Rates and budget | Keep rates and update count above, same scoped initialization seed and optimizer horizon, RAW only. | `--g-lr`, `--d-lr`, `--particle-lr`, `--steps`; research wrapper `--seed`. |
| Judge and strength | Working Boss for Final Boss, per-case ON−OFF gain for anime. Search α on development only and freeze it on the same RAW. | Product `selection-objective.json`, `training-selection.json` and `confirmation-selection.json`. |

## Native receipts

Retained native fits below all used training seed 1. The eight Boss characters are development for A1. The counts are structural fail / unresolved, independent of the score.

| Development arm | Score /100 | Fail / unresolved | Constant α | RAW SHA-256 |
| --- | ---: | ---: | ---: | --- |
| Released late-cues, 192 updates | 20.1904 | 0 / 2 | 1.3828125 | `9df8182c5af19f87c9c7b9298838f2d084be3dc17e0a761e550055e2cf55c5c4` |
| PG 0.12.0 short late-cues control, 48 | 0.0000 | 1 / 0 | 0.75 | `d2032870430e96540c22e631031509aa0048e77c22ef37cef8a7573bbcfa766c` |
| Late-cues parent, 512 | 33.7349 | 0 / 1 | 1.25 | `d3b828cfa4bccf0c20dc11587ed1080cc3eda2684a424e0079b334ed15e2b377` |
| Exact continuation, 524 total | 37.4246 | 0 / 1 | 1.421875 | `06d30289cd5e0e446cc48459a7bedfba64f897d2307ebfd38ee29aecf459b10d` |
| Portrait-24 warm fork, 704 total | 46.5041 | 0 / 4 | 1.375 | `684a42c45646a74dc6b6438eacea082873cabed50c1635aee1178e797b0876c7` |

The four-case anime RAW is `020cf43bf7f888edab85e09c2f1f3b88bec73869dafa3af0da697bfa58378e09`. A case-level re-read uses the exact PNG bytes. Constant α 2.25 on this same RAW gives +0.19500. All four OFF PNGs match the registered reference. See docs/research/receipts/A1/retained-anime.json.

For the released RAW192, parent, continuation and warm fork, the product scorer recovered all 96 Jev and 64 Mercury decisions per eight-case ranking from the bound requests. The short control had 96/96 Jev and 32/64 Mercury hits. Its published zero recomputes from archived case and pair readings, but a fresh replay from typed responses remains unavailable. See docs/research/receipts/A1/retained-boss.json.

## Interaction check

verdict: n/a (no winner)

Held-out winner gain and the component-alone gains are unmeasured. The CPU matte × width interaction does not supply these values.

## OFF and strength

The historical working-score alphas in the table apply the listed scalar on all ten steps of their own RAW. The product's RAW512 fork parity record also reports eight exact OFF images. This is separate from a new replay on the released RAW192. Strength monotonicity at 0, half the selected α and full α across three fresh training seeds remains unmeasured.

## Secondary and transfer

Klein at cc1aead2140fa9c48d6068b95604bf5a621bd948 provides native training and finished-image rendering. Its checkout lacks a native Vibe host. Supra at 6a30c6eb6ea6583e9a196a6b6b20442f0e1f470d supplies both training and a native Vibe host at 256², so it is the provisional secondary. Anima has no qualified winner to transfer. Supra, Krea2, Iris and MOSS comparisons remain unmeasured.

## Tried and rejected

A1-321 tests whether the surrogate reproduces the existing Final Boss ranking. It cannot select a product recipe. A1-378, A1-383 and A1-387 test foreground weighting in a seeded MLP, without finished images. The 48-update native control failed structure on one character and reports zero. The higher-scoring later continuations have different budgets or targets, unresolved drawings and one training seed. None earns an A1 adoption.

## Open questions

The remaining scientific question is whether a target-floor and rank combination improves both the pre-registered held-out score and the damage checks. The two held-out panels are frozen on the product research branch. New paid judging is capped at $0. Missing readings remain unmeasured.
