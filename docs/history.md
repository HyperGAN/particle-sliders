# History and retained evidence

Current usage lives in the [product repositories](products.md). Current shared
contracts are listed in the [documentation index](README.md).
For current inference comparisons, use [scheduled slider strength](strength-schedules.md).

The repository grew from Concept Sliders through embedded image, audio and text
experiments into a shared core. Older model instructions, release cards,
scoreboards and proposals described different code and objectives. They are
available at immutable revisions rather than presented as current guidance:

| Historical source | Use |
|---|---|
| [Pre-cleanup tree, `ba51374`](https://github.com/HyperGAN/particle-sliders/tree/ba513741b7d4be93d049c4e1d88168f86c41e783) | Full old docs, `MUSIC3.md`, `SCORING.md`, `LM-SCORING.md`, experiment notes and integration proposals |
| [Core 0.13.0, `285180e`](https://github.com/HyperGAN/particle-sliders/tree/285180ed9813f12e912bb6bce6bada00496fd19a) | Embedded model modules, old installed namespaces and their original loaders |
| [Archived model bindings](https://github.com/HyperGAN/particle-sliders/tree/51da76572cf1417d7f0f4ad95c00b4b869807e4f/legacy/model-bindings/core-0.13.0) | Replaced binding source retained for provenance |
| [T1-goodhart](https://github.com/HyperGAN/particle-sliders/blob/9c43637873c36b17a7628896533237c5ef0f05a6/scratchpad/goodhart.md) | Effect and purity scores can reward noise or near-silence. 0 proposed for archival, 1 retained in place. |
| [T1-blindspots](https://github.com/HyperGAN/particle-sliders/blob/9c43637873c36b17a7628896533237c5ef0f05a6/scratchpad/blindspots.md) | Mono summaries hide stereo width. 0 proposed for archival, 1 retained in place. |
| [T1-leakage](https://github.com/HyperGAN/particle-sliders/blob/9c43637873c36b17a7628896533237c5ef0f05a6/scripts/check_slider_gate.py) | Historical calibration of the symmetric Music 3 LM gate. read-only gate source. |
| [T1-unipolar](https://github.com/HyperGAN/particle-sliders/blob/9c43637873c36b17a7628896533237c5ef0f05a6/docs/unipolar-gan-sweep/scoreboard.json) | Paired legacy coverage sweep over rates, architecture and historical game variants. 7 proposed for archival, 0 retained in place. |
| [T1-gan-stability](https://github.com/HyperGAN/particle-sliders/tree/9c43637873c36b17a7628896533237c5ef0f05a6/analysis/gan_bcap) | Paired failure checks, source identities and convergence studies. 9 proposed for archival, 79 retained in place. |
| [T1-mmd](https://github.com/HyperGAN/particle-sliders/tree/9c43637873c36b17a7628896533237c5ef0f05a6/analysis/gan_bcap/mmd_game_20260905) | Distribution benchmarks and scorecard comparability. 6 proposed for archival, 37 retained in place. |
| [T1-yue2](https://github.com/HyperGAN/particle-sliders/tree/9c43637873c36b17a7628896533237c5ef0f05a6/analysis/yue2_uni16_1200_20260917) | Routed adapter, LR, catalog and distillation studies. 77 proposed for archival, 3 retained in place. |
| [T1-audio-selection](https://github.com/HyperGAN/particle-sliders/tree/9c43637873c36b17a7628896533237c5ef0f05a6/analysis/slider_selection) | Render scoring, listening tools and adversarial probes. 5 proposed for archival, 6 retained in place. |
| [T1-listening-studies](https://github.com/HyperGAN/particle-sliders/tree/9c43637873c36b17a7628896533237c5ef0f05a6/analysis/uni16_release_audit_20260914) | Music 3 release audits, fresh seeds, listening protocol and studio studies. 88 proposed for archival, 25 retained in place. |
| [T1-harness](https://github.com/HyperGAN/particle-sliders/blob/9c43637873c36b17a7628896533237c5ef0f05a6/tests/conftest.py) | Root suite fixture and isolated RNG tests. 1 proposed for archival, 2 retained in place. |
| [T1-formulations](https://github.com/HyperGAN/particle-sliders/tree/9c43637873c36b17a7628896533237c5ef0f05a6/docs/formulation-leaderboard) | Historical bipolar and unipolar game comparisons. 12 proposed for archival, 2 retained in place. |
| [T1-tf-leak](https://github.com/HyperGAN/particle-sliders/tree/9c43637873c36b17a7628896533237c5ef0f05a6/docs/tf-leak) | Caption and tempo confounding in Music 3 transformer fields. 6 proposed for archival, 0 retained in place. |
| [T1-reward-game](https://github.com/HyperGAN/particle-sliders/tree/9c43637873c36b17a7628896533237c5ef0f05a6/analysis/reward_game_v1_20260908) | Historical confirmation, cached estimates and research campaigns. 26 proposed for archival, 19 retained in place. |
| [T1-recovery](https://github.com/HyperGAN/particle-sliders/blob/9c43637873c36b17a7628896533237c5ef0f05a6/tests/test_attempt_archive_commit.py) | Atomic archives, retry, package and adapter lifecycle. 0 proposed for archival, 9 retained in place. |
| [T1-lm-exams](https://github.com/HyperGAN/particle-sliders/tree/9c43637873c36b17a7628896533237c5ef0f05a6/docs/lm-2d-scoreboard) | Pair exams, adversarial LM toys, leftover axes and compiled scoreboards. 100 proposed for archival, 19 retained in place. |
| [T1-music-operations](https://github.com/HyperGAN/particle-sliders/blob/9c43637873c36b17a7628896533237c5ef0f05a6/tests/test_music3_sweep_owner.py) | Music 3 campaign ownership and cache regressions. 0 proposed for archival, 4 retained in place. |
| [T1-music-arm-b](https://github.com/HyperGAN/particle-sliders/blob/9c43637873c36b17a7628896533237c5ef0f05a6/tests/test_music_arm_b.py) | Historical trainer and YAML checks. 5 proposed for archival, 2 retained in place. |
| [T1-product-bindings](https://github.com/HyperGAN/particle-sliders/blob/9c43637873c36b17a7628896533237c5ef0f05a6/tests/test_anima_slider.py) | Embedded model binding and dummy-host tests. 9 proposed for archival, 0 retained in place. |
| [T1-geometry](https://github.com/HyperGAN/particle-sliders/tree/9c43637873c36b17a7628896533237c5ef0f05a6/docs/2d-analysis) | 2-D and 3-D fields and dated transfer studies. 127 proposed for archival, 3 retained in place. |
| [T1 file-by-file proposal](research/receipts/T1/archive-proposal.tsv) | Decisions for all 690 tracked legacy paths at the snapshot. Each path resolves at the revision used in the family links. |

Old checkpoints keep their original source, environment, model, data, optimizer,
step count and metric identity. A current API name or matching tensor shape does
not make an old training checkpoint portable. Do not edit source hashes to force
a restore. Render or score saved raw checkpoints when adding a missing
measurement; completed training does not need to be repeated.

## What remains in the tree

- JSON receipts, figures, audio and other captured evidence are retained as
  recorded. Their presence is not a current default or a new quality claim.
- [The November 6 architecture audit](https://github.com/HyperGAN/particle-sliders/tree/51da76572cf1417d7f0f4ad95c00b4b869807e4f/docs/audits/implicit-state-machines-20261106)
  records findings at that date. Subsequent fixes make some findings historical;
  use current contracts and code for present behavior.
- [The archived documentation and source inventory](https://github.com/HyperGAN/particle-sliders/tree/51da76572cf1417d7f0f4ad95c00b4b869807e4f/docs) contains the original source inventory and parameter-search validation receipts.
- [Legacy sweep ownership](execution/sweep-owner-recovery.md) documents a retained
  script's process and recovery rules.
- `hub-formulation-uni16-gan.md` and `hub-native-usage.md` remain unchanged because
  the historical `scripts/publish_music3_hub_20260909.py` reads them as publishing
  inputs. They describe their historical cohort, not current usage.
- Excluded native source and research README files remain with their original
  code. Reproduce a historical workflow from its full pinned checkout, including
  its matching documentation and test suite.

The documentation cleanup removes superseded prose, not captured training
sources, full/raw checkpoints, experiment measurements or license attribution.
Historical references to EMA or older selection metrics describe those runs;
current training uses raw weights with EMA disabled. Old results are not
relabelled as the current search objective.
