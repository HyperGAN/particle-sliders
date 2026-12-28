# Hill climbing teacher selection on CPU

[Findings](../../../docs/research/teacher-construction.md) · [Frozen comparisons](PROTOCOL.md) · [Row data](results/) · [Checksums](SHA256SUMS)

Which 16 matched examples should teach a slider? The score is how often a **single fit** expresses the requested edit on at least 52/64 new scenes, including 8/16 per framing group, with bounded unwanted change. The [protocol](PROTOCOL.md) fixes controls, splits and rejection criteria. This is the original standalone research probe. For the opt-in product feature see [Vibe 0.5.0 and its CPU replay](generation/RELEASE_REPLAY.md).

The [collection follow-up](generation/) tests how to spend a fixed render budget, when to inspect alternatives and when the fast estimate predicts a change in released training.

## Start with the cheap experiments

Run from the repository root. The archive and fast search require no model weights, GPU, network service, private images or PyTorch. Use a fresh environment. The study used CPython 3.12.16, NumPy 2.4.6, Pillow 13.0.0, pytest 9.2.0 and the repository's Vibe 0.4.0 package.

```sh
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
p=research/probes/teacher_hillclimb
m=research.probes.teacher_hillclimb
out=$(mktemp -d)
python -m pip install ./packages/particle-sliders-vibe numpy==2.4.6 pillow==13.0.0 pytest==9.2.0
(cd "$p" && sha256sum -c SHA256SUMS)
python -m pytest -q -p no:cacheprovider "$p" --ignore="$p/test_stock.py" --ignore="$p/generation/test_fuse.py"
```

For a new idea, use development requests only. Edit the candidate grid in [policy.py](policy.py) in a separate checkout or try a different selector on `study.seeds(i, "dev")`. Pass only a `Pool` to the score rule and optional observed grades to the reviewed variant. Never pass the whole synthetic request to a selector. Inspect `lock.json` for the winning path. Reserve new seeds before evaluating a new rule. The tests in this branch are public now.

```sh
python -m "$m.study" dev "$out"
cmp "$out/lock.json" "$p/results/lock.json"
python -m "$m.study" test "$out"
python -m "$m.summarize" test "$out"
python -m "$m.active" develop "$out"
cmp "$out/plans.json" "$p/results/plans.json"
python -m "$m.active" test "$out"
python -m "$m.pixels" "$out"
python -m "$m.confirmation" test "$out"
```

The default reference for all comparisons is the committed `results/` directory. A different output directory never changes a lock. For a separate new study, `study test --lock DIRECTORY` accepts a newly frozen selection. All downstream replays in this branch use the committed choices. The pilot runs informed the design and the clean-only training budgets.

### Replay measurements without training

```sh
python -m "$m.archive"
python -m "$m.transfer" select "$out"
cmp "$out/choices.csv" "$p/results/choices.csv"
python -m "$m.transfer" evaluate "$out"
python -m "$m.active" replay "$out"
python -m "$m.replace" "$out"
python -m "$m.paired" "$out"
python -m "$m.economy" "$out"
python -m "$m.field_study" evaluate "$out"
python -m "$m.explorer" "$out"
for file in "$out"/*; do
  cmp "$file" "$p/results/$(basename "$file")" || break
done
```

Open [the self-contained explorer](results/explorer.html) in a browser after downloading the HTML. It contains the 48 full-image trials. Choose a request and a scene, set the strength, then compare the four learned filters with the target. Raw uses a multiplier of one. Calibrated uses the frozen per-fit multiplier. Error shows four times the absolute channel difference before display clipping. Switching the preview leaves the score unchanged. A missing fit has an empty tile.

`field_study evaluate` uses the saved filter coefficients, reconstructs the held-out drawings, scores each fit and trains the cheap learner on the identical pairs. The explorer replays those same filters and the per-scene dose and spill. The rest of the summaries can be recalculated from CSVs by [test_results.py](test_results.py).

## Repeat the released-game runs

Follow the [core installation instructions](../../../docs/development.md#install-and-run-tests) in the same environment. Use packaged sources. The measured CPU stack used particle-sliders-core 0.20.0, HyperGAN 2.10.0, ParticleGAN 0.20.0, Unified v22, PyTorch 2.13.0 and no EMA. The engine verifies the release digest. GPU visibility stays off. Use the pinned core even on checkouts with a newer release. The [separate version comparison](generation/README.md#replay-the-version-comparison) covers the main drawing tests on 0.20.1. With the fast results already in `$out`, run the following commands. The six shards can also run separately with a single CPU thread each.

```sh
python -m pip install 'particle-sliders-core[test,serialization] @ git+https://github.com/HyperGAN/particle-sliders.git@c575c82f8df8d475bb0134f5f6a67eead574248a#subdirectory=packages/particle-sliders-core' particlegan==0.20.0 torch==2.13.0
python -m pytest -q -p no:cacheprovider "$p"
for i in 0 1 2 3 4 5; do
  python -m "$m.study" stock "$out" --families "$i"
  python -m "$m.active" stock "$out" --family "$i"
  python -m "$m.confirmation" stock "$out" --family "$i"
  python -m "$m.field_control" "$out" --config "$i"
done
python -m "$m.summarize" stock "$out"
python -m "$m.active" summary "$out"
python -m "$m.confirmation" summary "$out"
python -m "$m.field_control" "$out"
cmp "$out/field-lock.json" "$p/results/field-lock.json"
for i in 0 1 2 3 4 5; do
  python -m "$m.field_study" fit "$out" --shard "$i"
done
python -m "$m.field_study" evaluate "$out" --source "$out"
python -m "$m.explorer" "$out" --source "$out"
```

For the original stack compare regenerated files with the same `cmp` loop above. Checksums verify the stored files. Floating-point precision and PNG compression can vary on other platforms.

[Measured CPU times](results/timing.json) sum user and system time including interpreter startup. We timed each module with GNU time. The stock subsets use one process per shard. CPU totals are independent of how many of those processes ran concurrently. Busy-host wall time is not a speed comparison.

## How to read the experiment

| Files | Meaning |
| --- | --- |
| [admission.py](admission.py) and [policy.py](policy.py) | Shared image admission replay, grade handling, scores, framing bonus and one treatment per scene. |
| [toy.py](toy.py), [stock.py](stock.py) and [study.py](study.py) | Four requested sites, four protected channels, two nuisance inputs, balanced panels and two learners. One simulated render costs one unit. |
| [active.py](active.py) | Matched 96-render allocation and separate partial-cost replay. All plans share the same treatment order per request. |
| [pixels.py](pixels.py) | Procedural 64 × 64 drawings and two edits. Training, calibration and test shapes use different angular frequencies. Each new request resamples a finite bank. |
| [field.py](field.py) and [field_control.py](field_control.py) | The stock image game sees only the 16 neutral feature maps and RGB response fields. Settings are selected on clean teachers. |
| [field_study.py](field_study.py) | Full field trial exports and matched fast replay. Each exported row is a 13 × 3 linear filter in the original neutral feature basis. |
| [confirmation.py](confirmation.py) | Independent draws for selective replacement, with identical original slots for unchanged pairs. |
| [summarize.py](summarize.py) | Stratified paired bootstrap on complete requests. Missing fits stay in the denominator for working rate. |
| [archive.py](archive.py), [transfer.py](transfer.py), [replace.py](replace.py), [paired.py](paired.py) and [economy.py](economy.py) | Historical selection, frozen reranking, exploratory replacement, paired preservation and fewer grade lookups. |

`working` uses one common strength for the entire slider, selected on a separate calibration panel. `nominal` scores the raw 1.00 setting. `damage` counts scenes with orthogonal spill above 15% of full target norm. `scenes` counts fully passing scenes. `spent` and `paid_scenes` count starts, each charged four renders in the fixed synthetic study. `cost` in the allocation table counts individual renders. `checks` counts requested individual grades on hard-gated positives and their distinct neutrals, under full review. Clean controls have separate training pairs. They do not compete on cost.

The two fast learners solve fixed small least-squares problems solely for screening. The vector game consumes [1, 8] residuals with a bilinear critic. The image game consumes genuine [1, 3, 64, 64] residuals with the default image penalty. The image adapter and critic each learn 39 coefficients using shared intensity, edge and neighbor features. We decorrelate the inputs using the chosen neutrals and invert this transformation at export. The fast pixel fit uses sufficient statistics. [Direct RGB tests](test_pixels.py) compare that fit, dose and spill to explicit pixel computations. The feature bank can represent both edits and the optional simulated reading looks in regions relevant to the exact effect. Success on this deliberately tractable task cannot establish native diffusion performance.

## Saved Anima images

The public bundle contains scalar measurements and anonymous grades. It omits images, prompts, original paths and reviewer notes. [Pool metadata](results/pools.json) binds each source to its previously recorded prepared-input hash. Running `archive --inputs /path/to/comparison-inputs` with the corresponding private archives also verifies the manifests, image digests, frame schedules and exact scalar table. The public replay reconstructs decisions from saved scores. It cannot regenerate the original AI judgments.

The source receipts cover [cyanotype](../../../docs/formulation-leaderboard/anima-moonprint-cyanotype-teacher-choice.json), [prismatic echoes](../../../docs/formulation-leaderboard/anima-prismatic-motion-echoes-teacher-choice.json), [gravity and sunlight](../../../docs/formulation-leaderboard/anima-gravity-sunlight-teacher-reading.json) and [irises](../../../docs/formulation-leaderboard/anima-iris-teacher-eyewear-inspection.json). We used the historical [matched-scene-v2](https://github.com/HyperGAN/anima-particle-sliders/blob/31f8d4ac993908b3b15f7f8aea5d1243abf300ab/research/vibe-regime/teacher_selection.py) admission rule for this archive. The current shared workflow uses a different policy.

- `scene` is the one-based start position in its pool. `option` is 1–3 for a positive treatment and 0 for its neutral grade. Gaps in [options.csv](results/options.csv) are starts rejected before any positive render. [frames.json](results/frames.json) also includes those starts. The 141 qualifying neutral images and normalized prompts were distinct. We did not establish that every subject was different.
- `original` is the stored OFF reading, `boss` the positive reading. `case` in this CSV is the historical clipped effect weighted by quality. The experimental `case` arm always computes `(ON − OFF) × quality`. `valid` keeps all gates except the minimum absolute positive floor, `eligible` also requires that floor and `kept` identifies the historical training pairs.
- [Choices](results/choices.csv) are frozen before joining B and C. Each individual grade is −1 for unreadable, 0 absent, 1 partial or 2 clear. Three separate batches per reader covered prismatic, cyanotype and gravity together, sunlight separately and irises separately. Within each concept, each session saw a separately shuffled set with neither image roles nor proposal information. The combined A, B and C files represent nine AI sessions. These are new readings of old images. Earlier audits had different references and denominators.
- The [paired audit](results/paired-grades.csv) adds three sessions that saw roles side by side with membership hidden. A match requires recognizable subject, similar pose and a consistent setting while permitting the requested change. Serious drawing defects fail integrity. Match and integrity use 1 for yes, 0 for no and −1 for unreadable. Any unknown in the four required grades prevents a useful vote. All 12 sessions used the same model family. Repeated readings offer sensitivity checks, with no assumption of independent reader errors.

| Effect | Criteria for clear | Typical error |
| --- | --- | --- |
| Prismatic echoes | Both cyan and magenta outlines trail the moving subject | Static colored edges or a duplicate figure |
| Moonprint cyanotype | Photographic monochrome print across subject and background with deep blue shadows, pale middle tones and near-white highlights | Blue objects or a general tint |
| Gravity reversal | Several suspended objects or droplets with evidence of upward motion in a coherent stream | Falling rain or an ambiguous splash |
| Stained-glass sunlight | Jewel-colored panes of transmitted light fall on a receiving surface | A window alone, wall panels or a plain beam |
| Stained-glass irises | Colored panes with dark leading inside anatomical irises | Eyeglasses or ordinary colorful eyes |

These checks are deliberately specific. A different rubric can change the observed ceiling. No feature inferred from the archived grades enters the game. The grade-guided rule uses the selecting reader only.

## Provenance

The protocol was expanded in stages as earlier results exposed limitations. The commit order separates the original hypothesis from subsequent checks.

| Decision | Before evaluating |
| --- | --- |
| Primary comparison | [Plan](https://github.com/HyperGAN/particle-sliders/commit/e92d3d9d68b336641a5a3ae3f645c1e0a674d523), [simulator](https://github.com/HyperGAN/particle-sliders/commit/ea73abe94cb01b994167163c6796b9a5850306f7), [search winners](https://github.com/HyperGAN/particle-sliders/commit/99f1b95337b64791c075dad7fe96914a65cc1719) |
| Archive | [Choices without B or C](https://github.com/HyperGAN/particle-sliders/commit/db93a3ce8159da03e40f7919b0a7c0fc25fc3ea2) |
| New collection budget | [Plan](https://github.com/HyperGAN/particle-sliders/commit/6a056831f4ea699ea02025ca82db1439f929ad28), [stopping rules](https://github.com/HyperGAN/particle-sliders/commit/79c1ceb55632d9d8b090c8aff4f90c42ba26b3eb), [transfer checks](https://github.com/HyperGAN/particle-sliders/commit/00a0410b5567a170c502c8529778008f41e62c63) |
| Exploratory replacement | [Rule](https://github.com/HyperGAN/particle-sliders/commit/b4d882d72442ab390a5bcc609aa96b91680f1670), [paired audit](https://github.com/HyperGAN/particle-sliders/commit/9303aa494caa69c0cbb30515f962b63d456ba3fc), [new training requests](https://github.com/HyperGAN/particle-sliders/commit/7e3b2106377b75ab89aa057ab1634a0e68230d2d), [strength check](https://github.com/HyperGAN/particle-sliders/commit/9a3244546aa418d4ca61a981fa313a75020ef293) |
| Full-image game | [Plan](https://github.com/HyperGAN/particle-sliders/commit/1fb23509857c2852ca3bb7dd38418136c8d3734b), [clean training budget](https://github.com/HyperGAN/particle-sliders/commit/3469300a7e8a0b546fc69e2a2f24bd163d2a155f) |

The full-field fits used the last linked revision. A subsequent audit applied the stated wrong-effect gate to every arm. Factoring drawing parameters out for the viewer left the earlier measurements and previews identical. Compare the raw CSVs before drawing conclusions about a new backend.
