# Timing Joint2 training on a single GPU

Use the grouped CUDA checks for fresh Joint2 fits after pinning and testing the final product builds. The change lives in `particle_sliders/joint2_game.py`. It leaves the ParticleGAN engine, training objective, optimizer, draw order, precision and recovery cadence intact. Each fit runs on one card with the same process count as before.

## Full training runs

The table gives the mean elapsed time for one complete fit on each build. Each comparison uses three training seeds on shared 48 GiB RTX A6000 cards. Time saved is the percentage reduction in summed fit times. The median and range give each seed equal weight. These measurements describe the jobs below. A dedicated GPU may behave differently.

| Model | Updates | Stock (s) | Grouped (s) | Time saved | Median by seed | Range by seed | Peak allocated (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Anima Turbo 1.1 | 256 | 2,607.5 | 1,648.1 | 36.8% | 32.1% | 30.9–45.9% | 5.87 → 5.87 |
| YuE2 FTW 4.6B | 128 | 639.2 | 408.4 | 36.1% | 28.7% | 26.1–43.2% | 9.58 → 9.58 |
| Tiny Aya Global | 448 | 2,728.0 | 1,678.5 | 38.5% | 25.5% | 24.4–56.0% | 6.71 → 6.71 |

On Tiny Aya the control for seed 19 spent 3,564.5s in the fit, compared with 2,584.3s and 2,035.0s for seeds 1 and 7. It overlapped other long GPU jobs. This one pair has a large influence on the overall percentage. For a typical run, consider the median and the within-process comparison below.

Across 9 matched pairs, the two builds returned identical metrics for all 2,496 updates, matching final game state and identical tensor bytes at all 36 paired exports. Reopening the exported adapters reproduced all 18 held-out results at strength one. Strength zero reproduced the unadapted model in each case.

Compared with strength zero, the six Anima images changed by 54.0–72.5 levels on average per 8-bit color channel. The six FTW songs changed 69–97 of 100 semantic tokens each. All 6 text replies changed, and 3 of 6 used the requested `Ahoy,` opening in each build. These are repeated seeds on two inputs per model. They check that the sliders still affect outputs. They do not rate the style.

[Per-run timings and digests](evidence/joint2-training-runs.csv) include both arms, the order, device, exact product and core revisions, peak memory and timings. A is the control and B is the candidate. A full-file digest may differ when a format records build provenance. The tensor and state digests compare the learned values. Anima includes the environment in its teacher identity, so the two receipts differ even when the underlying inputs match.

## Where the time went

An update checks critic gradients before its optimizer step, critic parameters afterward, and then does the same for the generator. In the control a Python truth test of each CUDA scalar waits for the GPU. With 2,249 generator leaves and six critic leaves this costs up to 4,510 host reads per Anima update.

The candidate still applies `torch.isfinite` to every participating value. It packs contiguous FP32 tensors on one CUDA device into blocks of at most 1,048,576 values (4 MiB) and checks larger leaves directly. It reduces the Boolean results on the device and reads a single flag per check. This reduces the four checks to four reads in total. The separate scalar loss checks are unchanged. Boolean conjunction is associative, so grouping cannot cause a rounding difference. CPU, mixed-device, mixed-dtype and noncontiguous collections retain the per-tensor path. Missing gradients stay absent.

### Controlling for shared GPU use

A separate test resumed seed 1 at its midpoint and alternated the two implementations within a single training process. Every eight updates contained one ABBA group and one BAAB group in a preselected random order. Each update used exactly one set of checks. The timer includes the entire synchronized update. The table shows total update seconds per arm. Each replay matched every uninterrupted metric and the final state. This test limits the influence of slow changes in other GPU workloads.

| Model | Updates per arm | Stock (s) | Grouped (s) | Time saved | Faster blocks | Median block speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Anima Turbo 1.1 | 64 | 971.6 | 330.2 | 66.0% | 16/16 | 2.49× |
| YuE2 FTW 4.6B | 32 | 250.8 | 77.0 | 69.3% | 8/8 | 3.13× |
| Tiny Aya Global | 112 | 540.8 | 337.4 | 37.6% | 28/28 | 1.60× |

[All timing blocks](evidence/joint2-crossover.csv) list the measured seconds in step order. For each row, sum the four A entries and the four B entries separately. The last column is 100 × (1 − B / A). The median speedup is the median of the A / B ratios. These figures cover updates only. Whole-fit estimates include the other stages below and come from separate, uninterrupted runs.

## What the timers include

Each pair used the same physical GPU, model revision, prepared data, training seed, batch size, precision, schedule and deterministic settings. Each build started in a fresh process. The 0.19.1 runs used `unified_v21`. Of the 75 installed core Python sources, only `joint2_game.py` differed.

* Anima Turbo 1.1 used eight stained-glass pairs with 160 frozen responses. Images were 512 × 512 with ten Euler steps and CFG 1. Activation checkpointing was enabled. Both builds saved recovery state at every update and exported RAW at each quarter. The measurement retained initial, midpoint and final recovery states for comparison.
* YuE2 FTW 4.6B used four paired instrumental continuations with a banjo cue and 13 native semantic histories. Both arms saved RAW and FULL at each quarter.
* Tiny Aya Global used 16 paired replies with a sea-captain cue and 93 frozen observations. Both builds ran 448 updates on the standard 1,024-step schedule, including native probes and four RAW snapshots. The test also captured a midpoint game state for a restart check.

The synchronized update timer includes the first update. The fit timer includes initialization, product checks, updates, ordinary saves, native probes and RAW exports. Anima sums these stages through its native scoped trainer. The music and text timers measure the native fitting call with measurement-only tracing and state hashing removed. YuE2 loads the model inside the fitting call. Anima and Tiny Aya load it beforehand. Teacher preparation, post-fit generation, calibration, search, queue time and downloads are excluded. The separate process wall time includes interpreter startup, model loading and diagnostic work.

Three earlier attempts stopped at the GPU memory reserve, after 14 Anima steps, 92 FTW steps and 365 Tiny Aya steps. Each was restarted from scratch. Every completed metric in these prefixes matched the corresponding uninterrupted run. Only uninterrupted pairs enter the fit totals. The first text crossover verified recovery but exited before saving timing data, so its timing comes from a fresh repeat.

## What was checked

* Matched the underlying inputs, sampled rows, initial values, every returned update metric and final state, including critic, shared bank, optimizers, RNG streams, exposures and row cursors. Verified each RAW tensor's name, shape, dtype, finiteness and exact bytes at the quarter points. The 24 retained pairs of recovery packets matched except for the expected source identities and dependent hashes.
* Started fresh processes for each build and compared the unadapted model and strengths zero and one on two unseen inputs per seed. Reopened PNGs and 48 kHz stereo float WAVs. Compared exact pixels, all 100 semantic audio tokens and every decoded sample per song, reply tokens, completion reasons and next-token logits. Both builds returned identical outputs for a given input, seed and strength.
* Resumed a separate unmodified candidate run for each model from halfway. All remaining updates and final states matched. Image and music used the native FULL checkpoints. Text restored the game state through the native trainer in another process. The text check covered trainer state directly. CLI resume remains untested.
* In separate CPU and CUDA tests, injected NaN, positive infinity and negative infinity at both optimizer boundaries for both players. The two CUDA builds rejected all 12 cases at the same point. A failed update could not be saved, exported or continued. The focused CPU and CUDA suite passed 35 tests. A separate autocast check covered large, finite FP32 values and nonfinite failures under FP16 and BF16. A local snapshot round trip preserved parameter ownership for both critic variants.
* The staged Anima runtime replayed previously saved RAW files with identical pixels. It refused reverse replay, wrong model weights, foreign caches and cross-source scoped ownership. The YuE2 loader checked all four FTW adapters in each arm. Same-build recovery succeeded. Cross-build FULL resume failed before mutating the game.

### Product and suite checks

The installed core passed 1,210 tests with 55 skips. The optional PEFT and HNDL tests were rerun with their supported dependencies (44, 16 and 2 passes). The 37 legacy `textsliders` cases require an older source tree excluded from the shared wheel. Vibe passed 355 tests and the text product checks passed 114. The staged Anima behavior suite passed 782 tests with five skips. The optional Vibe cases were rerun separately (43 passes). The installed Anima checks passed 20 tests. The three offline lock and replay checks used the proposed dependency and predecessor list.

YuE2 passed 144 tests on each build using the matching product metadata. Pairing the candidate with the original model lock and documentation correctly failed three pin checks. The suites used identical test files. Update the product bindings along with the core. These counts describe overlapping suites.

## Short runs on earlier pins

Times below are totals over the listed seeds. Effects count held-out inputs where both builds changed the pixels, audio tokens and waveform, or greedy reply tokens as appropriate. The 16-update screens used four pairs and 80 rows for Anima, the models' own native music targets for YuE2, and the same frozen text exercise for Tiny Aya. Earlier releases are reported separately.

| Model | ParticleGAN | Seeds | Stock (s) | Grouped (s) | Time saved | Effects |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Anima Turbo 1.1 | 0.19.0 | 1, 7, 19 | 661.2 | 402.1 | 39.2% | 6/6 |
| YuE2 3B | 0.18.1 | 1, 7, 19 | 331.8 | 237.5 | 28.4% | 5/6 |
| YuE2 FTW 4.6B | 0.18.1 | 1 | 132.9 | 135.2 | -1.7% | 1/2 |
| Tiny Aya Global | 0.19.0 | 1, 7, 19 | 670.9 | 392.5 | 41.5% | 2/6 |

Both builds left the second song unchanged for YuE2 3B on seed 19 and for the earlier FTW build on seed 1. Both changed only two of six greedy Tiny Aya replies in 16 updates, even though the next-token logits changed on all six. These are failures of the short-run effect check. They are included in the timing totals. On the single short FTW run the whole fit slowed down despite faster updates. Model loading and initialization can outweigh small savings on a cold start.

### Follow-up on the unchanged YuE2 3B song

The 3B model was retested on seed 19 with ParticleGAN 0.19.1 and the standard 128 updates. Regenerating the four training pairs produced the same 13 semantic histories. This is a single targeted pair, separate from the three-seed estimates. The candidate ran first on the same shared GPU. Both the release and update budget differ from the earlier 16-update screen.

| Model | Updates | Stock (s) | Grouped (s) | Time saved |
| --- | ---: | ---: | ---: | ---: |
| YuE2 3B | 128 | 628.2 | 260.9 | 58.5% |

All 128 training updates, four RAW exports, four recovery packets and both reloaded songs matched between builds. Strength one changed 68 and 88 of 100 semantic tokens for the respective inputs. Both waveforms changed. Restarting the grouped build from update 64 matched all remaining updates, both exports and both recovery states.

## Other observations

**Keep Anima activation checkpointing enabled on shared GPUs.** With the grouped checks held fixed, turning it off reduced summed fit time from 398.7s to 305.5s (23.4% saved) over three 16-update pairs. All 48 updates, four exports per pair and six generated pictures matched. Peak allocated memory rose from 5.87 to 17.91 GiB. A separate 256-step attempt ran out of GPU memory on its first update when a second workload started loading. That attempt contributed no timing. Activation checkpointing controls recomputation during backpropagation. It is independent of saving recovery files. No default was changed in these trials.

In a separate Anima test, retaining activations for seven of 28 layers reduced update time by 4.7% in aggregate. The median block improvement was 3.4% and 12 of 16 blocks were faster. Peak allocation reached 8.86 GiB. This missed the exploratory 4% median threshold. The last 128 updates and final state matched.

**Tiny Aya also needs activation checkpointing under its existing memory budget.** Completely disabling it exhausted the 10 GiB allowance in the first update. In a separate crossover, retaining activations in nine of the 36 layers reduced update time by 9.4% (28 of 28 blocks faster). The peak rose from 6.70 to 7.81 GiB. All 224 updates and the final state matched. These short inputs were 375–428 tokens long. The optional policy is a separate Vibe experiment. None of the activation experiments enter the main timing tables.

A separate six-round experiment staged copies of an actual Anima recovery packet before writing. No approach showed a reliable enough improvement to change serialization. The production save path stays intact.

## Reproduce the check and roll out

Build and install the core as described in [development](development.md). Use a pinned CUDA environment with an available GPU lease for the second command. Supply an FP32 RAW safetensors export. This utility measures only two safety checks on clones of the exported tensors.

```sh
CUDA_VISIBLE_DEVICES='' python -m pytest -q packages/particle-sliders-core/tests/test_joint2_finite.py
python scripts/benchmark_joint2_checks.py "$FP32_RAW" --device cuda --rounds 6
```

For a paired fit, use the product revisions in the CSV, reuse the identical frozen inputs with their own valid environment receipts, and run the control and candidate in the recorded order. Verify the checkpoint and replay requirements above before comparing the times. The CSV preserves digests for the measured runs. It omits private model assets and teacher data.

**Keep in-progress jobs on their original pinned build.** Joint2 records the implementation source hash. FULL checkpoints cannot cross builds. For fresh training, pin the reviewed core revision in each product and rebuild its environment. For Anima, refresh the source closure, dependency and converted-model locks and list the previous environment for forward-only RAW playback. Rerun installed-product, resume and playback checks against the actual published pins. The local benchmark used an isolated staged installation. It did not change production pins or publish a release.
