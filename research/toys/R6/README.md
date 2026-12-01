# Merge research fixtures

| Ledger | Shipped seat | Decision measured |
| --- | --- | --- |
| R6-311 | `particle_slider_merging.lora.merge` | Compare strength 1/k with full summation, TIES, DARE and random factors on a tanh receiver. |
| R6-402 | `particle_slider_merging.lora.merge` | Use per-source agreement on held-out unlabeled calibration inputs to select one strength for the rack. |
| R6-403 | `particle_slider_merging.lora.merge` | Estimate factor overlap using deployment inputs, then measure interference on independent inputs. |
| R6-282 | `particle_slider_merging.solver.fit_branch` | Fit an upper projection to probes from the base or adapted lower layer and evaluate both on held-out receiver probes. |

Run the fixtures with main's core and merge companion installed, plus torch, safetensors, scipy and pytest. Set `RESEARCH_METRICS_DIR` to a fresh directory.

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python -m pytest -q research/toys/R6 -p no:cacheprovider
```

## Historical receipts

The original tests do not print their measurements. `replay_history.py` observes the return value of the original seed function during the pytest run. Seeds retain their original order. For #402, metrics keys contain both seed and regime. The three-seed extensions replace the original seed loop with seeds 0 through 4. For #311 only, comparisons to the original tables use the three seeds for which entries exist. Its numerical and ordering assertions also run on the new seeds.

To reproduce a receipt, use its exact test path and SHAs. Create detached worktrees at the source head and scientific main. Install each checkout's core into a separate environment with `--no-deps`. Use ParticleGAN 0.10.1 for a historical head and 0.12.0 for main. For a main run, copy just the named test from the source head into its matching path in the main worktree. From the corresponding worktree run the observer from the R6 ledger checkout. For example, with `R6` pointing at that checkout:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python "$R6/research/toys/R6/replay_history.py" \
    282 packages/particle-sliders-core/tests/test_merging_interference_linearization.py \
    /tmp/R6-282.metrics --junitxml=/tmp/R6-282.xml
```

Append `--five-seeds` for the widened run. The receipt records the measured dependency versions and log hash. JUnit totals and exact metrics can be compared across independent reruns. Wall time, filenames in temporary worktrees and log hashes can differ.

