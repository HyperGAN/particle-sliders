# Acceptance gate benchmarks

| Test | Decision | Ledger | Seat |
| --- | --- | --- | --- |
| `test_refusal_panel.py` | Flag a concentrated category refusal increase above 0.50 when the reference panel contains a sighted member. | R3-379, R3-349 | Text-generation gate, pending labeled native outcomes |

Run `python -m pytest -q research/toys/R3` with CUDA hidden. Set `RESEARCH_METRICS_DIR` to an existing directory to retain the five per-world, per-seed fire rates. The source replays use 8,000 observations per category. The promoted test keeps that size and uses exact binomial counts, 64 matched draws per seed, and a mixed panel with contamination fractions 0, 0.5 and 1. The original seven-arm panel experiment is recorded in `379-main.json`.

## Source replays

The source PRs contain assertions but do not print their per-seed readouts. `replay_metrics.py` is a pytest observer for these specific files. It reads the source study's own measurements after pytest runs the assertions. Means across repeated draws are computed within each seed. Each receipt records its exact command, source path, raw log hash, environment, head pin and the ParticleGAN version reported by the author when supplied.

To replay a receipt on another host, check out its `repo_sha` in a clean tree and install that tree's core. Use the receipt's exact Python, ParticleGAN, PyTorch and NumPy versions. For a main run, copy the one file at `pr_head_sha:test_file` to the same path. For a `-noguard` replay, also apply the printed diff to that scratch copy. Point `PYTHONPATH` at the directory containing this observer and set `R3_PR` to the PR number. Use the recorded pytest arguments with local executable and JUnit paths. The `R3_METRICS` line is independent of those paths. The raw log also contains runtime and temporary paths, so compare numerical records and JUnit counts between executions.

For a batch re-audit, fetch the recorded head commits into the review clone and run the following in each matching environment. Pass `head` for 0.9.5 and 0.10.1 and `main` for 0.12.0. The verifier creates private detached worktrees, applies the recorded guard diff when needed and checks every original assertion count and metric. All 22 heads share core source tree `b0471b668f016fecb24fc37ce7257de1d28d5592`, the same core build backend and the same package definition.

```sh
env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 \
    nice -n 10 python research/toys/R3/verify_source_receipts.py main /tmp/r3-main-review.json
```

## Policy audits

- `python research/toys/R3/audit_admission.py /path/to/clean/main` runs the shipped `TeacherAdmission` policy on measured-score fixtures. Each slot has one candidate. Relaxation triggers the caller's published reconsideration rule.
- `python research/toys/R3/audit_coherence.py` measures the preregistered 0.80 full-vector cutoff on matched bad, clean and harmless heterogeneous updates. The readout can detect dispersion without telling whether it changes the outcome.
- `readouts.py` represents a reference panel by candidate-minus-reference category vectors. Take the minimum reference rate for each category before median-centering. Applying a minimum to the final scalar statistics gives a different rule. Quoting the mixture ceiling requires the independently known clean disparity.

