# Judging and selection

| Benchmark | Ledger | Seat | Decision |
|---|---|---|---|
| `test_pool_size.py` | R2-270 | gate | Compare null admissions at the active cutoff before and after `TeacherAdmission` relaxes. |
| `test_anchor_placement.py` | R2-274 | judge | Check that channel placement matters only under a planted label preference. |
| `test_selection_churn.py` | R2-300 | judge | Count changed selections and changed answers separately when rounding a scorer's weights. |

Run from the repository root with the shared Vibe package installed.

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  RESEARCH_METRICS_DIR=/tmp/r2-metrics python -m pytest -qs research/toys/R2
```

The source PRs run at the SHAs in the [ledger](../../../docs/research/ledger/R2.jsonl). The pytest plugin `replay_metrics.py` captures each source toy's returned measurements without changing its assertions. Add its directory to `PYTHONPATH` and use `-p replay_metrics --r2-metrics=/tmp/metrics.json` on a copy of the source test. Full-size runs, five-seed changes and per-seed returns are under [receipts](../../../docs/research/receipts/R2).

## Retained judgments

`retained/audit.py` takes a product, a read-only product clone and a workspace containing the original runs. It reads successful typed judgments, preserves ordered anchors, verifies request and response hashes and joins output files by SHA-256. Historical #251 collections use their frozen rubric and original media. Their typed responses can be verified without access to a canonical provider request. Detailed joins stay on the host. The output contains aggregate measurements and a deterministic digest of the sorted input file manifest. Product commits identify the inspected Git checkout. Recorded historical trials predate those commits.

```sh
python research/toys/R2/retained/audit.py nova \
  --workspace /ml2/particlesliders-working \
  --clone "$HOME/goal-clones/R2/nova-particle-sliders" \
  --output /tmp/r2-retained
```

J1 uses one observation per unordered pair, within one model, state, endpoint and question. Its interval resamples pairs and is descriptive when multiple pairs share an image. J2 counts roles within their actual search, ranking or collection. Missing links leave coverage incomplete. J3 measures distance from the historical decision threshold. J4 estimates an independent-draw null from unique OFF outputs. J5 uses scene-cluster bootstrap intervals for associations and leave-one-scene-out fits for the retained product reference. The Anima reference includes the effect reading in its formula, which limits what its correlation can show about scorer accuracy.
