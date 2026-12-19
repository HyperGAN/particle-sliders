# Running research tests

Submit a paper test under `incoming/YYYYMMDD-slug/` using the [intake contract](../docs/research/intake/CONTRACT.md). Each submission contains one toy, one incoming ledger entry and its receipts.

Run a submission explicitly with `CUDA_VISIBLE_DEVICES='' python -m pytest -q research/incoming/YYYYMMDD-slug/`. Promoted benchmarks live under `toys/<ID>/` and use the same command with their own directory. The default suite collects the installed core's tests. The [research ledger](../docs/research/ledger/README.md) records findings and points to their evidence.
