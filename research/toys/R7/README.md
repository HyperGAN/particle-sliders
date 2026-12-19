# Paired CPU adapter benchmarks

| Ledger | Seat | Experiment |
| --- | --- | --- |
| R7-221 | Architecture | Fit rank-one adapters at both candidate layers and compare extent and separability picks on held-out responses. |
| R7-224 | Strength | Rank a saved adapter's budget-eligible strengths and measure loss on a capability withheld from selection. |
| R7-242 | Diagnostic (gate) | Compare a native weight delta's first-order prediction with its realized displacement as scale grows. |
| R7-254 | Targets | Fit adapters to frozen teacher pairs after diagnosed, common-mean, sharp-axis or contrastive-covariance nuisance removal. |

Run with one CPU thread and `CUDA_VISIBLE_DEVICES='' python -m pytest -q research/toys/R7`. Setting `RESEARCH_METRICS_DIR` writes each experiment's per-seed measurements as JSON.
