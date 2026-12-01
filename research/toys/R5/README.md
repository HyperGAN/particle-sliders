# R5 collection checks

| Benchmark | Ledger | Seat |
| --- | --- | --- |
| Best-of-option scoring changes the selected feature share. | R5-295 | collection |
| Clean-source dilution changes the binary target response. | R5-278 | collection |

Run with the core and Vibe packages installed, one CPU thread, and an existing
`RESEARCH_METRICS_DIR` to retain per-seed values. The tests under this directory
are opt-in. `capture_metrics.py` observes the original PR tests during replay.

## Replaying a historical measurement

Use the exact PR head, scientific main commit and package versions in the
receipt. For a main run, copy only the recorded test file from the PR head
into a detached main checkout. Use an environment with the core installed
from that checkout. Put this benchmark directory on `PYTHONPATH` and supply
the numeric `R5_PR` for the observer. Run the pytest command in the receipt.
The observer prints the returned metrics during the tests. The
`main-5seed` variant widens only the original loop's seed tuple or module
`SEEDS` tuple from three seeds to five. A failed assertion may end its loop
before the last seed. The receipt names the seeds for which values were
actually returned.

## Retained data

`retained/audit.py` takes a product, the host workspace containing the
recorded runs, a pinned product clone, and an output directory. It reads
existing files and publishes feature summaries. Inventory commit and
runtime input-manifest digests serve different purposes. Reproduce each
product using its inventory receipt. For image summaries the analysis samples
at 128×128, uses saturation-weighted circular hue, mean saturation, brightness
and luminance-gradient edge density. For text, word counts use a half-count
correction for each token versus the remaining words in each reply.
