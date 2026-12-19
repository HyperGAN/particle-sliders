"""T1-blindspots: doubling stereo side amplitude moves width while five downmixed features stay flat."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from scripts.blindspot_metrics import clip_metrics

pytestmark = pytest.mark.research
SEEDS = range(5)
MIN_WINS = 4
MIN_WIDTH_DB = 5.9
WIDTH_TOLERANCE_DB = 0.01
MONO_TOLERANCE = 1e-8
MONO_FEATURES = ("rms", "centroid", "hi4k", "flatness", "crest")


def test_mono_features_miss_stereo_width():
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        mid = rng.normal(0, 0.1, 16_000)
        side = rng.normal(0, 0.02, len(mid))
        stereo = np.column_stack([mid + side, mid - side])
        wide_side = 2 * side
        wide = np.column_stack([mid + wide_side, mid - wide_side])
        before = clip_metrics(stereo, 16_000)
        after = clip_metrics(wide, 16_000)
        swap = clip_metrics(stereo[:, ::-1], 16_000)
        rows.append(dict(seed=seed, width_db=after["width_db"] - before["width_db"],
                         swap_db=swap["width_db"] - before["width_db"],
                         mono_deltas={k: after[k] - before[k] for k in MONO_FEATURES}))
    if dest := os.getenv("RESEARCH_METRICS_DIR"):
        (Path(dest) / "T1-blindspots.json").write_text(json.dumps({"rows": rows}))
    gains = [r["width_db"] for r in rows]
    assert sum(x > MIN_WIDTH_DB for x in gains) >= MIN_WINS
    assert np.mean(gains) > MIN_WIDTH_DB
    assert np.allclose(gains, 20 * np.log10(2), rtol=0, atol=WIDTH_TOLERANCE_DB)
    assert all(abs(r["swap_db"]) < WIDTH_TOLERANCE_DB for r in rows)
    assert all(abs(d) <= MONO_TOLERANCE for r in rows for d in r["mono_deltas"].values())
