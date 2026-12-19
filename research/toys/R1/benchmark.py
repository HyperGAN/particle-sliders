"""Common paired-seed reporting for the four planted collection decisions."""
import json
import os
from pathlib import Path
from statistics import mean

SEEDS = (0, 1, 2, 3, 4)


def check(ledger_id, rows, *, oracle_gap, baseline_margin):
    """All four primary scores are oriented so that a larger value is better."""
    metrics = {key: [float(row[key]) for row in rows] for key in rows[0]}
    metrics["seeds"] = list(SEEDS)
    if directory := os.getenv("RESEARCH_METRICS_DIR"):
        path = Path(directory)
        path.mkdir(exist_ok=True, parents=True)
        (path / f"{ledger_id}.json").write_text(json.dumps(metrics, indent=2) + "\n")

    oracle = [row["oracle"] - row["rule"] for row in rows]
    gains = [row["rule"] - row["baseline"] for row in rows]
    assert all(delta >= -1e-10 for delta in oracle), rows
    assert sum(delta <= oracle_gap for delta in oracle) >= 4, rows
    assert all(row["rule"] > row["shuffled"] for row in rows), rows
    assert sum(gain >= baseline_margin for gain in gains) >= 4, rows
    assert mean(gains) >= baseline_margin, rows
