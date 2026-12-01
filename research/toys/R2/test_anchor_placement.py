"""R2-274. Placing a convention in a more heavily weighted label channel closes more of the synthetic judge's accuracy gap.

The product constructs typed questions but has no local implementation of the provider's channel weights.
"""

import numpy as np
import pytest
from benchmark_metrics import record

pytestmark = pytest.mark.research
SEEDS = range(5)
MIN_GAP = 0.50
MIN_SEEDS = 4
LABEL_WEIGHT = 0.75


def test_anchor_placement():
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(11000 + seed)
        signal = rng.normal(size=4000)
        truth = signal < 0
        # The neutral control has exchangeable readouts and equal channel weights.
        shared = signal + rng.normal(0, 0.35, size=len(signal))
        label = shared
        definition = signal + rng.normal(0, 1.0, size=len(signal))

        def closures(weight, label, definition, truth=truth):
            acc = lambda score: np.mean((score > 0) == truth)
            before = acc(weight * label + (1 - weight) * definition)
            label_acc = acc(-weight * label + (1 - weight) * definition)
            def_acc = acc(weight * label - (1 - weight) * definition)
            return float((label_acc - def_acc) / (1 - before))

        rows.append(
            {
                "gap": closures(LABEL_WEIGHT, label, definition),
                "neutral": closures(
                    0.5, shared, signal + rng.normal(0, 0.35, len(signal))
                ),
            }
        )
    record("R2-274", rows)
    assert sum(r["gap"] > MIN_GAP for r in rows) >= MIN_SEEDS
    assert np.mean([r["gap"] for r in rows]) > MIN_GAP
    assert all(abs(r["neutral"]) < 0.05 for r in rows)
