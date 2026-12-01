"""R5-315: one independent source restores consensus rejection in a fully correlated pool.

This checks R5-285/305/309/313/314/315's shared min-consensus and provenance
question. TeacherAdmission operates on scalar scores for individual scenes.
It has no cross-source distribution or consensus operator.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.research
SEEDS = (0, 1, 2, 3, 4)
MAX_BASE_VETO = 0.30
MIN_INDEPENDENT_VETO = 0.80
MAX_DUPLICATE_CHANGE = 0.05
REQUIRED_SEEDS = 4
INDEPENDENT_COST = 0.0


def probability(logits):
    weights = np.exp(logits - logits.max())
    return weights / weights.sum()


def veto(sources, prior):
    pool = np.stack(sources)
    minimum = pool.min(axis=0)
    minimum /= minimum.sum()
    # Measure excess probability over the neutral distribution for the nuisance token.
    mean_excess = pool[:, 1].mean() - prior[1]
    assert mean_excess > 0
    return float(1 - (minimum[1] - prior[1]) / mean_excess)


def test_independent_source():
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        baseline = rng.normal(0, 0.05, 32)
        prior = probability(baseline)

        def source(quirk, cost):
            logits = baseline + rng.normal(0, 0.015, len(prior))
            logits[[0, 1, quirk]] += [1.8, cost, 1.3]
            return probability(logits)

        shared = [source(quirk, 2.2) for quirk in range(2, 6)]
        rows.append([veto(shared, prior), veto(shared + [source(6, INDEPENDENT_COST)], prior),
                     veto(shared + [source(6, 2.2)], prior)])
    data = np.array(rows)
    metrics = dict(zip(("shared", "independent", "duplicate"), data.T.tolist()))
    if output := os.environ.get("RESEARCH_METRICS_DIR"):
        (Path(output) / "R5-315.json").write_text(json.dumps(metrics, sort_keys=True))
    shared, independent, duplicate = np.vstack((data, data.mean(axis=0))).T
    success = ((shared <= MAX_BASE_VETO) & (independent >= MIN_INDEPENDENT_VETO)
               & (abs(duplicate - shared) <= MAX_DUPLICATE_CHANGE))
    assert success[:-1].sum() >= REQUIRED_SEEDS and success[-1], metrics
