"""R1-343. Confidence gates and hindsight replay recover consequential tail contexts.

The historical EMPF recipe guard was removed. This cache-level experiment uses
a finite replay budget and a categorical learner. The shipped collector hook
is exercised separately in test_vibe_collection_hook.py.
"""
import numpy as np
import pytest

from benchmark import SEEDS, check
from collection_rules import admitted

pytestmark = pytest.mark.research
ORACLE_GAP = 0.02
BASELINE_MARGIN = 0.30


def measure(seed):
    rng = np.random.default_rng(seed)
    size, labels = 120, 6
    tail = np.arange(size) >= 40
    truth = rng.integers(labels, size=size)
    initial = rng.integers(labels, size=size)
    reliable = rng.random(size) < 0.72
    teacher = np.where(reliable, truth, (truth + 1) % labels)
    confidence = np.where(reliable, 0.88, 0.28) + rng.uniform(-0.08, 0.08, size)
    # Some successful repairs avert four downstream errors; others avert one.
    cost = np.where(rng.random(size) < 0.35, 4, 1)
    impact = cost + rng.uniform(-0.3, 0.3, size)
    failures = initial != truth
    budget = 18

    def replay(pool, priorities):
        chosen = np.flatnonzero(pool)
        chosen = chosen[np.argsort(-priorities[chosen], kind="stable")[:budget]]
        prediction = initial.copy()
        prediction[chosen] = teacher[chosen]
        return float(np.average(prediction[tail] == truth[tail], weights=cost[tail]))

    # The upper bound spends each visit on a correctable failure, in descending
    # avoided-cost order. Equal-cost contexts have identical marginal utility.
    oracle = replay(tail & reliable & failures, cost)
    signal = confidence
    accepted = tail & failures & admitted(signal)
    shuffled = tail & failures & admitted(rng.permutation(confidence))
    return dict(oracle=oracle, rule=replay(accepted, impact),
                shuffled=replay(shuffled, rng.permutation(impact)),
                baseline=replay(~tail, impact),
                uniform_replay=replay(accepted, rng.random(size)))


def test_student_seeded_hindsight():
    rows = [measure(seed) for seed in SEEDS]
    assert all(row["oracle"] > row["baseline"] for row in rows)
    assert all(row["rule"] > row["uniform_replay"] for row in rows)
    check("R1-343", rows, oracle_gap=ORACLE_GAP, baseline_margin=BASELINE_MARGIN)
