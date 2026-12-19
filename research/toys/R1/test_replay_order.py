"""R1-401. Newest-to-oldest replay minimizes forgetting when successive round targets drift.

The historical EMPF recipe guard was removed. A scalar learner starts at the
old optimum and fits each round once. Shipped Vibe order metadata is covered
by the companion hook; this learner is deliberately independent of the game.
"""
import numpy as np
import pytest

from benchmark import SEEDS, check
from collection_rules import descending_rounds

pytestmark = pytest.mark.research
ORACLE_GAP = 0.02
BASELINE_MARGIN = 0.40


def measure(seed):
    rng = np.random.default_rng(seed)
    rounds = np.repeat(np.arange(12), 4)
    targets = np.repeat(np.cumsum(rng.uniform(0.12, 0.25, 12)), 4)

    def old_score(order):
        weight = 0.0
        for index in order:
            weight += 0.15 * (targets[index] - weight)
        return -(weight ** 2)

    # Later visits receive larger coefficients in the final weight. Pairing
    # them with smaller nonnegative targets minimizes squared forgetting.
    optimal = np.argsort(-targets, kind="stable")
    signal = rounds
    return dict(oracle=old_score(optimal), rule=old_score(descending_rounds(signal)),
                baseline=old_score(np.arange(len(rounds))),
                shuffled=old_score(descending_rounds(rng.permutation(rounds))))


def test_correlated_round_drift():
    rows = [measure(seed) for seed in SEEDS]
    assert all(row["oracle"] <= 0 and row["baseline"] < row["shuffled"] for row in rows)
    check("R1-401", rows, oracle_gap=ORACLE_GAP, baseline_margin=BASELINE_MARGIN)
