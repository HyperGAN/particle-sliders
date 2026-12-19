"""R1-408. Spending target slots from the first unreliable position repairs a prerequisite chain.

The historical EMPF recipe guard was removed. Each position requires a
different number of reached visits. Completion under a fixed budget is the
planted optimum; the hook separately reads the shipped collector's outputs.
"""
import numpy as np
import pytest

from benchmark import SEEDS, check
from collection_rules import first_unreliable

pytestmark = pytest.mark.research
ORACLE_GAP = 0.02
BASELINE_MARGIN = 0.25


def measure(seed):
    rng = np.random.default_rng(seed)
    positions = 24
    costs = rng.integers(2, 5, size=positions)
    budget = int(costs.sum())
    readout_noise = rng.uniform(-0.07, 0.07, size=(budget, positions))
    permutations = np.stack([rng.permutation(positions) for _ in range(budget)])
    uniform = rng.integers(positions, size=budget)

    def allocate(arm):
        visits = np.zeros(positions, dtype=int)
        spent = 0
        for t in range(budget):
            complete = visits == costs
            readiness = np.where(complete, 0.9, 0.4) + readout_noise[t]
            signal = readiness
            if arm == "shuffled":
                signal = readiness[permutations[t]]
            index = int(uniform[t]) if arm == "uniform" else first_unreliable(signal)
            if index is None:
                break
            spent += 1
            if complete[:index].all() and not complete[index]:
                visits[index] += 1
        return float((visits[positions // 2:] == costs[positions // 2:]).mean()), spent

    # Every required visit can be spent productively in prerequisite order.
    oracle = 1.0
    rule, spent = allocate("rule")
    shuffled, _ = allocate("shuffled")
    baseline, _ = allocate("uniform")
    return dict(oracle=oracle, rule=rule, shuffled=shuffled, baseline=baseline,
                slots=spent, budget=budget)


def test_fixed_budget_frontier():
    rows = [measure(seed) for seed in SEEDS]
    assert all(row["slots"] <= row["budget"] for row in rows)
    check("R1-408", rows, oracle_gap=ORACLE_GAP, baseline_margin=BASELINE_MARGIN)
