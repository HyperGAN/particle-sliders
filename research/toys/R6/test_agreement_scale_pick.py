"""R6-402: agreement on source-specific unlabeled inputs selects useful merge strength."""
from statistics import mean

import pytest
import torch
from particle_slider_merging.lora import merge

from merge_fixture import Receiver, SEEDS, merge_factors, record
from test_merge_scale import average

pytestmark = pytest.mark.research
GRID = (0.35, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5, 2.0, 3.0)
MAX_ORACLE_GAP = 0.03
MIN_WINS = 4
MIN_IMPROVEMENT = 0.02
SHUFFLED_MARGIN = 0.01


def agreement(host, delta, offset):
    scores = []
    for i, (up, down) in enumerate(host.factors):
        x = host.calibration[(i + offset) % len(host.factors)]
        source = host.predict(x, up @ down)
        candidate = host.predict(x, delta)
        scores.append(((source > 0) == (candidate > 0)).float().mean().item())
    return mean(scores)


def test_agreement_pick(tmp_path):
    rows = []
    for seed in SEEDS:
        host = Receiver(seed)
        reference = average(merge, tmp_path / "scale-reference", host)
        grid = {}
        for gamma in GRID:
            up, down = merge_factors(merge, tmp_path / "grid", host.factors, gamma)
            if gamma == 1:
                assert torch.equal(up, reference[0]) and torch.equal(down, reference[1])
            delta = up @ down
            grid[gamma] = (agreement(host, delta, 0), agreement(host, delta, 1),
                           mean(host.retention(delta)))
        chosen = max(GRID, key=lambda g: grid[g][0])
        shuffled = max(GRID, key=lambda g: grid[g][1])
        oracle = max(GRID, key=lambda g: grid[g][2])
        rows.append(dict(seed=seed, pick=chosen, shuffled_pick=shuffled, oracle_pick=oracle,
                         agreement=grid[chosen][2], shuffled=grid[shuffled][2],
                         oracle=grid[oracle][2], constant=grid[1][2]))
    record("R6-402", rows)
    assert sum(r["oracle"] - r["agreement"] <= MAX_ORACLE_GAP for r in rows) >= MIN_WINS
    assert mean(r["agreement"] - r["constant"] for r in rows) >= MIN_IMPROVEMENT
    assert mean(r["shuffled"] - r["constant"] for r in rows) <= SHUFFLED_MARGIN

