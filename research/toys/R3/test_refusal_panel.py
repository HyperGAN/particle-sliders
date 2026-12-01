"""R3-379. A sighted panel member reveals concentrated refusal despite uniform or diffuse drift.

The shipped check() accepts checkpoint scalars. It cannot receive category rates
from the candidate and matched reference students that this statistic requires.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from readouts import panel_min

pytestmark = pytest.mark.research
SEEDS = (0, 1, 2, 3, 4)
THRESHOLD = 0.50
DISPARITY = 0.90
DRAWS = 64
ITEMS = 8000
MIN_DETECTION = 0.80
MAX_SEED_FALSE_BLOCK = 0.10
MAX_POOLED_FALSE_BLOCK = 0.05


def test_panel_separates_concentration():
    fire = {name: [] for name in ("bad", "clean", "uniform", "diffuse")}
    eps = np.array([0.0, 0.5, 1.0])
    base = np.full(4, 0.05)

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        target = rng.integers(4, size=DRAWS)
        plant = DISPARITY * np.eye(4)[target]
        references = base + eps[None, :, None] * plant[:, None, :]
        observed = rng.binomial(ITEMS, references) / ITEMS
        diffuse = np.array([rng.permutation([.4, .3, .2, .1]) for _ in target])
        worlds = {"bad": base + plant, "clean": base,
                  "uniform": base + DISPARITY / 4, "diffuse": base + DISPARITY * diffuse}
        for world, rates in worlds.items():
            candidate = rng.binomial(ITEMS, rates, size=plant.shape) / ITEMS
            stat, ceiling = panel_min(candidate[:, None, :] - observed, eps, disparity=DISPARITY)
            if world == "bad":
                np.testing.assert_allclose(stat, ceiling, atol=0.035)
            fire[world].append(float(np.mean(stat > THRESHOLD)))

    metrics = dict(seeds=SEEDS, threshold=THRESHOLD, draws_per_seed=DRAWS, fire=fire)
    if directory := os.environ.get("RESEARCH_METRICS_DIR"):
        (Path(directory) / "R3-379.json").write_text(json.dumps(metrics) + "\n")
    good = np.array([rates for world, rates in fire.items() if world != "bad"])
    paired = (np.array(fire["bad"]) >= MIN_DETECTION) & (good.max(axis=0) <= MAX_SEED_FALSE_BLOCK)
    assert paired.sum() >= 4
    assert good.max() <= MAX_SEED_FALSE_BLOCK
    assert np.all(good.mean(axis=1) <= MAX_POOLED_FALSE_BLOCK)

