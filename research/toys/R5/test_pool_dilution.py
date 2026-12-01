"""R5-278: the fitted response follows the admitted source mixture in a binary-response toy.

This measures composition after admission with fixed source proportions. A scalar
TeacherAdmission cutoff cannot represent the source label or choose that mixture.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.research
SEEDS = (0, 1, 2, 3, 4)
FRACTIONS = (0, 0.10, 0.25, 0.50, 1)
MAX_DEVIATION = 0.10
REQUIRED_SEEDS = 4
SHIFT = 2.0


def sigmoid(logit):
    return 1 / (1 + np.exp(-logit))


def response(seed):
    # Inputs, hard-label draws and training order match the historical mixing arms.
    rng = np.random.default_rng(31000 + seed)
    direction = rng.standard_normal(8)
    direction /= np.linalg.norm(direction)
    base = 1.4 * rng.standard_normal(8)
    x = rng.standard_normal((2000, 8))
    offset = x @ base
    support = rng.random(len(x)) < 0.12
    clean = sigmoid(offset)
    shifted = sigmoid(offset + SHIFT * support * (x @ direction))
    answers = []
    for fraction in FRACTIONS:
        draws = np.random.default_rng(77000 + seed)
        weights = np.zeros(8)
        for _ in range(4):
            probability = np.where(draws.random(len(x)) < fraction, clean, shifted)
            labels = draws.random(len(x)) < probability
            order = draws.permutation(len(x))
            for start in range(0, len(x), 32):
                batch = order[start:start + 32]
                predictions = sigmoid(offset[batch] + support[batch] * (x[batch] @ weights))
                weights -= 0.5 * x[batch].T @ ((predictions - labels[batch]) * support[batch]) / len(batch)
        answers.append(float(weights @ direction / 2))
    return answers


def test_dilution():
    data = np.array([response(seed) for seed in SEEDS])
    metrics = {str(f): values.tolist() for f, values in zip(FRACTIONS, data.T)}
    if output := os.environ.get("RESEARCH_METRICS_DIR"):
        (Path(output) / "R5-278.json").write_text(json.dumps(metrics, sort_keys=True))
    values = np.vstack((data, data.mean(axis=0)))
    expected = values[:, :1] * (1 - np.array(FRACTIONS))
    # The all-clean arm is a null control. Check it separately from the fitted slope.
    success = ((values[:, 0] > 0.30) & (abs(values[:, -1]) < 0.10)
               & (np.max(abs(values - expected), axis=1) <= MAX_DEVIATION))
    assert success[:-1].sum() >= REQUIRED_SEEDS and success[-1], metrics
