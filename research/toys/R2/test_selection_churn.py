"""R2-300. Quantizing a synthetic scorer changes narrow-margin selections more often than answer groups.

The shipped code has no paired churn evaluator for a quantized scorer.
"""

import numpy as np
import pytest
from benchmark_metrics import record

pytestmark = pytest.mark.research
STEP = 0.02
WINDOW_RATIO = 10.0
CHURN_RATIO = 3.0
SEEDS = range(5)


def test_selection_churn():
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(2000 + seed)
        weight = rng.normal(size=512)
        weight /= np.linalg.norm(weight)
        quant = np.round(weight / STEP) * STEP if STEP else weight
        features = rng.normal(size=(250, len(weight)))
        left, right = np.triu_indices(len(features), 1)
        exact, approx = features @ weight, features @ quant
        margin = exact[left] - exact[right]
        changed = (approx[left] > approx[right]) != (margin > 0)
        error = (approx - exact)[left] - (approx - exact)[right]
        inside = np.abs(margin) <= np.std(error)
        in_rate = float(changed[inside].mean()) if inside.any() else 0.0
        out_rate = float(changed[~inside].mean())
        # Candidates share one of four answers. Ratings within an answer differ less than
        # ratings across answers. An exact conversion is the no-churn control.
        groups = np.repeat(np.arange(4), 16)
        means = np.repeat([0.9, 0.3, -0.3, -0.9], 16)
        selections, answers, control = [], [], []
        for _ in range(200):
            target = means + rng.normal(0, 0.45, len(groups))
            feature = rng.normal(size=(len(groups), len(weight)))
            projected = feature + (target - feature @ weight)[:, None] * weight
            a, b = (int(np.argmax(projected @ w)) for w in (weight, quant))
            selections.append(a != b)
            answers.append(groups[a] != groups[b])
            control.append(a != int(np.argmax(projected @ weight.copy())))
        rows.append(
            {
                "in_rate": in_rate,
                "out_rate": out_rate,
                "selection": float(np.mean(selections)),
                "answer": float(np.mean(answers)),
                "control": sum(control),
            }
        )
    record("R2-300", rows)
    assert all(
        r["in_rate"] > 0 and r["in_rate"] >= WINDOW_RATIO * r["out_rate"] for r in rows
    )
    assert all(
        r["selection"] > 0 and r["selection"] >= CHURN_RATIO * r["answer"] for r in rows
    )
    assert all(r["control"] == 0 for r in rows)
