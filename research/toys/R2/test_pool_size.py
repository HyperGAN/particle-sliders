"""R2-270. The shipped teacher cutoff admits more null maxima at larger K; a K-aware cutoff restores the target."""

import itertools

import numpy as np
import pytest
from benchmark_metrics import record
from particle_sliders_vibe.teacher_admission import TeacherAdmission

pytestmark = pytest.mark.research
SEEDS = range(5)
TOLERANCE = 0.02
POOL_SIZES = (1, 4, 16)
EVALUATIONS = 6000


def test_pool_size(monkeypatch):
    monkeypatch.setenv("SLIDERS_VIBE_TEACHER_BATCH_SIZE", "8")
    gate = TeacherAdmission(0.95)
    # Drive a real unsuccessful measurement batch, including its saved-state transition.
    for index in range(1, 8):
        assert not gate.measure(False, index)
    previous = gate.minimum
    assert gate.measure(False, 8)
    assert gate.state["changes"] == [{"after": 8, "previous": 95, "current": 90}]
    assert gate.minimum == 0.90
    results = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        draws = rng.uniform(size=(EVALUATIONS, max(POOL_SIZES)))
        values = []
        for k in POOL_SIZES:
            maxima = draws[:, :k].max(axis=1)
            # For iid Uniform(0,1), F_max(t)=t**K. Each cutoff is the shipped
            # pre- or post-relaxation minimum. Only this optional transform is synthetic.
            values.append(
                {
                    "k": k,
                    "fixed": float(np.mean(maxima >= previous)),
                    "adjusted": float(np.mean(maxima**k >= previous)),
                    "relaxed": float(np.mean(maxima >= gate.minimum)),
                    "adjusted_relaxed": float(np.mean(maxima**k >= gate.minimum)),
                }
            )
        results.append(values)
    record("R2-270", results)
    assert (
        sum(
            all(a["fixed"] < b["fixed"] for a, b in itertools.pairwise(rows))
            for rows in results
        )
        >= 4
    )
    fixed_means = np.mean(
        [[point["fixed"] for point in rows] for rows in results], axis=0
    )
    assert np.all(np.diff(fixed_means) > 0)
    for rows in results:
        assert rows[0]["fixed"] == rows[0]["adjusted"]
        assert all(abs(r["adjusted"] - (1 - previous)) <= TOLERANCE for r in rows)
        assert all(
            abs(r["adjusted_relaxed"] - (1 - gate.minimum)) <= TOLERANCE for r in rows
        )
        assert all(r["relaxed"] >= r["fixed"] for r in rows)
