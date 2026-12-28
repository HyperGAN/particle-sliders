from itertools import product

import numpy as np
import pytest

from . import collections_review as review
from . import collections_trial as trial
from . import marginal, readout, render, simulate, standards

pytestmark = pytest.mark.research


def test_jobs_match_unique_subjects_two_prints_and_seed_order():
    jobs = [job for b, e in trial.CELLS for job in trial.jobs(b, e)]
    assert sorted(jobs) == sorted(render.requests("collections", marginal.TINTS))
    assert len(render.collections()) == 256
    assert {render.seed(i) for i, _, _ in jobs} == set(range(1670000, 1670256))
    assert all(render.side(i) == 384 and k == 2 for i, e, k in jobs)
    assert len(set(jobs)) == 512
    assert all(
        len({render.prompt(i, e, 2) for i in render.FOLDS["collections"]}) == 256
        for e in marginal.TINTS
    )


def test_equal_training_seed_and_failed_attempt_retained():
    target = standards.standards(simulate.DATA)["cyan"]
    rows = [
        {
            "block": b,
            "effect": e,
            "target": name,
            "weight": None if name == "median" else target.tolist(),
        }
        for (b, e), name in product(trial.CELLS, trial.METHODS)
    ]
    record = {"level": 0.1, "rows": rows}
    attempts = list(trial.design(record))
    assert len(attempts) == 48
    for i in range(16):
        batch = list(trial.design(record, i))
        assert [c.target for c, _ in batch] == list(trial.METHODS)
        assert [c.complete for c, _ in batch] == [True, False, True]
        assert all(
            list(c.attempts()) == [("direct", None), ("stock", 1680000 + i)]
            for c, _ in batch
        )
        assert batch[0][0].selection == batch[2][0].selection
        np.testing.assert_array_equal(batch[0][1], target)


def fixture():
    checks = {
        fold: {
            e: {str(d): {"working": d == 1.0} for d in readout.DOSES}
            for e in marginal.TINTS
        }
        for fold in review.FOLDS
    }
    predictions = {(b, e, m): True for (b, e), m in product(trial.CELLS, trial.METHODS)}
    records = {
        fold: [
            {
                "block": b,
                "effect": e,
                "target": m,
                "learner": k,
                "visible": 1,
                "passing": 64,
                "other": 0,
                **{f"g{j}": 16 for j in range(4)},
            }
            for (b, e, m), k in product(predictions, ("direct", "stock"))
        ]
        for fold in review.FOLDS
    }
    return records, checks, predictions


def test_joint_requires_same_fit_exact_control_and_correct_dose_on_both_banks():
    rows, checks, predictions = fixture()
    for bank, block in zip(rows.values(), trial.BLOCKS[:2], strict=True):
        for r in bank:
            if (
                r["target"] == "median"
                and r["block"] == block
                and r["learner"] == "stock"
            ):
                r.update(visible=0, passing=51, g1=3)

    def summarize():
        return {e: review.results(rows, checks, predictions, e) for e in marginal.TINTS}

    scores = summarize()
    m = scores["cyan"]["methods"]["median"]
    assert m["stock"]["both"] == 6 and m["stock"]["passes"]
    assert m["stock"]["bank_change"] == {"gained": 1, "lost": 1}
    assert m["stock"]["banks"]["subjects"]["failed_by_group"] == [0, 13, 0, 0]
    assert m["direct_to_game"] == m["fast_to_game"] == {"gained": 0, "lost": 2}
    assert review.decision(scores, "stock", 32) == {
        "wins": 4,
        "losses": 0,
        "checks": True,
        "cheaper": False,
        "stronger": True,
    }
    assert not review.decision(scores, "direct", 32)["stronger"]
    assert review.decision(scores, "stock", 24)["cheaper"]
    assert 31 < scores["cyan"]["change"]["stock"]["loss_upper_pp"] < 32
    rows["heldout"][1]["other"] = 1
    assert not review.decision(summarize(), "stock", 32)["checks"]
    rows["heldout"][1]["other"] = 0
    checks["subjects"]["cyan"]["2.0"]["working"] = True
    assert not review.decision(summarize(), "stock", 32)["stronger"]
    rows["subjects"].pop()
    with pytest.raises(ValueError, match="missing or reordered"):
        summarize()


def test_improvement_and_lower_price_are_separate_claims():
    values = {e: review.results(*fixture(), e) for e in marginal.TINTS}
    values["cyan"]["change"]["stock"]["gained"] = 3
    sepia = values["sepia"]["change"]["stock"]
    sepia.update(gained=0, lost=1)
    decision = review.decision(values, "stock", 24)
    assert decision["checks"] and not decision["stronger"] and not decision["cheaper"]
    sepia.update(gained=1)
    decision = review.decision(values, "stock", 24)
    assert decision["stronger"] and not decision["cheaper"]
