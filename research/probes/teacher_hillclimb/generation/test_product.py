"""The cheap checks may be useful together even if each alone misses a gain."""

from itertools import islice

import numpy as np
import pytest

from .. import archive
from . import product, simulate, sparse_game, staged_game, votes
from . import product_readout as scoring

pytestmark = pytest.mark.research


def test_predictors_and_shortage():
    row = {"teachers": "16", "direct": "1", "pilot": "0"}
    assert product.forecast(row, 1) == ["1", "1"]
    row.update(direct="0")
    assert product.forecast(row, 2) == ["2", "0"]
    row.update(teachers="15")
    assert product.forecast(row, 2) == ["0", "0"]
    with pytest.raises(ValueError, match="short"):
        product.forecast({**row, "pilot": "1"}, 1)
    with pytest.raises(ValueError, match="invalid"):
        product.forecast(row, 3)


def test_fixed_examples_and_scaled_forecasts():
    source = simulate.DATA
    old = staged_game.earlier(source)
    design = product.teaching.locked(source)
    photos = product.mode_game.first(source)
    for (task, head, _, w), row, drawings in islice(product.checked(source, 0), 2):
        _, effect, seed, arm, _, _ = head
        before = old[seed, arm.removeprefix("fixed_")]
        assert before["targets_sha256"] == row["targets_sha256"]
        assert before["votes"] == row["votes"]
        assert row["adaptive_pilot"] == before["pilot"]
        assert row["direct"] == before["direct"]
        assert task.scale == 1 and task.fields == design.schedule(w[0], True)[0]
        assert row["multiplier"] == "0.95"
        expected = product.recovery_game.predict(
            (drawings, photos), effect, w[0], 0.95 * design.errors(effect, True)
        )
        assert expected == [int(row[k]) for k in ("direct", "pilot")]


def test_predictions_are_paired_and_frozen():
    for name, columns, digest, n in (
        (product.PLAN, product.COLUMNS, product.FROZEN, 2000),
        (product.STRESS, product.STRESS_COLUMNS, product.SECOND, 3000),
    ):
        path = simulate.DATA / name
        assert archive.digest(path.read_bytes()) == digest
        keys = set()
        for values in votes.records(path, columns):
            row = dict(zip(columns, values, strict=True))
            keys.add((row["seed"], row["arm"]))
            for prefix in ("", "adaptive_") if name == product.PLAN else ("",):
                assert int(row[prefix + "product"]) == int(row["direct"]) * int(
                    row[prefix + "clean"]
                )
                if int(row["teachers"]) < 16:
                    assert row[prefix + "product"] == "0"
        assert len(keys) == n


def test_reuse_requires_both_fixed_arms_and_exact_seed():
    x = np.arange(6.0)
    trainer = sparse_game.Training(lambda a, b, **kwargs: a + b, "fixed_")
    trainer.current = {"arm": "fixed_eight", "reuse": ""}
    expected = trainer(x, x, seed=3)
    trainer.current = {"arm": "fixed_ungraded", "reuse": "fixed_eight"}
    with pytest.raises(ValueError, match="different inputs"):
        trainer(x, x, seed=4)
    with pytest.raises(ValueError, match="different inputs"):
        trainer(x, x * 2, seed=3)
    np.testing.assert_array_equal(trainer(x, x, seed=3), expected)
    with pytest.raises(ValueError, match="missing graded"):
        trainer(x, x, seed=3)


def test_contrasts_include_an_interaction():
    values = {"eight": 1.0, "fixed_eight": 0.6, "ungraded": 0.9, "fixed_ungraded": 0.58}
    results = {k: scoring.change(values, arms) for k, arms in scoring.TESTS.items()}
    assert results["teaching"] == pytest.approx(0.4)
    assert results["both"] == pytest.approx(0.42)
    assert results["interaction"] == pytest.approx(0.08)
    assert results["interaction"] == pytest.approx(
        results["asking"] - results["fixed_asking"]
    )


def test_equivalence_requires_strict_endpoints_and_right_direction():
    assert scoring.eligible(5, 4, (-4.9, 4.9))
    assert not scoring.eligible(5, 4, (-4.9, 5))
    assert not scoring.eligible(5, 4, (-5, 4.9))
    assert not scoring.eligible(4.9, 5, (-1, 1))
    assert not scoring.eligible(5, 0, (0, 1))


def test_paired_error_preserves_ties_and_marks_wrong_changes():
    observed = np.tile([0, 1, -1, 0], (10, 1))
    guess = np.tile([1, 0.5, -1, 0], (10, 1))
    report = scoring.error(observed, guess)
    assert report["game_minus_prediction"]["difference_pp"] == -12.5
    assert report["sign_on_changes"] == 20
    assert report["sign_including_ties"] == 30
    assert report["false_changes"] == 10
