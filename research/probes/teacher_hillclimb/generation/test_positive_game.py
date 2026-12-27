"""The only targets for this game are the prospectively fixed color maps."""

import numpy as np
import pytest

from . import charts, confirm, positive, positive_game, simulate, standards

pytestmark = pytest.mark.research


def test_every_map_gets_exactly_the_same_game_inputs_and_seeds(monkeypatch):
    def forbidden(*args):
        raise AssertionError("test data, goals and matched pairs are unnecessary")

    monkeypatch.setattr(confirm, "table", forbidden)
    monkeypatch.setattr(confirm, "choices", forbidden)
    monkeypatch.setattr(standards, "standards", forbidden)
    source = simulate.DATA
    estimates = positive.verified(source)
    fields = charts.fields()
    assert len(estimates) == 32
    for i, cell in enumerate(confirm.CELLS):
        data = list(positive_game.training(source, i))
        assert [r.target for r, _ in data] == list(positive.ARMS)
        for (case, examples), (original, _, _, w) in zip(
            data, estimates[i * 4 : i * 4 + 4], strict=True
        ):
            assert (case.block, case.effect) == cell and case.target == original.target
            expected = confirm.Case(*cell, "clean", "exact", ())
            assert list(case.attempts()) == list(expected.attempts())[1:]
            if w is None:
                assert not case.complete and examples is None
            else:
                assert case.complete and len(set(case.choices)) == 16
                x, y = examples
                np.testing.assert_array_equal(x, fields)
                np.testing.assert_allclose(y, fields @ w, rtol=0, atol=1e-15)


def test_missing_map_charges_a_trial_but_cannot_train(monkeypatch):
    missing = positive.Case(*confirm.CELLS[0], "positive", "clear", ())
    monkeypatch.setattr(
        positive_game, "estimates", lambda _: [(missing, "fast", None, None)]
    )
    [(trial, examples)] = positive_game.training(None, 0)
    assert not trial.complete and examples is None
    assert len(list(trial.attempts())) == 3
