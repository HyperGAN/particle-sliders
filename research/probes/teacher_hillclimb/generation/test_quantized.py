"""Exercise the displayed and floating-point measurements on exact and noisy inputs."""

import csv
from dataclasses import replace

import numpy as np
import pytest

from . import quantized as q

pytestmark = pytest.mark.research


def test_every_export_uses_the_expected_ledger_columns():
    for tag, _ in q.studies():
        with (q.DATA / f"{tag}.csv").open() as f:
            assert next(csv.reader(f)) == list(q.columns(tag)), tag


@pytest.mark.parametrize("effect", q.pixels.EFFECTS)
def test_both_controls_use_the_requested_effect_first(effect):
    task = q.stock.s.draw(effect, "scarce", 109202)
    correct = q.pixels.filters(effect)[0]
    other = q.stock.field_control.wrong_effect(effect)
    for w, expected in ((correct, [64, 0]), (other, [0, 64]), (None, [0, 0])):
        result = q.render(task, w)
        assert result.sum(-1).tolist() == [expected, expected]
    bad = replace(task, test=task.test[::-1])
    with pytest.raises(ValueError, match="wrong drawing"):
        q.render(bad, correct)


def test_display_rounding_and_direct_spill():
    values = np.array([-2, 0.5, 1.5, 2.5, 255, 258]) / 255
    np.testing.assert_array_equal(q.displayed(values), [0, 0, 2, 2, 255, 255])
    task = q.stock.s.draw("prismatic", "null", 117042)
    goal, imitation, _ = q.pixels.filters(task.effect)
    candidate = 0.95 * goal + 0.081 * imitation
    good = q.pixels.passing(*q.pixels.readings(task.test, candidate, goal))
    np.testing.assert_array_equal(q.render(task, candidate)[0, 0], good)


def test_ledger_cannot_be_mixed_with_a_different_model_or_request(tmp_path):
    trial = next(q.stock.panel())
    task, head, _, _ = trial
    w = q.pixels.filters(task.effect)[0]
    with (tmp_path / "game-weights.csv").open("w") as f:
        csv.writer(f).writerows([q.stock.WEIGHTS, [*head, *w.ravel()]])

    def check(model, arm):
        with (tmp_path / "game.csv").open("w") as f:
            csv.writer(f).writerows(
                [
                    q.stock.OUTCOMES,
                    [model, *head[:3], arm, *head[4:], *q.stock.metrics(task, w)],
                ]
            )
        return q.audit(tmp_path, "game", [trial])

    audit = check("stock", "clean")
    assert audit["counts"]["clean"]["displayed"] == 1
    assert not audit["changes"]
    with pytest.raises(ValueError, match="unmatched response"):
        check("packed", "clean")
    with pytest.raises(ValueError, match="unmatched response"):
        check("stock", "balanced")
