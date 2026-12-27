"""Checks for the active feature experiment and prediction with shared seeds."""

from types import SimpleNamespace

import numpy as np
import pytest

from .. import pixels, summarize
from . import (
    accent,
    accent_parts,
    breadth,
    few_pairs,
    mode_game,
    simulate,
    support,
    support_pilot,
    support_search,
    support_units,
)
from . import support_game as trial
from . import support_readout as read

pytestmark = pytest.mark.research


def test_mask_uses_only_exact_zeros():
    a = np.random.default_rng(43).normal(size=(16, 32, 13))
    original = a.copy()
    w = np.zeros((13, 3))
    w[3] = (1, 0, 1)
    w[5, 1] = 1e-10
    b = support.restrict(a, w)
    np.testing.assert_array_equal(a, original)
    assert np.flatnonzero(support.active(w)).tolist() == [3, 5]
    assert np.array_equal(a @ w, b @ w)
    assert not b[:, :, ~support.active(w)].any()
    with pytest.raises(ValueError, match="invalid map"):
        support.restrict(a, w * np.nan)


def test_weighted_fit_handles_short_or_zero_collections():
    group = SimpleNamespace(ids=np.arange(7))
    assert support.estimate(group, np.arange(4))[1] is None
    group.ids = np.arange(8)
    group.gram = np.broadcast_to(np.eye(13), (8, 13, 13))
    group.products = np.zeros((8, 13, 3))
    np.testing.assert_array_equal(
        support.estimate(group, np.arange(6))[1], np.zeros((13, 3))
    )


@pytest.mark.parametrize("e", pixels.EFFECTS)
def test_active_and_all_inputs_teach_the_same_changes(e):
    source = simulate.DATA
    base = simulate.draw(e, "scarce", 2010000, n=breadth.STREAM)
    t, goal = accent.compound(base)
    choices = trial.estimates(t, goal, source)
    assert choices["weighted"] is choices["unmasked"]
    a, b = choices["weighted"], choices["protected"]
    assert a.checks == b.checks and a.paid == b.paid and a.direction == b.direction
    x, y, scale = support.demonstrate(a.weight)
    old, target, s = trial.teaching.demonstrate(a.weight)
    assert s == scale
    assert np.array_equal(target, y)
    assert np.allclose(x @ a.weight, y)
    assert np.any(old != x)
    _, g, pos, _ = few_pairs.draw(t, 8, source=source)
    earlier = dict(support_search.options(g, pos))[support_search.CHOICE]
    np.testing.assert_array_equal(earlier, support.estimate(g, pos, bounded=False)[1])


@pytest.mark.parametrize("effect", pixels.EFFECTS)
def test_search_measures_both_strengths(effect):
    source = simulate.DATA
    base = simulate.draw(effect, "scarce", 2010001, n=breadth.STREAM)
    t, goal = accent.compound(base)
    boards = (t.test, mode_game.first(source))
    p = pixels.filters(effect)[0]
    weights = np.array(
        [r.weight for r in trial.estimates(t, goal, source).values()] + [p]
    )
    errors = trial.teaching.locked(source).errors(effect, False) * 0.95
    actual = support_search.tests(boards, p, goal - p, weights, errors)
    for row, w in zip(actual, weights, strict=True):
        before = support_pilot.joint(boards, p, goal - p, w)
        after = sum(
            np.asarray(support_pilot.joint(boards, p, goal - p, w + z)) for z in errors
        )
        assert row.tolist() == [2 * before[0], after[0], 2 * before[1], after[1]]
    assert read.score(
        boards, {"effect": effect, "seed": t.seed, "arm": "protected"}, goal
    ) == [1, 1, 1, 0, 1, 1, 1]
    assert accent_parts.decisions(t.test, p, goal - p, p)[1] == 0


def test_alternative_units_change_training_scale_only():
    source = simulate.DATA
    w = pixels.filters("prismatic")[0]
    reference = support.demonstrate(w, source=source)
    for length in support_units.LENGTHS:
        x, y, scale = support_units.demonstrate(source, w, length)
        assert np.allclose(x @ w, y)
        assert np.array_equal((x != 0), (reference[0] != 0))
        assert np.allclose(y / scale, reference[1] / reference[2])
        if length == 13:
            assert np.array_equal(x, reference[0])
            assert np.array_equal(y, reference[1])


def test_preserve_binary_predictions_and_average_each_arms_ten_games():
    n = int(np.prod(read.SHAPE))
    raw = {a: [[i % 2, i, 10 - i]] * n for i, a in enumerate(read.ARMS)}
    result = read.probabilities(raw)
    assert tuple(result) == read.ARMS
    for i, arm in enumerate(read.ARMS):
        assert result[arm].shape == (*read.SHAPE, 3)
        assert np.all(result[arm] == [i % 2, i / 10, (10 - i) / 10])


def test_accuracy_is_required_on_each_edit():
    estimated = np.zeros(read.SHAPE)
    actual = np.zeros(read.SHAPE)
    actual[::2, :8] = 1
    actual[1::2, :8] = -1
    z = read.forecast(actual, estimated)
    assert z["groups"]["pooled"]["inside"] and not z["within_five"]
    assert not any(z["groups"][e]["inside"] for e in pixels.EFFECTS)


def test_mask_gain_requires_learning_improvement_on_clean_examples(monkeypatch):
    # The fixture has a 30-point change in every group. Test the control logic cheaply.
    monkeypatch.setattr(summarize, "SAMPLES", 120)
    rows = {a: np.ones((*read.SHAPE, 7), int) for a in read.ARMS}
    for s in rows.values():
        s[..., 3] = 0
    rows["open_protected"][:, :30, 4:] = 0
    assert not read.tally(rows)["tests"][read.PRIMARY]["credit"]
    rows["open_clean"][:, :30, 4:] = 0
    result = read.tally(rows)
    assert result["tests"][read.PRIMARY]["credit"] and not result["controls"]["both"]
    rows["protected"][0, 0, 3] = 1
    assert not read.tally(rows)["tests"][read.PRIMARY]["credit"]
