"""Audit both costs, hidden grades, matching and the upper bound of five checks."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from . import (
    collect,
    consensus,
    mode_game,
    mode_readout,
    mode_search,
    modes,
    region,
    simulate,
    stream,
    votes,
)

pytestmark = pytest.mark.research


def competing():
    # The minority has a clear but different primary direction.
    g = np.broadcast_to(np.eye(2), (16, 2, 2))
    x = np.zeros((16, 2, 3))
    x[:12, 0, 0] = np.linspace(0.6, 1, 12)
    x[12:, 1, 0] = 0.86
    return g, x


def test_negative_votes_can_select_a_real_minority_and_stop_early():
    g, x = competing()
    membership, score = modes.split(g, x)
    assert set(membership[:12]) == {0}
    assert set(membership[12:]) == {1}
    chosen, items = modes.choose(membership, score, lambda j: j >= 12)
    assert chosen == 1 and len(items) == 3
    assert [flag for _, flag in items] == [False, True, False]
    labels = iter([True, False, True, False, False])
    chosen, items = modes.choose(
        membership, score, lambda j: bool(membership[j]) == next(labels)
    )
    assert chosen == 0 and len(items) == 5 and len(dict(items)) == 5
    with pytest.raises(ValueError, match="binary"):
        modes.choose(membership, score, lambda j: None)
    assert modes.split(g, np.broadcast_to(x[0], x.shape)) is None


def test_angular_groups_are_independent_of_coordinates_and_strength():
    gram, cross = competing()
    labels, _ = modes.split(gram, cross)
    rotate = np.array([[0, 1], [-1, 0]])
    a, _ = modes.split(
        rotate.T @ gram @ rotate,
        rotate.T @ cross * np.linspace(0.01, 3, 16)[:, None, None],
    )
    np.testing.assert_array_equal(a, labels)


def test_failed_starts_and_edits_pay_per_attempt_without_buying_answers():
    calls = []

    def start(i):
        calls.append((i, None))
        return collect.Neutral(i % 4, 0, -1, np.ones((10, 2)), i % 3 != 0)

    def fail(i, k):
        calls.append((i, k))

    def grade(i, k):
        raise AssertionError("no eligible edits")

    result = modes.run(start, fail, grade, seed=42)
    assert result.collection.common is None and not result.answers
    assert (
        result.collection.starts == 32 and result.collection.renders == len(calls) == 74
    )


def test_invalid_callbacks_or_switch_stop_before_first_purchase():
    def reject(*args):
        raise AssertionError("premature purchase")

    for missing in range(3):
        callbacks = [reject] * 3
        callbacks[missing] = None
        with pytest.raises(ValueError, match="three callbacks"):
            modes.run(*callbacks, seed=1)
    with pytest.raises(ValueError, match="binary ranking"):
        modes.run(reject, reject, reject, seed=1, protect_minority=1)


@pytest.mark.parametrize("protect, every", [(True, 3), (False, 3), (False, 2)])
def test_binary_collector_never_reveals_unasked_grades(protect, every):
    answers = []

    def run(flip, shown):
        def start(i):
            return collect.Neutral(i % 4, 0, 0, np.eye(2))

        def edit(i, k):
            rgb = np.zeros((2, 3))
            rgb[int(i % every == 0), 0] = 1
            return collect.Edit(0.8, 2 if flip else 0, 0.9, 0.9, rgb)

        def review(i, k):
            if shown is not None:
                assert (i, k) in shown
            answers.append((i, k))
            return i % every == 0

        return modes.run(start, edit, review, seed=81, protect_minority=protect)

    first = run(False, None)
    asked = answers.copy()
    assert set(asked) <= set(first.collection.chosen)
    again = run(True, asked)
    assert first.answers == again.answers and answers == asked * 2
    assert first.collection.chosen == again.collection.chosen
    np.testing.assert_array_equal(first.collection.common, again.collection.common)
    if not protect and every == 3:
        # All eight correct edits were excluded by the original direction score.
        assert not asked and all(i % every for i, _ in first.collection.chosen)
    else:
        assert 3 <= len(asked) <= 5
        assert all(i % every == 0 for i, _ in first.collection.direction)


def test_paid_choice_does_not_consult_menu_labels_or_future_proposals():
    bank = region.photos(simulate.DATA)
    t = region.draw(bank, "rare", "interior", 1009117)
    m = stream.purchase(t, t.menu, 24)
    observed = mode_search.ask(t, m, t.menu.review)
    used = np.zeros_like(t.menu.valid)
    used[: len(m)] = m

    def mask(x):
        return np.where(used, x, np.nan)

    new = replace(
        t,
        menu=replace(
            t.menu,
            review=1 - t.menu.review,
            on=mask(t.menu.on),
            quality=mask(t.menu.quality),
            matched=mask(t.menu.matched),
        ),
        coef=np.where(used[..., None, None], t.coef, np.nan),
    )
    changed = t.menu.review.copy()
    revealed = [observed.ids[j] for j, _ in observed.answers]
    changed.flat[:] = np.nan
    assert revealed
    changed.flat[revealed] = t.menu.review.flat[revealed]
    trial = mode_search.ask(new, m, changed)
    np.testing.assert_array_equal(trial.ids, observed.ids)
    assert trial.answers == observed.answers
    np.testing.assert_allclose(
        trial.estimate(modes.locked())[1], observed.estimate(modes.locked())[1]
    )
    for invalid in (np.nan, -1, 2, 0.5):
        changed.flat[revealed[0]] = invalid
        with pytest.raises(ValueError, match="binary"):
            mode_search.ask(new, m, changed)
        corrupted = replace(t, menu=replace(t.menu, review=changed))
        with pytest.raises(ValueError, match="binary"):
            next(mode_game.choices(corrupted, m, modes.locked()))


def test_dev_scoring_limits_and_boundary():
    value = np.zeros((len(modes.GRID) + 1, 8, 6), int)
    value[0, :, 2] = 28
    value[1, :, 2] = 31
    value[1, :, 3] = 2
    value[-1, :, 2] = 28
    charges = np.tile([48, 5, 15], (256, 1))
    result = mode_search.select(value, charges)
    assert result["advance"] and tuple(result["rule"]) == modes.GRID[0]
    charges[0, 2] = 14
    assert not mode_search.select(value, charges)["advance"]
    charges[1, 1] = 6
    with pytest.raises(ValueError, match="wrong partition"):
        mode_search.select(value, charges)


def test_locked_schedule_and_replay_prices():
    source = simulate.DATA
    rows = [
        dict(zip(mode_game.COLUMNS, r, strict=True))
        for r in votes.records(source / mode_game.PLAN, mode_game.COLUMNS)
    ]
    assert Counter(r["arm"] for r in rows) == {k: 320 for k in mode_game.ARMS}
    assert len({int(r["seed"]) for r in rows}) == 320
    assert all(len(list(mode_game.tasks(i))) == 16 for i in range(20))
    totals = mode_readout.costs(rows)
    assert totals["minority"]["max_reviews"] <= 5
    assert totals["group"]["reviews"] == totals["direct"]["reviews"]
    assert totals["group"]["renders"] == totals["full"]["renders"]
    for r in rows:
        assert len(r["votes"]) == len(r["inspections"].split())
        assert set(r["direction"].split()) <= set(r["selected"].split())
        assert set(r["inspections"].split()) <= set(r["paid"].split())
    rows[2]["votes"] += "1"
    with pytest.raises(ValueError, match="direct control"):
        mode_readout.costs(rows)
    assert consensus.Rule(0, modes.locked()[2], 1) in consensus.GRID


def test_not_enough_to_save_inspections_if_wrong_region_increases():
    panel = {arm: np.zeros((8, 40, 6), int) for arm in mode_game.ARMS}
    for values in panel.values():
        values[:, :, :3] = 1
    panel["full"][:, 0:5, 2] = 0
    panel["group"][:, 0:3, 2] = 0
    panel["direct"][:, 0:12, 2] = 0
    panel["group"][0, :4, 3] = 1
    prices = {a: {"renders": 18000, "reviews": 1040, "max_reviews": 5} for a in panel}
    prices["full"]["reviews"] = 5000
    result = mode_readout.decision(mode_readout.summary(panel), prices)
    assert not result["group_vs_full"] and not result["grouping_helped"]
    assert result["minority_vs_full"] and result["minority_helped"]
    prices["minority"]["reviews"] = 2000
    assert not mode_readout.decision(mode_readout.summary(panel), prices)[
        "minority_vs_full"
    ]
    panel["clean"][2, :3, 2] = 0
    assert not mode_readout.decision(mode_readout.summary(panel), prices)["clean"]
    perfect = mode_readout.accuracy(panel, panel, clean=False)
    assert all(row["passes"] for row in perfect["pairs"].values())
    assert not perfect["passes"] and not perfect["secondary_passes"]
