"""Small menus with known cost and exact probabilities."""

import itertools

import numpy as np
import pytest

from . import stream_caps

pytestmark = pytest.mark.research


@pytest.mark.parametrize("limit,starts,cost", [(1, 18, 35), (2, 18, 36), (3, 17, 35)])
def test_only_buy_through_sixteenth_eligible_scene(limit, starts, cost):
    actions = np.tile([2, 1, 0], (19, 1))
    log = []

    def admit(i):
        log.append((i, None))
        return i != 0

    def buy(i, k):
        assert i != 0
        log.append((i, k))
        return i != 1 or k == 0

    paid = stream_caps.until_full(admit, buy, actions, limit)
    assert len(log) == len(paid) + paid.sum() == cost
    assert len(paid) == starts
    assert not paid[0].any() and paid[1].sum() == limit
    assert (paid[2:].sum(axis=1) == 1).all()
    assert log[-1] == (starts - 1, 2)


def test_keep_every_attempt_when_menu_ends_short():
    actions = np.tile([2, 1, 0], (19, 1))
    for limit in (1, 2, 3):
        log = []
        paid = stream_caps.until_full(
            lambda i: i > 0,
            lambda i, k, log=log: log.append((i, k)) or (i <= 15 and k == 1),
            actions,
            limit,
        )
        assert len(log) == len(set(log)) == paid.sum() == 39
        assert not paid[0].any() and paid[-3:].all()
        assert (paid[1:16].sum(axis=1) == 2).all()


def test_finish_on_first_recovered_scene():
    actions = np.tile([2, 1, 0], (18, 1))
    paid = stream_caps.until_full(
        lambda i: True, lambda i, k: i >= 3 or k == 1, actions, 1
    )
    assert paid.sum() == 19 and paid[0, 1] and not paid[1, 1]


def test_convolution_matches_every_combination_and_short_sets_earn_zero():
    values = [[1, 2, 2, 4], [2, 5], [2, 3, 4]]
    rows = [
        stream_caps.count([(v, 8, 2) for v in group], {"budget": 2}) for group in values
    ]
    assert rows[0]["budgets"]["budget"] == {
        "cap": 2,
        "complete": 3,
        "valid": 24,
        "all": 6,
    }
    expected = [sum(x) for x in itertools.product(*values)]
    for cap in range(16):
        r = stream_caps.pooled(rows, cap)
        assert r["orders"] == len(expected)
        assert r["within"] == sum(v <= cap for v in expected)
