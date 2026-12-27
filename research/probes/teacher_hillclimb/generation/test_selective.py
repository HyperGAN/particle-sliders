"""Earlier answers may justify a stop, later ones must stay hidden."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from . import graded, menu
from . import selective as q
from . import selective_readout as readout

pytestmark = pytest.mark.research


def groups(first, gap=0.01):
    group = (np.arange(q.N) >= first).astype(int)
    z = np.empty(0)
    return graded.Groups(
        menu.ACTIONS * np.arange(q.N),
        z,
        z,
        np.where(group, 0, gap),
        np.arange(q.N, 0, -1),
        z,
        (group, np.ones(q.N)),
    )


@pytest.mark.parametrize("size", range(1, 8))
def test_every_grade_assignment_is_a_prefix(size):
    g = groups(size)
    for a, b, x, y in product(range(3), repeat=4):
        table = {0: a, 1: b, size: x, size + 1: y}
        full, answers = g.select(
            q.CHECK, lambda i, k, table=table: table[i], stop_order=q.ORDER
        )
        observed = []

        def ask(i, k, observed=observed, table=table):
            assert not k and i not in observed
            observed.append(i)
            return table[i]

        new, used = q.choose(g, ask)
        assert len(observed) == len(used)
        assert used == answers[: len(used)]
        if a == 2:
            assert len(used) == 1 and new[0] == 0
        else:
            assert np.array_equal(new, full) and used == answers


@pytest.mark.parametrize("size,gap", [(4, 0.1), (5, 0.08), (7, 0.03), (1, 0.18)])
def test_size_bonus_uses_more_than_the_six_retained_teachers(size, gap):
    g = groups(size, gap)
    order, answers = q.choose(g, None)
    assert order.tolist() == list(range(min(size, 6))) and not answers
    _, answers = q.choose(g, lambda i, k: 2, None)
    assert answers == ((0, 2),)


def test_confidence_can_favor_a_smaller_group_or_penalize_it():
    g = groups(1, 0.15)
    _, checks = q.choose(g, lambda i, k: 0 if i == 0 else 2)
    assert len(checks) >= 2
    neg = groups(6, -0.20)
    selected, checks = q.choose(neg, None)
    assert selected.tolist() == [6, 7] and not checks
    with pytest.raises(ValueError, match="unplanned"):
        q.replay(g, ((menu.ACTIONS, 2),), None)


def test_single_group_and_short_purchase_never_ask():
    g = replace(groups(4), partition=None)
    pos, grades = q.choose(g, None)
    assert pos.tolist() == list(range(6)) and not grades
    pos, grades = q.choose(replace(g, ids=g.ids[:-1]), None)
    assert not len(pos) and not grades


@pytest.mark.parametrize("grade", [-1, 3, True, 1.0])
def test_grade_validation_precedes_the_shortcut(grade):
    with pytest.raises(ValueError, match="grade"):
        q.choose(groups(4), lambda i, k: grade)


def test_mixture_matches_the_total_price_in_each_resample():
    grades = np.array([[[4, 0, 1], [2, 0, 1]]])
    hits = np.array([[[1, 0, 1], [1, 0, 1]]])
    result = readout.mixture(grades, hits)
    assert result["fraction"] == pytest.approx(1 / 3)
    assert result["joint"] == pytest.approx(2 / 3)
    assert result["gain_pp"] == pytest.approx(200 / 3)
    assert result["interval_pp"] == pytest.approx([50, 75])
    with pytest.raises(ValueError, match="prices"):
        readout.mixture(grades[..., ::-1], hits)


def test_unavailable_grades_and_unknown_policy_are_rejected():
    g = groups(4)
    with pytest.raises(ValueError, match="unplanned"):
        q.replay(g, (), 0.10)
    with pytest.raises(ValueError, match="unknown"):
        q.run(None, None, None, seed=4, policy="never")
