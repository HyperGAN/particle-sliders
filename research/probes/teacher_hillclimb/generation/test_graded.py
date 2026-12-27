from dataclasses import replace

import numpy as np
import pytest

from . import breadth, grade_search, graded, middle, saving, simulate, stream
from . import recovery as r

pytestmark = pytest.mark.research


def test_no_replacement_for_small_group_and_no_negative_vote():
    contested = graded.Groups(
        np.arange(16) * 6,
        None,
        None,
        np.arange(16) / 16,
        np.arange(16),
        None,
        (np.array([0] + [1] * 15), -np.arange(16)),
    )
    rule = graded.Rule(True, "intensity", 2, False, 1)
    # Mean grades of 1 and 0.5. One fewer answer in the first group.
    ids, answers = contested.select(rule, lambda i, k: int(i in (0, 14)))
    assert ids.tolist() == [0] and answers == ((0, 1), (90, 0), (84, 1))
    # All weak or all absent. Same grade, larger mean match wins.
    ids, answers = contested.select(rule, lambda i, k: 0)
    assert ids.tolist() == [15, 14, 13, 12, 11, 10]
    with pytest.raises(ValueError, match="grade"):
        contested.select(rule, lambda *_: False)
    ungraded = replace(rule, order="central", each=0)
    assert contested.select(ungraded, None)[0].tolist() == [1, 2, 3, 4, 5, 6]


def test_grade_and_early_stop_access_use_only_paid_examples():
    rules = [None, *graded.GRID]
    for c, e, seed in list(middle.tasks(True))[::32]:
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        items = list(grade_search.estimates(t, rules))
        # Corrupt all targeted grades not purchased by any rule.
        observed = {i for item in items for i, _ in item.checks}
        mask = stream.purchase(t, t.menu, 24)
        assert len(observed) <= 16
        grades = np.full_like(t.menu.review, np.nan)
        for i in observed:
            grades.flat[i] = t.menu.review.flat[i]
        noisy = np.full_like(t.coef, np.nan)
        noisy[: len(mask)][mask] = t.coef[: len(mask)][mask]
        corrupt = replace(t, menu=replace(t.menu, review=grades), coef=noisy)
        assert [v.record() for v in items] == [
            v.record() for v in grade_search.estimates(corrupt, rules)
        ]
        for item in items:
            assert len(item.checks) <= 4 and all(
                i in item.selected for i, _ in item.checks
            )
        table = saving.view(t, "coarse")
        scoring, rank, _ = r.rules()
        pairs = stream.paid_pairs(t, table, mask, scoring)
        ids = pairs.pick(rank)
        ref = stream.target(t, ids, pairs, rank, "top")
        if len(ids) == 16:
            np.testing.assert_array_equal(ref[0][0], items[0].weight)
            assert ref[1] == list(items[0].direction)


def test_question_budget_and_screen_limits():
    choices = [
        {
            "rule": {"each": h},
            "predicted": 300,
            "by_cell": [29.5] * 10,
            "direct": 303,
            "checks": 640 * h,
        }
        for h in [0, 2, 1]
    ]
    assert grade_search.select(choices, 32, 309.5)["chosen"]["few"]["each"] == 1
    assert grade_search.select(choices, 32, 309.5)["advance"]
    assert not grade_search.select(choices, 32, 310)["advance"]
    assert len(graded.GRID) == 48
