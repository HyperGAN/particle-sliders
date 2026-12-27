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
        mask = stream.purchase(t, t.menu, 24)
        noisy = np.full_like(t.coef, np.nan)
        valid = mask & t.menu.valid[: len(mask)]
        noisy[: len(mask)][valid] = t.coef[: len(mask)][valid]
        for rule, item in zip(rules, items, strict=True):
            # Hide even the grades purchased by another rule on this request.
            grades = np.full_like(t.menu.review, np.nan)
            for i, answer in item.checks:
                grades.flat[i] = t.menu.review.flat[i]
                assert 2 * grades.flat[i] == answer
            corrupt = replace(t, menu=replace(t.menu, review=grades), coef=noisy)
            (repeated,) = grade_search.estimates(corrupt, [rule])
            assert repeated.record() == item.record()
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


def test_preservation_requires_both_strengths_and_saving_requires_four_or_fewer():
    from . import grade_readout as reader

    prices = {
        a: {"grades": n, "max_grades": high, "wrong": 0}
        for a, n, high in (
            ("paid", 400, 20),
            ("paid95", 400, 20),
            ("few", 100, 4),
            ("none", 0, 0),
            ("coarse", 0, 0),
        )
    }
    tests = {f"{a}/{b}": {"preserved": True, "gain": True} for a, b in reader.TESTS}
    assert reader.decision(prices, tests, True)["few"]["saves_grades"]
    tests["few/paid95"]["preserved"] = False
    assert not reader.decision(prices, tests, True)["few"]["saves_grades"]
    tests["few/paid95"]["preserved"] = True
    prices["few"]["max_grades"] = 5
    assert not reader.decision(prices, tests, True)["few"]["saves_grades"]
    prices["few"].update(max_grades=4, grades=101)
    assert not reader.decision(prices, tests, True)["few"]["saves_grades"]
    prices["few"].update(grades=100, wrong=1)
    outcome = reader.decision(prices, tests, True)
    assert not outcome["few"]["saves_grades"] and not outcome["questions_help"]
    assert outcome["none"]["saves_grades"]
    assert not reader.decision(prices, tests, False)["none"]["saves_grades"]


def test_freezing_winners_requires_unchanged_ablation_and_gradeless_baseline():
    from . import grade_game as g

    policies = g.rules(simulate.DATA)
    assert policies["coarse"] is None
    assert policies["few"].each == 2 and policies["none"] == replace(
        policies["few"], each=0
    )
    ledger = g.comparators(simulate.DATA)
    assert len(ledger) == 320
    assert sum(int(r["targeted_pairs"]) for r in ledger.values()) == 5874
    assert sum(int(r["renders"]) for r in ledger.values()) == 15997
    assert sum(int(r["teachers"]) < 16 for r in ledger.values()) == 1


def test_live_interface_only_questions_eligible_pairs_and_keeps_shortage():
    from . import collect

    rules = grade_search.locked()
    x = np.eye(4)
    off = lambda i: collect.Neutral(i % 4, 0, -1, x)

    def on(i, k):
        return collect.Edit(0.8, -1, 1, 1, np.roll(x[:, :3], i % 2, axis=0))

    def ask(i, k):
        return int(i % 2 == 0) * 2

    complete = graded.run(off, on, ask, rule=rules["few"], seed=513)
    assert len(complete.answers) == 4
    assert all(pair in complete.collection.chosen for pair, v in complete.answers)
    assert complete.collection.renders == 48
    assert len(complete.collection.direction) == 6
    assert all(i % 2 == 0 for i, _ in complete.collection.direction)
    short = graded.run(off, lambda *_: None, None, rule=rules["few"], seed=513)
    assert short.collection.renders == 96 and short.collection.common is None
    assert not short.answers


def test_all_partial_decisions_match_every_possible_completion():
    from itertools import product

    from .grade_order import ORDERS

    for na, nb in product((1, 2), repeat=2):
        a, b = list(range(na)), list(range(na, na + nb))
        cases = list(product(range(3), repeat=na + nb))
        expected = [int(sum(row[:na]) * nb < sum(row[na:]) * na) for row in cases]
        for order in ORDERS:
            seen = {}
            for row, choice in zip(cases, expected, strict=True):
                calls = []

                def get(i, row=row, calls=calls):
                    calls.append(i)
                    return row[i]

                winner, answers = graded.until_decided(a, b, get, order)
                assert winner == choice
                assert len(calls) == len(set(calls)) == len(answers)
                assert tuple((i, row[i]) for i in calls) == answers
                assert all(i in a + b for i in calls)
                # For each strict prefix there must still be two possible winners.
                for i in range(len(answers) + 1):
                    seen.setdefault(answers[:i], set()).add(winner)
            for row in cases:
                _, answers = graded.until_decided(a, b, row.__getitem__, order)
                assert seen[answers] in ({0}, {1})
                assert all(seen[answers[:j]] == {0, 1} for j in range(len(answers)))
    assert len(ORDERS) == 24


def test_early_order_never_reads_after_decision_and_keeps_ties():
    scores = {7: 2, 8: 2}
    winner, log = graded.until_decided([7, 8], [2, 1], scores.__getitem__, (0, 1, 2, 3))
    assert winner == 0 and log == ((7, 2), (8, 2))
    # One grade in A, two in B. B must win strictly.
    assert (
        graded.until_decided([0], [1, 2], [1, 2, 0].__getitem__, (3, 2, 1, 0))[0] == 0
    )
    for order in ((0, 1, 2, 2), (0, 1, 2), (0, 1, 3, 4)):
        with pytest.raises(ValueError, match="permutation"):
            graded.until_decided([1], [2], None, order)
