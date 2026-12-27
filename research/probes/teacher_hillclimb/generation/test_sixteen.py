"""The expensive alternatives must use the same purchases and clear separate gates."""

from dataclasses import replace

import pytest

from . import breadth, few_pairs, simulate, sixteen, sparse, sparse_game
from . import sixteen_readout as results

pytestmark = pytest.mark.research


def test_the_same_rules_are_available_at_sixteen():
    assert sixteen.SIZE * 20 == 2000
    rules = sparse_game.policies(simulate.DATA)
    for new, previous in (("pruned", "twelve"), ("shrunk", "reference")):
        rule, refine = sixteen.RULES[new]
        other, kw = rules[previous]
        assert rule == replace(other, count=16)
        assert refine is kw.get("refine")
    assert sixteen.RULES["pruned"] == (few_pairs.UPPER, sparse.prune)


def test_no_new_votes_or_direction_examples_between_teaching_rules():
    condition, e, seed = next(sparse_game.tasks())
    t = simulate.draw(e, condition, seed, n=breadth.STREAM)
    items = sixteen.choices(t, simulate.DATA)
    a, b = items.values()
    assert len(a.selected) == 16 and a.selected == b.selected
    assert a.checks == b.checks and len(a.checks) <= 4
    assert a.paid == b.paid and a.direction == b.direction
    assert not (a.weight == b.weight).all()


def test_saving_requires_both_comparisons_and_eight_before_stopping():
    tests = {a + "/" + b: {"saved": True} for a, b in results.PRICES}
    assert all(results.decisions(tests).values())
    tests["eight/shrunk"]["saved"] = False
    assert results.decisions(tests) == {
        "twelve": True,
        "eight": False,
        "staged": False,
        "six": True,
        "replication": True,
    }
    tests["eight/shrunk"]["saved"] = True
    tests["staged/pruned"]["saved"] = False
    tests["reference/shrunk"]["saved"] = False
    assert results.decisions(tests) == {
        "twelve": True,
        "eight": True,
        "staged": False,
        "six": True,
        "replication": False,
    }
