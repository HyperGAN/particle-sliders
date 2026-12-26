"""Check the priority and the information available to each paid decision."""

from itertools import combinations

import pytest

from . import print_review, questions
from .test_print_review import panel

pytestmark = pytest.mark.research


def test_question_matches_enumeration_with_duplicate_scenes():
    order = [("cyan", i, k) for i, k in ((1, 0), (1, 4), (3, 2), (5, 3), (6, 2))]
    probabilities = dict(zip(order, (0.91, 0.87, 0.65, 0.4, 0.32), strict=True))
    sets = [(a, b) for a, b in combinations(order, 2) if a[1] != b[1]]

    def optimum(p):
        return max(p[a] + p[b] for a, b in sets)

    def gain(k):
        p = probabilities[k]
        return (
            p * optimum({**probabilities, k: 1})
            + (1 - p) * optimum({**probabilities, k: 0})
            - optimum(probabilities)
        )

    assert questions.best(order, probabilities, 2) == (order[0], order[2])
    expected = max(order, key=lambda k: round(gain(k), 12))
    assert questions.question(order, probabilities, order, 2) == expected
    assert questions.question(order, probabilities, order[:2], 2) == max(
        order[:2], key=lambda k: round(gain(k), 12)
    )
    assert probabilities[order[0]] == 0.91


@pytest.mark.parametrize("mode", questions.MODES)
def test_only_requested_votes_can_change_decisions(mode):
    p = panel()
    rows = print_review.candidates(p)
    seen = []

    def read(k):
        seen.append(k)
        return k[2] == 5

    selected, checked = questions.inspect(rows, read, mode, 812)
    assert checked == seen and len(set(checked)) == len(checked)
    assert len(checked) == {"none": 0, "all": 18}.get(mode, 16)
    assert len({i for _, i, _ in selected}) == len(selected) == 16
    assert {(i, e, k) for e, i, k in selected + checked} <= p.priority.keys()
    if mode == "none":
        assert [(i, e, k) for e, i, k in selected] == list(p.original)
    if mode == "all":
        assert [k for e, i, k in selected[:2]] == [5, 5]
    again = questions.inspect(rows, lambda k: k[2] == 5, mode, 812)
    assert again == (selected, checked)


def test_active_can_replace_without_approving_both_sides():
    p = panel()
    rows = print_review.candidates(p)
    selected, checked = questions.inspect(rows, lambda k: False, "initial", 812)
    assert {k[2] for k in checked} == {2}
    assert {k[2] for k in selected} == {2, 5}
    with pytest.raises(ValueError, match="useful vote"):
        questions.inspect(rows, lambda k: 1, "active", 812)
