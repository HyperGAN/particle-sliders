"""Make sure masking, unmasking and the identical controls use the same panels."""

import pytest

from . import field_votes as review
from . import simulate, votes


def trial():
    menu = review.results.load_menu(simulate.DATA)
    ballots = {}
    for reader in votes.READERS:
        rows = []
        for card, block, effect, _, swap in review.sequence(menu, reader):
            side = review.ANSWERS[review.arrangement(swap).index("after")]
            if (block, effect) == ("first", "sepia") or reader == votes.READERS[0]:
                side = "tie"
            rows.append([reader, card, review.LABEL[effect], side])
        ballots[reader] = rows
    return menu, ballots


def test_balanced_by_cell_and_reader():
    menu, ballots = trial()
    out = review.score(menu, ballots)
    assert out["changed"] == {"after": 160, "before": 0, "tie": 0}
    for r in votes.READERS:
        assert out["readers"][r]["control"]["tie"] == 32
        if r != votes.READERS[0]:
            assert out["readers"][r]["position"] == {
                "middle": 80,
                "right": 80,
                "tie": 32,
            }
        plan = list(review.sequence(menu, r))
        assert len({(b, e, i) for _, b, e, i, _ in plan}) == len(plan) == 192
        for b, e in votes.CELLS:
            assert (
                sum(
                    swap
                    for _, block, effect, _, swap in plan
                    if (block, effect) == (b, e)
                )
                == 16
            )


def test_reject_wrong_order_or_missing_reading():
    menu, ballots = trial()
    rows = ballots[votes.READERS[0]]
    rows[1], rows[0] = rows[0], rows[1]
    with pytest.raises(ValueError):
        review.score(menu, ballots)
    rows[1], rows[0] = rows[0], rows[1]
    rows.pop()
    with pytest.raises(ValueError):
        review.score(menu, ballots)


def test_split_is_tied():
    assert review.majority(["after", "before", "tie"]) == "tie"
    assert review.majority(["before", "before", "after"]) == "before"
    assert review.majority(["tie", "before", "tie"]) == "tie"
    with pytest.raises(ValueError):
        review.majority(["after", "after"])
