"""Make sure masking, unmasking and the identical controls use the same panels."""

from xml.etree import ElementTree

import pytest

from . import field_chart, simulate, votes
from . import field_votes as review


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


def test_report_excludes_identical_controls_from_preferences(capsys):
    menu, ballots = trial()
    review.display(review.score(menu, ballots))
    lines = capsys.readouterr().out.splitlines()
    assert " ".join(lines[-4].split()) == "Changed lists 160 0 0"
    assert all("32 of 32 identical controls" in line for line in lines[-3:])
    assert not any("first/sepia" in line for line in lines)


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


def test_secondary_preferences_use_the_same_subjects_as_the_primary_score():
    menu, ballots = trial()
    tables = review.results.read_table(simulate.DATA)
    groups = review.by_success(menu, ballots, tables)
    assert sum(groups.values()) == 160
    assert (groups[0, 0, "after"], groups[1, 1, "after"]) == (121, 38)
    assert groups[1, 0, "after"] == 1
    tables["second-cyan-after", "test"].reverse()
    with pytest.raises(ValueError, match="unaligned"):
        review.by_success(menu, ballots, tables)


def test_split_is_tied():
    assert review.majority(["after", "before", "tie"]) == "tie"
    assert review.majority(["before", "before", "after"]) == "before"
    assert review.majority(["tie", "before", "tie"]) == "tie"
    with pytest.raises(ValueError):
        review.majority(["after", "after"])


def test_chart_replays_the_published_panel():
    generated = field_chart.chart(simulate.DATA)
    assert generated == (simulate.DATA / "field-review.svg").read_text()
    root = ElementTree.fromstring(generated)
    assert "58 of the 69 reviewed wins" in "".join(root.itertext())
