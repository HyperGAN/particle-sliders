"""Ink collection checks use artificial grades, without a renderer or cache."""

import csv

import pytest

from ..archive import read
from . import ink, prints, votes

pytestmark = pytest.mark.research
CLEAR = (0, 2, 1, 1)
ALL = [k for b in prints.BLOCKS for k in ink.jobs(b)]


def ballots(root, overrides, *, select):
    filename, readers = ("ink-reader.csv", "d") if select else ("ink-votes.csv", "abc")
    with (root / filename).open("w") as file:
        writer = csv.writer(file)
        writer.writerow(votes.HEAD)
        for k in reversed(ALL):
            for r in readers:
                writer.writerow((*k, r, *overrides.get((k, r), CLEAR)))


def test_schedule_and_joint_receipt(tmp_path, monkeypatch):
    assert len(set(ALL)) == len(ALL) == 176
    for b in prints.BLOCKS:
        a, w = [ink.pairs(b, rows) for rows in ink.schedules(b).values()]
        assert len(a) == 72 and len(w) == 64 and len(a & w) == 48
        assert list(ink.jobs(b)) == sorted(a | w)

    def verify(_, jobs):
        off = {(i, "off", 0) for b in prints.BLOCKS for i in prints.indices(b)}
        assert len(jobs) == 240 and set(jobs) == off | set(ALL)
        return {"renders": len(jobs)}

    monkeypatch.setattr(ink.render, "verify_cache", verify)
    ballots(tmp_path, {}, select=True)
    ink.select(tmp_path, tmp_path, tmp_path)
    assert read(tmp_path / "ink-source.json") == {"renders": 240}
    assert len(list(votes.records(tmp_path / "ink-choices.csv", prints.HEAD))) == 64


def test_rank_gates_and_ties():
    grades = {
        (1, "ink", 1): (0, 1, 1, 1),
        (2, "ink", 1): (1, 2, 1, 1),
        (3, "ink", 5): CLEAR,
        (3, "ink", 2): CLEAR,
        (4, "ink", 1): CLEAR,
        (5, "ink", 1): (2, 2, 1, 1),
        (6, "ink", 1): (-1, 2, 1, 1),
        (7, "ink", 1): (0, 2, 0, 1),
        (8, "ink", 1): (0, 2, 1, -1),
        (9, "ink", 1): CLEAR,
    }
    assert ink.choose(set(grades) - {(9, "ink", 1)}, grades) == [
        (3, "ink", 2),
        (4, "ink", 1),
        (2, "ink", 1),
        (1, "ink", 1),
    ]


@pytest.mark.parametrize("second_pass", [False, True])
def test_unselected_opportunities_and_strict_two_panel_test(tmp_path, second_pass):
    # The selector accepts only one shared scene per panel, missing other
    # opportunities. The extension is productive in one or both panels.
    others = {i for b in prints.BLOCKS for i in prints.indices(b)[1:24]}
    ballots(
        tmp_path, {(k, "d"): (0, 0, 1, 1) for k in ALL if k[0] in others}, select=True
    )
    ink.select(tmp_path, tmp_path)
    overrides = {(ALL[0], "c"): (-1, 2, 1, 1)}
    if not second_pass:
        for k in ALL:
            if k[0] in prints.indices("second")[24:]:
                overrides[k, "a"] = (0, 2, 0, 1)
                overrides[k, "b"] = (0, 2, 1, 0)
                overrides[k, "c"] = (2, 2, 1, 1)
    ballots(tmp_path, overrides, select=False)
    report = ink.evaluate(tmp_path)
    assert report["supports_breadth"] == second_pass
    assert report["blocks"]["first"]["delta"] == 8
    assert report["blocks"]["second"]["delta"] == (8 if second_pass else 0)
    overall = report["overall"]
    assert overall["union"]["pairs"] == 176
    assert overall["union"]["unknowns"] == overall["union"]["disagreement"] == 1
    assert overall["gained"] - overall["lost"] == overall["delta"]
    narrow, wide = (overall["arms"][a] for a in ink.ARMS)
    assert narrow["slots"] == wide["slots"] == 32
    assert narrow["selected"] == narrow["useful"] == 2 and wide["selected"] == 18
    assert narrow["opportunities"] == {"total": 48, "shared": 48, "extension": 0}
    assert wide["opportunities"]["shared"] == 48
    assert wide["opportunities"]["extension"] == (16 if second_pass else 8)


def test_choices_locked_before_evaluation_and_complete_votes(tmp_path):
    ballots(tmp_path, {}, select=True)
    ink.select(tmp_path, tmp_path)
    (tmp_path / "ink-paid.json").write_text("{}")
    with pytest.raises(ValueError, match="purchases changed"):
        ink.evaluate(tmp_path)
    ink.select(tmp_path, tmp_path)
    path = tmp_path / "ink-choices.csv"
    path.write_text(path.read_text().replace("balanced,1,", "balanced,2,"))
    with pytest.raises(ValueError, match="choices changed"):
        ink.evaluate(tmp_path)
    ink.select(tmp_path, tmp_path)
    ballots(tmp_path, {}, select=False)
    path = tmp_path / "ink-votes.csv"
    path.write_text("\n".join(path.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError, match="incomplete votes"):
        ink.evaluate(tmp_path)
    path = tmp_path / "ink-reader.csv"
    path.write_text(path.read_text().replace(",d,", ",a,"))
    with pytest.raises(ValueError, match="selection reader"):
        ink.reader(tmp_path)


def test_cli_with_stub_renderer(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ink.render, "verify_model", lambda p: calls.append(p))
    monkeypatch.setattr(
        ink.render, "collect", lambda p, c, jobs: calls.append((p, c, jobs))
    )
    path = str(tmp_path)
    ink.main(["render", path, "--model", path, "--cache", path])
    assert calls == [tmp_path, (tmp_path, tmp_path, ALL)]
    ballots(tmp_path, {}, select=True)
    ink.main(["select", path, "--source", path])
    ballots(tmp_path, {}, select=False)
    ink.main(["evaluate", path, "--source", path])
    assert read(tmp_path / "ink.json") == ink.evaluate(tmp_path)
