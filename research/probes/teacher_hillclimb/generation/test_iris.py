"""Same noise and cost in both frames. Count absent eyes and missed slots."""

import csv

import pytest

from .. import archive, study
from . import iris, portrait, prints, render, votes

pytestmark = pytest.mark.research


def test_portrait_schedule_separate_and_matched():
    jobs = iris.jobs()
    assert len(jobs) == len(set(jobs)) == 384
    assert len({render.prompt(*j) for j in jobs}) == 384
    assert {render.side(i) for i, _, _ in jobs} == {384}
    assert len({render.seed(i) for i, _, _ in jobs}) == 48
    assert min(i for i, _, _ in jobs) > max(prints.indices("second"))
    for b in portrait.PANELS:
        for a, c in zip(*(iris.menu(b, t) for t in portrait.SHOTS), strict=True):
            assert render.seed(a[0]) == render.seed(c[0])
            assert a[1:] == c[1:]
            assert render.prompt(*a).removeprefix(portrait.FRAMING[0]) == render.prompt(
                *c
            ).removeprefix(portrait.FRAMING[1])
    with pytest.raises(ValueError, match="unknown edit"):
        render.prompt(portrait.START, "eye2", 0)


def labels(root, *, poor_second=False):
    for name, readers in [("reader", "d"), ("votes", votes.READERS)]:
        with (root / f"iris-{name}.csv").open("w") as file:
            f = csv.writer(file)
            f.writerow(votes.HEAD)
            for i, e, k in reversed(iris.jobs()):
                if e == "off":
                    continue
                p, s, j = portrait.parts(i)
                for role in readers:
                    # Only 14 portraits have a readable effect, compared to 24 close-ups.
                    limit = 14 if not s else 13 if p and poor_second else 24
                    valid = j < limit
                    yes = valid and role != "c"
                    f.writerow(
                        [
                            i,
                            e,
                            k,
                            role,
                            0 if valid else -1,
                            2 if yes else 1,
                            int(k < 2),
                            1,
                        ]
                    )


def test_limit_unknowns_and_all_three_criteria(tmp_path):
    labels(tmp_path)
    iris.select(tmp_path, tmp_path)
    result = iris.evaluate(tmp_path)
    assert result["more_framing_tests"]
    assert result["overall"]["change"] == {
        "scenes_gained": 20,
        "scenes_lost": 0,
        "useful_slots": 4,
    }
    group = result["overall"]["portrait"]
    assert group["available"]["unknown_votes"] == 180
    assert group["available"]["useful"] == 56
    assert group["complete_collections"] == 0
    assert group["selected"]["useful"] == 28 and group["slots"] == 32
    assert group["by_cue"][2]["useful"] == 0
    assert result["overall"]["macro"]["ceiling"] == 32
    labels(tmp_path, poor_second=True)
    with pytest.raises(ValueError, match="different portrait choices"):
        iris.evaluate(tmp_path)
    iris.select(tmp_path, tmp_path)
    assert not iris.evaluate(tmp_path)["more_framing_tests"]
    choices = archive.read(tmp_path / "iris-lock.json")
    choices["eye1"]["portrait"].reverse()
    study.dump(tmp_path / "iris-lock.json", choices)
    with pytest.raises(ValueError, match="different portrait choices"):
        iris.evaluate(tmp_path)
