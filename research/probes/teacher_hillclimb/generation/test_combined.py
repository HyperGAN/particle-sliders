"""The original masks, selection order and shortage counts are part of the baseline."""

import pytest

from . import combined, few_game, stock, votes

pytestmark = pytest.mark.research


def test_starting_methods_are_identical_on_the_original_requests():
    path = combined.simulate.DATA / "release-weights.csv"
    previous = {
        tuple(row[:4]): row[:6]
        for row in votes.records(path, stock.WEIGHTS)
        if int(row[2]) in range(680000, 690000) and row[3] in combined.ARMS
    }
    assert len(previous) == 960
    seen = set()
    for (_, head, _, _), _, paid in combined.candidates(stock.tasks()):
        key = tuple(map(str, head[:4]))
        assert list(map(str, head)) == previous[key]
        assert key not in seen
        seen.add(key)
        if head[3] == "clean":
            assert paid is None
        elif head[3] == "balanced":
            assert len(paid) == 24 and (paid.sum(1) == 3).all()
        else:
            assert len(paid) == 32 and (paid.sum(1) == 2).all()
    assert seen == previous.keys()


def test_new_shards_follow_finalist_order():
    assert combined.SIZE * stock.SHARDS == 4000
    groups = [list(few_game.tasks(j)) for j in range(stock.SHARDS)]
    assert all(len(g) == 50 for g in groups)
    assert [k for g in groups for k in g] == list(few_game.tasks())
    assert len(set(few_game.tasks())) == 1000


def test_old_control_cannot_be_replaced_with_new_control():
    import numpy as np

    from . import combined_readout as report

    x = np.ones((10, 100, 4), int)
    x[..., 3] = 0
    assert all(report.controls(x).values())
    x[0, :2, 0] = 0
    x[0, :2, 2] = 0
    assert report.controls(x) == {"drawings": False, "photos": True, "joint": False}
    x[2, 3, 3] = 1
    assert not any(report.controls(x).values())
