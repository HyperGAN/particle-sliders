"""Every missing start and extra inspection counts in the Anima replay."""

import numpy as np
import pytest

from .. import archive, study, transfer
from . import anima, stream_archive

pytestmark = pytest.mark.research


def menus(n):
    return (
        np.ones(n, dtype=bool),
        np.tile(np.arange(3), (n, 1)),
        np.zeros((n, 3), dtype=bool),
    )


def test_recovery_never_retries_an_approved_scene():
    admitted, order, valid = menus(40)
    admitted[::5] = False
    valid[admitted, :] = True
    approved = np.zeros_like(valid)
    approved[1:5, 0] = True
    approved[6:8, 1] = True
    plans = dict(stream_archive.decisions(admitted, order, valid, approved))
    assert len(plans["stop"]) == 24 and plans["stop"].sum() == 19
    np.testing.assert_array_equal(plans["fill"], plans["stop"])
    paid = plans["seek"]
    assert len(paid) == 40 and paid.sum() == 34 and not paid[~admitted].any()
    assert (paid & approved).any(1).sum() == 6
    assert np.array_equal(np.flatnonzero(paid[:, 1]), [6, 7])


def test_preserve_both_attempts_and_stop_at_first_completion():
    admitted, order, valid = menus(35)
    valid[:12, 0] = True
    valid[12, 1] = True
    valid[32:34, 0] = True
    valid[21, 2] = True
    plans = dict(stream_archive.decisions(admitted, order, valid, np.zeros_like(valid)))
    first = plans["stop"]
    assert len(first) == 32 and first.sum() == 52
    fill = plans["fill"]
    assert len(fill) == 35 and (fill & valid).any(1).sum() == 16
    assert (fill[: len(first)] >= first).all() and not fill[22:, 2].any()
    assert plans["seek"].all()


def test_review_reuses_selection_without_using_any_output_labels():
    rows = archive.load()
    name, group = next(anima.pools(rows))
    frames = archive.read(study.DATA / "frames.json")[name]
    grades = transfer.ratings("a", rows)
    stats = archive.read(stream_archive.simulate.DATA / "anima-products.json")[name]
    all_good = {transfer.key(r) for r in group if r["valid"]}
    result = stream_archive.concept(
        group,
        grades,
        stats,
        frames,
        set(),
        {"positive": all_good, "negative": set()},
        repeats=2,
    )
    assert result["possible_at_32"] < 16
    assert result["filled_and_six_approvals"] == 0
    assert result["minimum_immediate"] == 99
    for name, data in result["policies"].items():
        s = data["sums"]
        assert s["positive/rank"] == s["positive/review"] == s["complete"] * 6
        assert s["negative/rank"] == s["negative/review"] == 0
        if name != "stop":
            assert s["complete"] == data["orders"]
        else:
            assert s["complete"] == 0
