"""The intervention must leave the estimated edit and the purchase fixed."""

from dataclasses import replace

import numpy as np
import pytest

from . import chart_readout as r
from . import charts, color, confirm

pytestmark = pytest.mark.research


def test_chart_pixels_are_balanced_and_shuffled():
    x = charts.fields()
    assert x.shape == (16, 4096, 4)
    assert (x[..., 3] == 1).all()
    for field in x:
        _, count = np.unique(field, axis=0, return_counts=True)
        assert count.tolist() == [256] * 16
        np.testing.assert_allclose(
            np.corrcoef(field[:, :3].T), 0.9 + 0.1 * np.eye(3), atol=1.0e-12
        )
    assert len({a.tobytes() for a in x}) == 16


def test_different_neutral_same_estimate_and_seed(monkeypatch):
    b, e = confirm.CELLS[0]
    selected = tuple((i, 2) for i in confirm.indices(b)[4:20])
    plan = {(b, e): {"full": selected}}
    rows = list(charts.design(plan, 0))
    assert len(rows) == 6 and len({c.selection for c in rows}) == 1
    photo, chart = rows[1], rows[4]
    assert (
        list(photo.attempts())
        == list(chart.attempts())
        == [("stock", 890000 + i) for i in range(3)]
    )
    rng = np.random.default_rng(702)
    w = rng.normal(size=(4, 3))
    maps = {(b, e, "mean"): (selected, w)}
    originals = rng.random((16, 4096, 3))

    def load(_, jobs):
        assert jobs == [(i, "off", 0) for i, k in selected]
        return originals

    monkeypatch.setattr(color, "area_fields", load)
    a, aa = charts.tensors(None, photo, maps)
    x, xx = charts.tensors(None, chart, maps)
    np.testing.assert_array_equal(x, charts.fields())
    np.testing.assert_array_equal(a, color.inputs(originals))
    np.testing.assert_array_equal(xx, x @ w)
    np.testing.assert_array_equal(aa, a @ w)
    with pytest.raises(ValueError, match="reference"):
        charts.tensors(None, chart, maps, w)
    with pytest.raises(ValueError, match="teachers"):
        charts.tensors(None, replace(chart, choices=selected[::-1]), maps)
    with pytest.raises(ValueError, match="clean"):
        charts.tensors(None, rows[0], maps)


def test_short_sets_still_have_the_clean_control():
    group = {k: {"full": ()} for k in confirm.CELLS}
    trials = list(charts.design(group))
    assert sum(c.complete for c in trials) == 16
    assert sum(len(list(c.attempts())) for c in trials) == 144
    for c in trials:
        assert c.complete == c.target.endswith("_exact")
        assert r.DESIGN.inspect(c, "stock", 890000)
        assert not r.DESIGN.inspect(c, "stock", 890001)
        assert r.DESIGN.inspect(c, "fast", None)
        assert not r.confirm_readout.DESIGN.inspect(c, "fast", None)


def test_direct_fit_comparison_uses_one_seed_at_a_time():
    data = []
    for j, (b, e) in enumerate(confirm.CELLS):
        for arm, t in (r.RIDGE, r.CHART):
            for seed in [None] if arm == "ridge" else range(3):
                passed = seed == 0 or (seed is None and j == 0)
                data.append(
                    {
                        "arm": arm,
                        "target": t,
                        "seed": seed,
                        "block": b,
                        "effect": e,
                        "visible": int(passed),
                        "teachers": 16,
                    }
                )
    for j in range(3):
        row = r.against_ridge(data, r.CHART, j)
        assert row["both_complete"] == 8
        assert (row["wins"], row["losses"]) == ((7, 0) if j == 0 else (0, 1))
    with pytest.raises(ValueError, match="unmatched"):
        r.against_ridge(data + [data[0]], r.CHART, 0)


def test_chart_gain_requires_both_controls_and_both_visual_comparisons():
    def group(n):
        return {
            "/".join(k): {
                "visible": n
                if k in (r.PHOTO, r.ORIGINAL)
                else 0
                if k[1].endswith("neutral")
                else 12,
                "other": 0,
            }
            for k in r.KEYS
        }

    def seen():
        return {
            "/".join(k): {"useful": 0 if k[1].endswith("neutral") else 30}
            for k in r.KEYS
        }

    data = {
        "all": {"counts": group(9)},
        "controls": {
            e: {str(j): {"working": j == 1} for j in r.readout.DOSES}
            for e in r.DESIGN.styles
        },
        "styles": {e: {"counts": group(9)} for e in r.DESIGN.styles},
    }
    visual = {"styles": {e: seen() for e in r.DESIGN.styles}}
    assert r.decision(data, visual)["passes"]
    for key in ("photo_exact", "chart_exact"):
        clean = data["styles"]["cyan"]["counts"][f"common/{key}"]
        clean["visible"] -= 1
        assert not r.decision(data, visual)["passes"]
        clean["visible"] += 1
    for label in ("common/photo_mean", "original/mean"):
        before = visual["styles"]["sepia"][label]
        before["useful"] += 1
        assert not r.decision(data, visual)["passes"]
        before["useful"] -= 1
    data["all"]["counts"]["original/mean"]["visible"] = 12
    assert not r.decision(data, visual)["passes"]
