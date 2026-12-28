"""Planted transfers and synthetic replay receipts. No cached images."""

import numpy as np
import pytest

from ..archive import read
from ..study import dump
from . import (
    color,
    decoder,
    marginal,
    palette,
    prints,
    readout,
    render,
    standards,
    votes,
)

pytestmark = pytest.mark.research


def test_average_leaves_one_out_after_residual_scaling():
    rng = np.random.default_rng(43)
    off = rng.normal(size=(16, 17, 3))
    on = rng.normal(size=off.shape)
    on[1] *= 20
    expected = np.mean([color.transport(off[0], y) for y in on[1:]], axis=0)
    out = marginal.average(off, on)
    np.testing.assert_allclose(out[0], expected)
    on[0] *= 10
    changed = marginal.average(off, on)
    np.testing.assert_array_equal(changed[0], out[0])
    assert not np.allclose(changed[1], out[1])
    with pytest.raises(ValueError):
        marginal.average(off[:15], on[:15])


def test_gate_includes_strict_controls_and_both_tints():
    cells = {
        f"{b}/{e}": {
            t: {
                "working": t in ("mean", "shared"),
                "passing": 56 if t in ("mean", "shared") else 42,
                "wrong": [],
            }
            for t in (*marginal.NEW, *marginal.OLD)
        }
        for b, e in marginal.CELLS
    }
    cells["first/sepia"]["mean"].update(working=False, passing=50)
    assert marginal.report(cells)["passes"]
    for t in ("rotate", "palette", "mean_neutral"):
        for c in cells.values():
            c[t]["working"] = True
        assert not marginal.report(cells)["passes"]
        for c in cells.values():
            c[t]["working"] = False
    cells["second/cyan"]["mean"]["wrong"] = ["silver"]
    assert not marginal.report(cells)["passes"]
    cells["second/cyan"]["mean"]["wrong"] = []
    cells["first/sepia"]["mean_neutral"]["passing"] = 64
    assert not marginal.report(cells)["passes"]
    cells["first/sepia"]["mean_neutral"]["passing"] = 42
    for c in cells.values():
        c["rotate"]["passing"] = c["mean"]["passing"]
    assert not marginal.report(cells)["passes"]


def test_small_public_replay_with_fixed_inputs(tmp_path, monkeypatch):
    rng = np.random.default_rng(13)
    off, on = rng.normal(size=(2, 16, 4096, 3))
    x = color.inputs(off)
    weights = {t: color.linear(x, color.targets(off, on, t)) for t in marginal.OLD}
    choices = tuple((i, 2) for i in range(16))
    rows = [
        (decoder.Case(b, e, "visual_agreement", t, choices), "fast", None, weights[t])
        for b, e in marginal.CELLS
        for t in marginal.OLD
    ]
    goals = {
        e: color.curve([[v, 0, -v]] * 2)
        for e, v in zip(palette.PRINTS, (0, 0.2, -0.2), strict=True)
    }
    panel = {
        "rows": [
            {
                "scene": i,
                "gram": (np.eye(4) * 512**2).tolist(),
                "energy": dict.fromkeys(goals, 100_000_000),
            }
            for i in render.FOLDS["test"]
        ]
    }
    old, receipts = {}, []
    for i in range(len(votes.CELLS)):
        exports = readout.exports(rows, goals, i)
        old.update({k: [[0, 0]] * 64 for k in exports})
        receipts.append(readout.receipt(exports, goals, old, panel))
    readout.write(tmp_path / "color-visible.csv", old)
    dump(tmp_path / "color-test.json", dict(panel, receipts=receipts))
    dump(tmp_path / "print-source.json", {})
    for name in ("color-parameters.csv", "print-choices.csv"):
        (tmp_path / name).write_text("fixture")
    monkeypatch.setattr(decoder, "table", lambda p: rows)
    monkeypatch.setattr(standards, "standards", lambda p: goals)
    monkeypatch.setattr(prints, "verify", lambda p: None)
    monkeypatch.setattr(prints, "jobs", lambda b: [])
    monkeypatch.setattr(render, "verify_cache", lambda p, jobs: {})
    monkeypatch.setattr(
        color, "area_fields", lambda p, jobs: off if jobs[0][1] == "off" else on
    )
    monkeypatch.setattr(
        standards,
        "observe",
        lambda cache, fold, goals, exports: (
            panel,
            {k: [[100_000_000, 100_000_000]] * 64 for k in exports},
        ),
    )
    out = tmp_path / "new"
    marginal.main(
        ["measure", str(out), "--source", str(tmp_path), "--cache", str(tmp_path)]
    )
    path = out / marginal.TEST
    assert list(out.iterdir()) == [path]
    data = read(path)
    assert len(data["weights"]) == 12
    for b, e in marginal.CELLS:
        np.testing.assert_allclose(
            data["weights"][f"{b}/{e}/mean_neutral"],
            color.linear(x, marginal.average(off, off)),
        )
    marginal.main(
        ["evaluate", str(out), "--source", str(tmp_path), "--measurement", str(path)]
    )
    scores = read(out / "marginal.json")["overall"]
    assert scores["mean"]["passing"] == 4 * 64 and scores["palette"]["passing"] == 0
    data["moments"]["first/sepia/mean"][0][0] -= 1
    dump(path, data)
    with pytest.raises(ValueError, match="stale"):
        marginal.evaluate(tmp_path, path)
    off[0] *= 2
    with pytest.raises(ValueError, match="control fit"):
        marginal.measure(out, tmp_path, tmp_path)
