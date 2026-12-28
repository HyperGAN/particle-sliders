"""Use mock image and training data to exercise the confirmation decision."""

import csv

import numpy as np
import pytest

from .. import archive, study
from . import (
    ballot,
    color,
    confirm,
    decoder,
    fuse,
    output_votes,
    palette,
    readout,
    render,
    standards,
    votes,
)
from . import confirm_readout as c

pytestmark = pytest.mark.research


def test_confirmed_panel_requires_visual_gain_and_exact_controls(tmp_path, monkeypatch):
    p = tmp_path
    design = c.DESIGN
    assert design is ballot.design_for("confirm-votes")
    assert list(design.scenes) == list(range(528, 536))
    goals = {
        e: color.curve([v, v])
        for e, v in zip(
            palette.PRINTS, ([0] * 3, [0.2, 0, -0.2], [-0.2, 0, 0.2]), strict=True
        )
    }
    groups = {
        (b, e): {
            "full": [(i, 2) for i in confirm.indices(b)[:16]],
            "capped": [(i, 5) for i in confirm.indices(b)[:16]],
        }
        for b, e in design.cells
    }
    groups[design.cells[-1]]["full"] = []
    monkeypatch.setattr(confirm, "choices", lambda source: groups)
    monkeypatch.setattr(standards, "standards", lambda source: goals)
    monkeypatch.setattr(standards, "locked", lambda source: {"qualified": True})
    with (p / "confirm-parameters.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(decoder.COLUMNS)
        for case in confirm.design(groups):
            w = (
                goals[case.effect]
                if case.target in ("exact", "mean")
                else np.zeros((4, 3))
            )
            for key in case.attempts():
                writer.writerow(
                    [*case.head(*key), *(w.ravel() if case.complete else [""] * 12)]
                )
    rows = design.table(p)
    energy = 200_000_000

    def bank(fold):
        return {
            "source": "test",
            "rows": [
                {
                    "scene": i,
                    "gram": (np.eye(4) * 512**2).tolist(),
                    "energy": dict.fromkeys(palette.PRINTS, energy),
                }
                for i in render.FOLDS[fold]
            ],
        }

    study.dump(p / "color-cal.json", bank("cal"))
    for shard in range(len(design.cells)):
        selected = readout.exports(rows, goals, shard, design)
        values = {}
        for k, (e, w) in selected.items():
            a = round(np.linalg.norm(w) / np.linalg.norm(goals[e]), 3)
            values[k] = [[int(a * energy), int(a * a * energy)]] * 64
        meta = bank("heldout")
        meta["receipt"] = readout.receipt(selected, goals, values, meta)
        study.dump(p / f"test-{shard}.json", meta)
        readout.write(p / f"visible-{shard}.csv", values, design)
    c.evaluate(p, p, p)
    before = archive.read(p / "confirm.json")
    c.evaluate(p, p)
    assert archive.read(p / "confirm.json") == before
    assert before["stock"]["all"]["counts"]["mean"]["visible"] == 21
    assert before["stock"]["all"]["capped"]["mean"]["visible"] == 24
    assert before["stock"]["all"]["capped_vs_full"]["wins"] == 3
    monkeypatch.setattr(render, "verify_cache", lambda cache, jobs: "test")
    black = np.zeros((1, 1, 3), dtype=np.uint8)
    monkeypatch.setattr(
        output_votes, "display", lambda cache, i, w: (black, black + int(np.any(w)))
    )
    output_votes.prepare(p, p, None, design)
    pairs = list(ballot.material(p, None, "confirm-votes"))
    assert len(pairs) == 32
    with (p / "confirm-votes.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(votes.HEAD)
        for ident, (_, on) in pairs:
            for r in votes.READERS:
                writer.writerow([*ident, r, 0, 2 * int(on.any()), 1, 1])
    output_votes.seal(p, p, design)
    monkeypatch.setattr(
        fuse,
        "verify",
        lambda m, cache, weights, i: {
            "scene": i,
            "off_bitwise": True,
            "max_abs": 1e-6,
            "errors_by_weight": {k: [0, 1e-6, 1e-6] for k in weights},
        },
    )
    readout.verify(p, p, None, None, design)
    c.audit(p, p)
    report = archive.read(p / "confirm-audit.json")
    assert report["decision"]["passes"]
    assert report["discount"]["passes"]
    visual = report["visual"]
    visual["styles"]["sepia"]["capped/mean"]["useful"] -= 1
    assert c.decision(before, visual)["passes"]
    assert not c.discount_decision(before, visual, report["decision"])["passes"]
    visual["styles"]["sepia"]["capped/mean"]["useful"] += 1
    clean = before["stock"]["styles"]["sepia"]["counts"]["exact"]
    clean["visible"] -= 1
    assert not c.decision(before, visual)["passes"]
    assert not c.discount_decision(before, visual, c.decision(before, visual))["passes"]
    clean["visible"] += 1
    cyan = visual["styles"]["cyan"]
    assert cyan["visual_agreement/mean"]["useful"] == 24
    cyan["visual_agreement/mean_neutral"]["useful"] = 24
    assert not c.decision(before, visual)["passes"]
    saved = archive.read(p / "confirm-fusion.json")
    saved["off_bitwise"] = False
    study.dump(p / "confirm-fusion.json", saved)
    with pytest.raises(ValueError, match="fusion"):
        c.audit(p, p)
    study.dump(p / "confirm.json", {})
    with pytest.raises(ValueError, match="numerical summary"):
        c.audit(p, p)
