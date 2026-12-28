"""Measure a chart intervention and separate it from changing the fitted objective."""

from .. import archive, study
from ..archive import require
from . import charts, confirm, confirm_readout, output_votes, readout

DESIGN = readout.Panel(
    "charts", "heldout", confirm.CELLS, charts.table, include_fast=True
)
PHOTO = ("common", "photo_mean")
CHART = ("common", "chart_mean")
ORIGINAL = ("original", "mean")
RIDGE = ("ridge", "mean")
KEYS = [("common", t) for t in charts.TRIALS] + [
    (a, t) for a in ("original", "ridge") for t in charts.TARGETS[1:]
]


def matches(row, key):
    return (row["arm"], row["target"]) == key


def against_ridge(rows, arm, j):
    """One direct fit per request. Never count that same fit as three successes."""
    left, right = [], []
    for r in rows:
        if matches(r, arm) and int(r["seed"]) % 10 == j:
            left.append(dict(r, seed=""))
        if matches(r, RIDGE):
            require(r["seed"] in ("", None), "unexpected ridge seed")
            right.append(dict(r, seed=""))
    requests = {(r["block"], r["effect"]) for r in rows}
    require(len(left) == len(right) == len(requests), "unmatched ridge fits")
    return readout.compare(left + right, arm, RIDGE)


def counts(rows):
    trials = {}
    for key in KEYS:
        selection = [r for r in rows if matches(r, key)]
        expected = len({(r["effect"], r["block"]) for r in rows})
        if key[0] != "ridge":
            expected *= 3
        require(len(selection) == expected, "missing chart attempts")
        trials["/".join(key)] = readout.totals(selection)
    return {
        "counts": trials,
        "map_vs_original": readout.compare(rows, PHOTO, ORIGINAL),
        "chart_vs_map": readout.compare(rows, CHART, PHOTO),
        "chart_vs_original": readout.compare(rows, CHART, ORIGINAL),
        "chart_vs_ridge": [against_ridge(rows, CHART, j) for j in range(3)],
    }


def evaluate(out, source, parts=None):
    rows, checks = readout.scored(out, source, parts, DESIGN)
    result = {
        "all": counts(rows),
        "styles": {
            e: counts([r for r in rows if r["effect"] == e]) for e in DESIGN.styles
        },
        "cells": {
            f"{b}/{e}": counts([r for r in rows if (r["block"], r["effect"]) == (b, e)])
            for b, e in DESIGN.cells
        },
        "controls": checks,
        "chart_sha256": charts.SHA256,
        "previous": archive.digest((source / "confirm-parameters.csv").read_bytes()),
    }
    earlier = archive.read(source / "confirm.json")
    require(earlier["controls"] == checks, "different reference check")
    for label, group in result["cells"].items():
        for a, learner in (("original", "stock"), ("ridge", "fast")):
            for t in charts.TARGETS[1:]:
                require(
                    earlier[learner]["cells"][label]["counts"][t]
                    == group["counts"][f"{a}/{t}"],
                    "different earlier score",
                )
    if out is not None:
        study.dump(out / "charts.json", result)
    return result


def decision(data, visual):
    def wins(scores, measure, strict):
        candidate = scores["common/chart_mean"][measure]
        opponents = [scores["/".join(k)][measure] for k in (PHOTO, ORIGINAL)]
        return candidate > max(opponents) if strict else candidate >= max(opponents)

    improves = wins(data["all"]["counts"], "visible", True)
    tests = {}
    for e in DESIGN.styles:
        scores = data["styles"][e]["counts"]
        images = visual["styles"][e]
        candidate = scores["common/chart_mean"]
        exact = [scores[f"common/{a}_exact"] for a in charts.BASIS]
        tests[e] = {
            "reference": all(
                t["working"] == (float(k) == 1) for k, t in data["controls"][e].items()
            ),
            "clean": all(r["visible"] == 12 for r in exact),
            "specific": all(r["other"] == 0 for r in [*exact, candidate]),
            "enough": candidate["visible"] >= 8,
            "preserved": wins(scores, "visible", False),
            "beats_neutral": candidate["visible"]
            > scores["common/chart_mean_neutral"]["visible"],
            "visual_preserved": wins(images, "useful", False),
            "visual_beats_neutral": images["common/chart_mean"]["useful"]
            > images["common/chart_mean_neutral"]["useful"],
        }
    return {
        "overall_gain": improves,
        "styles": tests,
        "passes": improves and all(all(r.values()) for r in tests.values()),
    }


def audit(out, source):
    visual = output_votes.evaluate(source, DESIGN)
    data = evaluate(None, source)
    require(archive.read(source / "charts.json") == data, "different chart summary")
    study.dump(
        out / "charts-audit.json",
        {
            "visual": visual,
            "fusion_sha256": confirm_readout.checked_fusion(source, DESIGN),
            "decision": decision(data, visual),
        },
    )


if __name__ == "__main__":
    confirm_readout.run(__doc__, DESIGN, evaluate, audit)
