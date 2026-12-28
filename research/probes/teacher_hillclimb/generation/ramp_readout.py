"""Compare calibration and a change of units, pairing complete palettes."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..summarize import paired
from . import color, ramp, shade_measure, simulate, standards, swatches

ARMS = ("original", "original-adjusted", "normalized", "normalized-adjusted")


def rows(source):
    goals, tests, fast = ramp.exports(source)
    require(fast == archive.read(source / ramp.SCORE), "changed gray predictions")
    result = {k: {} for k in tests}
    for fold in shade_measure.FOLDS:
        gram, visible = shade_measure.replay(source, fold, goals, tests, "ramp")
        for k, (e, w) in tests.items():
            raw = color.summary(pixels.passing(*pixels.readings(gram, w, goals[e])))
            display = visible[k]
            result[k][fold] = {
                "raw": raw,
                "display": display,
                "passed": bool(raw["working"] and display["working"]),
            }
    return result, fast["predictions"]


def uncertainty(per_palette):
    require(per_palette.shape == (ramp.COUNT, ramp.REPEAT), "unpaired colors")
    sample = paired(per_palette.mean(1)[None])
    return {
        "difference_pp": sample["difference_pp"],
        "interval_pp": sample["interval_pp"],
    }


def contrast(a, b, fast_a, fast_b):
    change = a - b
    forecast = fast_a - fast_b
    trial = uncertainty(change)
    miss = uncertainty(change - forecast)
    more = int(a.all(1).sum() - b.all(1).sum())
    lo, hi = miss["interval_pp"]
    return {
        **trial,
        "gains": int((change > 0).sum()),
        "losses": int((change < 0).sum()),
        "per_seed": change.sum(0).tolist(),
        "extra_all_seeds": more,
        "qualified": bool(
            trial["difference_pp"] >= 25 and trial["interval_pp"][0] > 0 and more >= 3
        ),
        "gray_pp": round(float(100 * forecast.mean()), 3),
        "miss": miss,
        "within_five_points": -5 < lo <= hi < 5,
    }


def describe(pair):
    return {
        "working": int(pair.sum()),
        "each": pair.sum(0).tolist(),
        "all_seeds": int(pair.all(1).sum()),
        "by_color": pair.sum(1).tolist(),
    }


def panel(scores, fast, record):
    actual, predicted = {}, {}
    passed = {
        key: all(bank["passed"] for bank in p.values()) for key, p in scores.items()
    }
    direct = [int(passed[f"{k}/direct"]) for k in range(ramp.COUNT)]
    for arm in ARMS:
        ids = [
            [f"{row['palette']}/{seed}/{arm}" for seed in row["seeds"]]
            for row in record["rows"]
        ]
        actual[arm] = np.array([[passed[k] for k in group] for group in ids], int)
        predicted[arm] = np.array([[fast[k] for k in group] for group in ids], int)
    return {
        "direct": sum(direct),
        "counts": {k: describe(v) for k, v in actual.items()},
        "fast": {k: describe(v) for k, v in predicted.items()},
        "comparisons": {
            a + "/" + b: contrast(actual[a], actual[b], predicted[a], predicted[b])
            for a, b in (
                ("original-adjusted", "original"),
                ("normalized", "original"),
                ("normalized-adjusted", "normalized"),
                ("normalized-adjusted", "original"),
            )
        },
        "results": scores,
    }


def development(source):
    weights = swatches.fitted(source)
    result = {}
    for e in swatches.COLORS:
        goal, learned = (weights[e, "swatch", method] for method in ("direct", "stock"))
        factor = ramp.adjust(learned, goal)
        record = {"factor": factor}
        for fold in shade_measure.FOLDS:
            gram = standards.bank(
                archive.read(source / f"swatch-{fold}-test.json"), fold
            )
            record[fold] = color.summary(
                pixels.passing(*pixels.readings(gram, learned * factor, goal))
            )
        result[e] = record
    return result


def evaluate(source):
    scores, fast = rows(source)
    return {
        "development": development(source),
        **panel(scores, fast, ramp.locked(source)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    study.dump(a.out / "ramp.json", evaluate(a.source))
