"""Check activation, score both effects on the same images and keep the earlier fits."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..summarize import paired
from . import (
    accent,
    accent_parts,
    accent_readout,
    geometry,
    recovery,
    simulate,
    stock,
    votes,
)
from . import recovery_readout as rr
from . import support_game as game
from .staged_readout import SHAPE

PRIOR = {"clean": "open_clean", "protected": "open_protected"}
ARMS = (*game.ARMS, *PRIOR.values())
METRICS = (*rr.METRICS, "both_drawings", "both_photos", "both_joint")
PRIMARY = "protected/open_protected"
CHANGES = (
    ("clean", "open_clean"),
    ("protected", "open_protected"),
    ("weighted", "unmasked"),
    ("weighted", "open_protected"),
    ("weighted", "protected"),
    ("unmasked", "open_protected"),
)
FORECAST = ("direct", "add", "product")


def score(boards, row, w):
    if w is None:
        return [0] * len(METRICS)
    combined = accent_readout.score(boards, row, w)
    primary = pixels.filters(row["effect"])[0]
    tint = accent.tint(row["effect"], int(row["seed"]))[0]
    hits = [accent_parts.decisions(g, primary, tint, w) for g in boards]
    require([x[0] for x in hits] == combined[:2], "different combined score")
    a, b = (x[1] for x in hits)
    return [*combined, a, b, a * b]


def probabilities(predictions):
    """The direct check is binary. Each pilot prediction counts hits in ten games."""
    return {
        a: np.asarray(rows, int).reshape(*SHAPE, 3) / [1, 10, 10]
        for a, rows in predictions.items()
    }


def read(source, out, parts):
    photos = geometry.bank(
        archive.read(source / rr.FILE),
        rr.FOLD,
        archive.read(source / "subjects-test.json")["source"],
    )
    old = {}
    saved = stock.read_exports(source, False, "accent")
    grades = votes.records(source / "accent.csv", [*stock.HEAD, *rr.METRICS])
    for w, g in zip(saved, grades, strict=True):
        require(w[:6] == g[:6], "earlier scores mismatch")
        if w[3] in PRIOR:
            old[int(w[2]), w[3]] = w, g
    fresh = stock.read_exports(parts or source, parts is not None, game.TAG)
    answers, estimates, predictions = ({a: [] for a in ARMS} for _ in range(3))
    with (
        (out / "support.csv").open("w", newline="") as f,
        (out / "support-estimates.csv").open("w", newline="") as d,
    ):
        trained, direct = (csv.writer(fp, lineterminator="\n") for fp in (f, d))
        for writer in (trained, direct):
            writer.writerow([*stock.HEAD, *METRICS])
        for (job, row, drawings), saved in zip(
            game.checked(source), fresh, strict=True
        ):
            ((lesson, head, w),) = stock.fitted([saved], [job])
            _, _, seed, arm, *_ = head
            boards = drawings, photos
            supplied = None if job[3] is None else job[3][0]
            if lesson.masked and supplied is not None:
                require(
                    not w["stock"][~game.support.active(supplied)].any(),
                    "inactive coefficient changed",
                )
            before = score(boards, row, supplied)
            fitted = score(boards, row, w["stock"])
            trained.writerow([*head, *fitted])
            direct.writerow([*head, *before])
            answers[arm].append(fitted)
            estimates[arm].append(before)
            predictions[arm].append([int(row[k]) for k in FORECAST])
            if arm in PRIOR:
                key = PRIOR[arm]
                prior, original = old.pop((seed, arm))
                require(
                    prior[:5] == saved[:5] and row["previous"] == prior[5],
                    "different previous fit",
                )
                previous = (*job[:1], [*head[:5], prior[5]], *job[2:])
                ((_, _, ref),) = stock.fitted([prior], [previous])
                baseline = score(boards, row, ref["stock"])
                require(
                    baseline[:4] == list(map(int, original[6:])),
                    "changed previous result",
                )
                answers[key].append(baseline)
                estimates[key].append(before)
                predictions[key].append(
                    [int(row[k]) for k in ("direct", "all_add", "all_product")]
                )
    require(not old, "unmatched previous attempts")
    with (out / "support-weights.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(stock.WEIGHTS)
        writer.writerows(fresh)

    def reshape(data, n):
        return {a: np.asarray(v, int).reshape(*SHAPE, n) for a, v in data.items()}

    return (
        reshape(answers, len(METRICS)),
        reshape(estimates, len(METRICS)),
        probabilities(predictions),
    )


def tally(data):
    counts = {}
    for arm, x in data.items():
        require(
            np.isin(x, [0, 1]).all() and np.all(x[..., 4:] <= x[..., :3]),
            "invalid separate score",
        )
        counts[arm] = {
            "totals": dict(zip(METRICS, x.sum((0, 1)).tolist(), strict=True)),
            "minimum": x.sum(1).min(0).tolist(),
            "by_edit": {
                e: x[[k == e for c, k in stock.CELLS]].sum((0, 1)).tolist()
                for e in pixels.EFFECTS
            },
        }
    controls = {
        kind: all(
            rr.passed_clean(data[a][..., indices]) for a in ("open_clean", "clean")
        )
        for kind, indices in (("combined", [0, 1, 2, 3]), ("both", [4, 5, 6, 3]))
    }
    tests = {}
    for a, b in CHANGES:
        old, new = data[b], data[a]
        combined = rr.contrast(new[..., :4], old[..., :4], recovery.REGULAR)
        separate = rr.contrast(
            new[..., [4, 5, 6, 3]], old[..., [4, 5, 6, 3]], recovery.REGULAR
        )
        k = separate["metrics"]["joint"]
        level = 5 if (a, b) in CHANGES[-2:] else 10
        benefit = bool(
            k["difference_pp"] >= level
            and k["interval_pp"][0] > 0
            and k["worst_cell_pp"] >= -5
        )
        tests[a + "/" + b] = {
            "combined": combined["metrics"],
            "both": separate["metrics"],
            "separate_gain": benefit,
            "preserved": combined["preserved"],
            "credit": bool(
                controls["combined"]
                and benefit
                and combined["preserved"]
                and not (new[..., 3].any() or old[..., 3].any())
                and (level == 5 or a == "clean" or tests["clean/open_clean"]["credit"])
            ),
        }
    return {"counts": counts, "controls": controls, "tests": tests}


def forecast(actual, estimate):
    group = {"pooled": np.ones(len(stock.CELLS), bool)}
    group.update(
        {e: np.array([k == e for c, k in stock.CELLS]) for e in pixels.EFFECTS}
    )
    result = {}
    for key, use in group.items():
        error = paired(actual[use] - estimate[use])
        left, right = error["interval_pp"]
        result[key] = {
            "game": round(100 * float(actual[use].mean()), 3),
            "forecast": round(100 * float(estimate[use].mean()), 3),
            "error": error["difference_pp"],
            "interval_pp": [left, right],
            "inside": left > -5 and right < 5,
        }
    return {"groups": result, "within_five": all(z["inside"] for z in result.values())}


def evaluate(source, out, parts=None):
    trained, direct, pred = read(source, out, parts)
    require(
        all(
            np.isin(v[..., 0], [0, 1]).all() and ((0 <= v) & (v <= 1)).all()
            for v in pred.values()
        ),
        "invalid forecasts",
    )
    tests = {}
    for a, b in CHANGES:
        change = trained[a][..., 6] - trained[b][..., 6]
        tests[a + "/" + b] = {
            method: forecast(change, (pred[a] - pred[b])[..., i])
            for i, method in enumerate(FORECAST)
        }
    return {
        "game": tally(trained),
        "direct": tally(direct),
        "predictions": tests,
        "primary": PRIMARY,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    study.dump(a.out / "support.json", evaluate(a.source, a.out, a.parts))
