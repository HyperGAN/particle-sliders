"""Recheck the common training scale on previously used development requests."""

import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .. import archive, field_control, pixels, study
from ..archive import require
from . import (
    accent,
    breadth,
    few_pairs,
    mode_game,
    release,
    simulate,
    stock,
    support,
    support_pilot,
    teaching,
    units,
)

FILE = "support-units.json"
# 14 is the later interpolation between 13 and 15.
LENGTHS = (13, 11, 15, 9, 17, 14)


def demonstrate(source, w, length):
    method, ref = teaching.relative.winner(source)
    require(ref == 13 and length in LENGTHS, "unexpected unit")
    x = teaching.inputs(teaching.relative.fields(source, w, method))
    a, b, s = units.change_units(x, x @ w, length)
    return support.restrict(a, w), b, s


def calibration(source, bank, train):
    original = archive.read(source / support_pilot.FILE)["rows"]
    frozen = {r["seed"]: r["weight"] for r in original if r["arm"] == "clean"}
    if not train:
        saved = iter(archive.read(source / FILE)["rows"])
    else:
        from .. import field

        require(all(version(k) == v for k, v in release.STACK.items()), "wrong game")
    rows = []
    errors = {(e, n): [] for e in pixels.EFFECTS for n in LENGTHS}
    scores = {n: [] for n in LENGTHS}
    for t, _, e, seed, maps in support_pilot.cases(source):
        w, primary = maps["clean"], pixels.filters(e)[0]
        for length in LENGTHS:
            x, y, s = demonstrate(source, w, length)
            if length == 13:
                f = np.asarray(frozen.pop(seed))
            elif train:
                f = field.fit(
                    x, y, seed=seed, **field_control.locked(), release=release.VERSION
                )
            else:
                old = next(saved)
                f = np.asarray(old["weight"])
            require(
                f.shape == w.shape
                and np.isfinite(f).all()
                and not f[~support.active(w)].any(),
                "invalid masked fit",
            )
            score = support_pilot.joint((t.test, bank), primary, w - primary, f)
            scores[length].append(score)
            errors[e, length].append(f - w)
            if length != 13:
                row = {
                    "seed": seed,
                    "effect": e,
                    "length": length,
                    "scale": s,
                    "weight": f.tolist(),
                    "score": score,
                }
                require(train or old == row, "changed fit")
                rows.append(row)
    require(not frozen and (train or next(saved, None) is None), "extra controls")
    return rows, scores, errors


def evaluate(source, train=False):
    bank = mode_game.first(source)
    rows, scores, errors = calibration(source, bank, train)
    totals = {n: np.zeros((2, 2), int) for n in LENGTHS}
    for j, (c, e) in enumerate(stock.CELLS):
        p = pixels.filters(e)[0]
        for i in range(2, 24):
            t = simulate.draw(e, c, 2010000 + 1000 * j + i, n=breadth.STREAM)
            a, goal = accent.compound(t)
            _, gp, sel, _ = few_pairs.draw(a, 8, source=source)
            estimate = support.estimate(gp, sel)[1]
            for n in LENGTHS:
                require(len(errors[e, n]) == 10, "missing controls")
                for k, w in enumerate((goal, estimate)):
                    for error in errors[e, n]:
                        totals[n][k] += support_pilot.joint(
                            (t.test, bank), p, goal - p, w + error
                        )
    return {
        "rows": rows,
        "summary": {
            str(n): {
                "trained": np.sum(scores[n], 0).tolist(),
                "exact": (totals[n][0] / 10).tolist(),
                "weighted": (totals[n][1] / 10).tolist(),
            }
            for n in LENGTHS
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    study.dump(args.out / FILE, evaluate(args.source, args.fit))
