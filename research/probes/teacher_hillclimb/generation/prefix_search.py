"""Fit a dose and a residual multiplier using only earlier game trajectories."""

import csv
from itertools import product

import numpy as np

from .. import pixels
from ..archive import require
from . import mode_game, prefix, stock, units
from . import recovery as r

GRID = np.array(list(product(range(11), repeat=2))) / 8
KINDS = ("fixed", "adaptive")
FORECAST = "prefix-forecast.csv"
COLUMNS = [*stock.HEAD, "step", "raw", "adjusted"]
FROZEN = "a09e76c3e299e2af43730cc5ffef36b52807f4d66fe3d2b0096915dd66d18f41"
WEIGHT_SHA = "ec221f4d68246089e1b8848689504b792e969c563935eb210b7bc89af54ec2c0"


def kind(arm):
    return "fixed" if arm == "fixed_paid" else "adaptive"


def project(t, target, snapshot, rules):
    """Dose uses only the training design. All candidates share the same snapshot."""
    gram = t.gram.mean(axis=0) + 1.0e-8 * np.eye(13)
    weighted = gram @ target
    norm2 = (target * weighted).sum()
    require(norm2 > 1.0e-12, "empty training signal")
    d = (snapshot * weighted).sum() / norm2
    orthogonal = snapshot - d * target
    a, b = np.asarray(rules, dtype=float).T[:, :, None, None]
    predicted = (1 + a * (d - 1)) * target + b * orthogonal
    # Keep the raw snapshot exact, even near the pass threshold.
    predicted[((a == 1) & (b == 1)).ravel()] = snapshot
    return predicted


def passing(boards, e, weights):
    target = units.goal(e)
    n = len(weights)
    passed = np.ones(n, bool)
    for gram in boards:
        valid = (target * (gram @ target)).sum((1, 2)) > 1e-12
        hits = np.zeros((n, 64), bool)
        hits[:, valid] = pixels.passing(
            *pixels.readings(gram[valid], weights[:, None], target)
        )
        counts = hits.reshape(n, 4, 16).sum(-1)
        passed &= (counts.min(1) >= 8) & (counts.sum(1) >= 52)
    return passed


def select(errors):
    """40 regular and 32 placement examples per presentation, equal panel weights."""
    regular, placement = (np.asarray(errors[k]) for k in r.PANELS)
    require(
        regular.shape == (40, len(GRID))
        and placement.shape == (32, len(GRID))
        and regular.dtype == placement.dtype == bool,
        "wrong error panel",
    )
    # Express the mean of the two miss rates in units of 1/320.
    weighted = regular.sum(0) * 4 + placement.sum(0) * 5
    distance = ((GRID - 1) ** 2).sum(1)
    best = int(np.lexsort((GRID[:, 1], GRID[:, 0], distance, weighted))[0])
    return {
        "rule": GRID[best].tolist(),
        "errors": {
            k: int(np.asarray(batch)[:, best].sum()) for k, batch in errors.items()
        },
        "weighted": int(weighted[best]),
        "all_weighted": weighted.tolist(),
    }


def earliest(summaries):
    totals = {s: sum(x[k]["weighted"] for k in KINDS) for s, x in summaries.items()}
    return min(s for s, v in totals.items() if 100 * (v - min(totals.values())) <= 640)


def develop(out, source, parts=None):
    errors = {
        s: {method: {k: [] for k in r.PANELS} for method in KINDS} for s in prefix.EARLY
    }
    photos = mode_game.first(source)
    for (t, head, _, w), draws, path in prefix.trials(prefix.OLD, out, source, parts):
        boards, e = (draws, photos), head[1]
        k = r.REGULAR if e in pixels.EFFECTS else r.LOCATION
        observed = r.score(boards, e, path[prefix.HORIZON])[2]
        for step in prefix.EARLY:
            choices = project(t, w[0], path[step], GRID)
            errors[step][kind(head[3])][k].append(
                passing(boards, e, choices) != observed
            )
    summaries = {s: {m: select(v[m]) for m in KINDS} for s, v in errors.items()}
    step = earliest(summaries)
    return {
        "step": step,
        "rules": {m: summaries[step][m]["rule"] for m in KINDS},
        "grid": GRID.tolist(),
        "candidates": {str(s): x for s, x in summaries.items()},
    }


def predict(out, source, parts=None):
    rule = prefix.choice(source)
    s = rule["step"]
    photos = mode_game.first(source)
    with (out / FORECAST).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for (t, head, _, w), g, path in prefix.trials(prefix.NEW, out, source, parts):
            raw = path[s]
            (adjusted,) = project(t, w[0], raw, [rule["rules"][kind(head[3])]])
            predictions = [r.score((g, photos), head[1], x)[2] for x in (raw, adjusted)]
            writer.writerow([*head, s, *predictions])
