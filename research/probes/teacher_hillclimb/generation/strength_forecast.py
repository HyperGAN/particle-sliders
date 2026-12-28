"""Match training errors by response strength before paying for any new fits."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..policy import COUNT
from . import (
    amplitude,
    consensus_game,
    middle_game,
    sample,
    simulate,
    stock,
    uncertainty,
    votes,
)

ARMS = ("upper", "middle")
PRIOR = ("common", "middle", "full_common")
MODELS = ("raw", "unmatched", "matched")
FILE = "strength-forecast.csv"
HEADER = (*stock.HEAD, "fast_1x", "unmatched_of_80", "matched_of_24")
DRAW = "strength-sample.csv"
COLUMNS = (*stock.HEAD[:3], "priority_weight", "uniform_weight", "cell_weight")


# Frozen in 7131e139, before any strength trial was trained.
FROZEN = {
    amplitude.PLAN: "f2a6c2bedaab18dd325181b58f4fa11cc6375905306c54d5e942ed12e836295b",
    FILE: "29ef921ecafe906a1ee7ec7e8cd85049c5410d3a2409af0d38dc8fd9676c9346",
    DRAW: "ca89459f882897dd2a6c5650b1c5759b197c71147f1677a67f423b7a248f3b75",
}


def verified(source):
    receipts = {name: archive.digest((source / name).read_bytes()) for name in FROZEN}
    require(receipts == FROZEN, "different pre-training records")
    return receipts


def library(source):
    """One row of three observations for each earlier request, ordered by price."""
    catalog = {}
    for tag, trials in (
        (consensus_game.TRIALS, consensus_game.panel()),
        (middle_game.TRIALS, middle_game.panel()),
    ):
        saved = stock.read_exports(source, False, tag)
        for (task, head, ids, coef), row in zip(trials, saved, strict=True):
            name = head[3]
            if name not in PRIOR:
                continue
            key = (*head[:3], name)
            require(
                key not in catalog
                and row[: len(head)] == list(map(str, head))
                and len(ids) == COUNT,
                "incomplete historical training",
            )
            fit = uncertainty.observe(task.gram[ids], coef)
            w = np.array(row[len(head) :], dtype=float).reshape(13, 3)
            catalog[key] = (
                np.linalg.norm(fit.response),
                fit.transform @ (w - fit.weight),
            )
    result = {}
    for e in pixels.EFFECTS:
        rows = [
            [catalog[*key, a] for a in PRIOR]
            for key in consensus_game.tasks()
            if key[1] == e
        ]
        result[e] = tuple(
            np.asarray([[x[k] for x in group] for group in rows]) for k in (0, 1)
        )
    return result


def nearest(size, lengths, residuals):
    """Keep at most one training error per older draw. Break ties in panel order."""
    require(
        lengths.shape == (80, 3)
        and residuals.shape == (80, 3, 13, 3)
        and np.isfinite(lengths).all()
        and np.isfinite(residuals).all()
        and np.isfinite(size),
        "invalid error bank",
    )
    distance = np.abs(lengths - size)
    arm = distance.argmin(1)
    picked = np.argsort(distance.min(1), kind="stable")[:24]
    return residuals[picked, arm[picked]]


def hits(task, ids, coef, history):
    """Forecast shortfalls as failures. The test bank only scores the simulated filters."""
    if len(ids) < COUNT:
        return 0, 0
    fit = uncertainty.observe(task.gram[ids], coef)
    lengths, offsets = history
    chosen = nearest(np.linalg.norm(fit.response), lengths, offsets)
    residuals = np.concatenate((offsets[:, 1], chosen))
    w = fit.weight + np.linalg.solve(fit.transform, residuals)
    goal = pixels.filters(task.effect)[0]
    accepted = pixels.passing(*pixels.readings(task.test, w[:, None], goal))
    counts = accepted.reshape(len(w), 4, 16).sum(-1)
    passed = (counts.sum(-1) >= 52) & (counts.min(-1) >= 8)
    return int(passed[:80].sum()), int(passed[80:].sum())


def probabilities(source):
    history = library(source)
    for t, head, ids, coef in amplitude.panel(source=source):
        if head[3] in ARMS:
            raw = simulate.evaluate(t, ids, coef, dev=True)[0]
            yield [*head, raw, *hits(t, ids, coef, history[t.effect])]


def arrange(rows):
    records = {}
    for r in rows:
        key = tuple(map(str, r[:4]))
        require(key not in records and r[3] in ARMS, "duplicate or wrong arm")
        records[key] = list(map(int, r[-3:]))
    keys = list(amplitude.tasks())
    require(len(records) == len(keys) * 2, "incomplete predictions")
    pair = np.array(
        [[records[c, e, str(seed), a] for c, e, seed in keys] for a in ARMS]
    )
    require(np.all((pair >= 0) & (pair <= [1, 80, 24])), "invalid simulation count")
    weights = sample.allocation(pair[..., 2].T, seed=870000)
    return pair / [1, 80, 24], [[*k, *w] for k, w in zip(keys, weights.T, strict=True)]


def predict(out, source):
    rows = list(probabilities(source))
    _, draw = arrange(rows)
    for name, cols, items in ((FILE, HEADER, rows), (DRAW, COLUMNS, draw)):
        with (out / name).open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(cols)
            writer.writerows(items)


def breakdown(actual, forecast, priority):
    """Report each edit on the full paired panel before describing the half sample."""
    from ..summarize import paired

    shape = (len(stock.CELLS), amplitude.N)
    result = {}
    for e in pixels.EFFECTS:
        keep = [effect == e for _, effect in stock.CELLS]
        upper, middle = actual.reshape(2, *shape)[:, keep]
        expected = forecast.reshape(shape)[keep]
        result[e] = {
            "requests": int(upper.size),
            "middle": int(middle.sum()),
            "upper": int(upper.sum()),
            "game": paired(upper - middle),
            "prediction_pp": float(100 * expected.mean()),
            "sampled": int((priority.reshape(shape)[keep] > 0).sum()),
        }
    return result


def observed(source, rows):
    """Return paired game outcomes in the same order as the forecast panel."""
    results = {}
    for r in votes.records(source / (amplitude.TAG + ".csv"), stock.columns(True)):
        if r[4] not in ARMS:
            continue
        key = tuple(r[: 1 + len(stock.HEAD)])
        require(key not in results, "duplicate trial")
        results[key] = int(r[stock.OUTCOMES.index("nominal")])
    actual = {}
    for row in rows:
        head = tuple(row[: len(stock.HEAD)])
        require(results.pop(("fast", *head)) == int(row[-3]), "different fast score")
        actual[head[:4]] = results.pop(("stock", *head))
    require(not results, "unexpected trial")
    return np.array(
        [[actual[c, e, str(seed), a] for c, e, seed in amplitude.tasks()] for a in ARMS]
    )


def evaluate(source):
    receipts = verified(source)
    rows = list(votes.records(source / FILE, HEADER))
    predictions, draw = arrange(rows)
    require(
        [[str(x) for x in r] for r in draw]
        == list(votes.records(source / DRAW, COLUMNS)),
        "different sample",
    )
    y = observed(source, rows)
    shape = (2, len(stock.CELLS), amplitude.N)
    report = uncertainty.check(
        y.reshape(shape),
        {k: predictions[..., i].reshape(shape) for i, k in enumerate(MODELS)},
        plans=ARMS,
        models=MODELS,
    )
    # Use integer counts for the paired difference before division.
    f = np.rint(24 * (predictions[0, :, 2] - predictions[1, :, 2])) / 24
    w = np.array([r[-3:] for r in draw]).T
    report["by_effect"] = breakdown(y, f, w[0])
    report["sample"] = sample.measure(y[0] - y[1], f, w)
    report["receipts"] = receipts
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("predict", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "predict":
        predict(args.out, args.source)
    else:
        study.dump(args.out / "strength-forecast.json", evaluate(args.source))
