"""Fit two print teachers and calibrate each with the same seventeen gray patches."""

import argparse
import colorsys
import csv
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from . import equalize, shade_measure, simulate, swatches, votes

PLAN = "ramp-plan.json"
FROZEN = "047234f91a3fb4e02a8f6be1ae64d1dba1e065f5c57236dfd7452a5981bbe09f"
WEIGHTS = "ramp-weights.csv"
SCORE = "ramp-fast.json"
TRAIN = ("original", "normalized")
REPEAT = 3
COUNT = 16
COLUMNS = ["palette", "rules", "seed", *(f"w{i}" for i in range(12))]


def endpoints(k):
    require(0 <= k < COUNT, "unknown hue")
    u = colorsys.hsv_to_rgb(k / COUNT, 0.72, 0.80 if k % 2 else 0.49)
    return bytes(np.rint(np.array(u) * 255).astype(np.uint8)).hex().upper(), (
        "F7EFE3" if k < 8 else "FFFFFF"
    )


def gray(w):
    require(w.shape == (4, 3) and np.isfinite(w).all(), "bad filter")
    return (
        np.column_stack(
            [np.repeat(np.linspace(0, 1, 17)[:, None], 3, axis=1), np.ones(17)]
        )
        @ w
    )


def adjust(w, goal):
    """Return a single new setting relative to the unadjusted first export."""
    y = gray(w)
    energy = (y * y).sum()
    return (
        float(np.clip((y * gray(goal)).sum() / energy, 0.85, 1.15))
        if energy > 0
        else 1.0
    )


def predict(w, goal):
    target = gray(goal)
    y = gray(w)
    energy = (target * target).sum()
    require(energy > 0, "no gray change")
    gain = (y * target).sum() / energy
    spill = np.linalg.norm(y - gain * target) / np.sqrt(energy)
    return bool(pixels.passing(gain, spill))


def inputs(k, level):
    w = swatches.curve(*endpoints(k))
    x = swatches.chart(w, level)
    y = x @ w
    longest = np.linalg.svd(y[0], compute_uv=False)[0]
    require(longest > 0, "flat chart")
    scale = float(np.clip(9.6 / longest, 0.25, 4.0))
    return x, y, scale


def describe(k, level):
    x, y, scale = inputs(k, level)
    a, b = endpoints(k)
    return {
        "palette": k,
        "ink": a,
        "paper": b,
        "chart_chroma": swatches.center_map(swatches.curve(a, b), level)[1],
        "seeds": [2230000 + 10 * k + j for j in range(REPEAT)],
        "scale": scale,
        "chart": archive.digest(x.astype("<f8").tobytes() + y.astype("<f8").tobytes()),
    }


def plan(source):
    level = equalize.locked(source)
    return {
        "level": level,
        "config": equalize.budget(source),
        "rows": [describe(k, level) for k in range(COUNT)],
    }


def locked(source):
    path = source / PLAN
    items = archive.read(path)
    require(
        archive.digest(path.read_bytes()) == FROZEN and items == plan(source),
        "changed print trial",
    )
    return items


def jobs(record, shard=None):
    for row in record["rows"]:
        k = row["palette"]
        if shard is None or shard == k % 2:
            for seed in row["seeds"]:
                for rule in TRAIN:
                    yield k, rule, seed


def train(out, source, shard):
    from ..field import fit

    record = locked(source)
    path = out / f"ramp-{shard}.csv"
    previous = None
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for k, rule, seed in jobs(record, shard):
            if previous != k:
                x, y, scale = inputs(k, record["level"])
                previous = k
            s = scale if rule == "normalized" else 1.0
            w = fit(
                x * s, y * s, seed=seed, width=4, release="0.20.0", **record["config"]
            )
            require(np.isfinite(w).all(), "nonfinite export")
            writer.writerow([k, rule, seed, *w.ravel()])
            f.flush()


def read(path, expected):
    for (k, rule, seed), row in zip(
        expected, votes.records(path, COLUMNS), strict=True
    ):
        require(row[:3] == [str(k), rule, str(seed)], "missing or unmatched fit")
        w = np.array(row[3:], float).reshape(4, 3)
        require(np.isfinite(w).all(), "invalid fit")
        yield (k, rule, seed), w


def combine(out, source, parts):
    record = locked(source)
    table = {}
    for j in range(2):
        table.update(read(parts / f"ramp-{j}.csv", jobs(record, j)))
    with (out / WEIGHTS).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for key in jobs(record):
            writer.writerow([*key, *table[key].ravel()])


def exports(source):
    record = locked(source)
    goals = {str(k): swatches.curve(*endpoints(k)) for k in range(COUNT)}
    tests = {e + "/direct": (e, w) for e, w in goals.items()}
    factors = {}
    for (k, rule, seed), w in read(source / WEIGHTS, jobs(record)):
        e = str(k)
        name = f"{e}/{seed}/{rule}"
        factors[name] = adjust(w, goals[e])
        tests[name] = (e, w)
        tests[name + "-adjusted"] = (e, w * factors[name])
    predictions = {k: predict(w, goals[e]) for k, (e, w) in tests.items()}
    return goals, tests, {"factors": factors, "predictions": predictions}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=("plan", "fit", "combine", "fast", *shade_measure.FOLDS)
    )
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--shard", type=int, choices=(0, 1))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.stage == "plan":
        study.dump(a.out / PLAN, plan(a.source))
    elif a.stage == "fit":
        if a.shard is None:
            p.error("need --shard")
        train(a.out, a.source, a.shard)
    elif a.stage == "combine":
        combine(a.out, a.source, a.parts or a.out)
    elif a.stage == "fast":
        study.dump(a.out / SCORE, exports(a.source)[2])
    elif a.cache:
        goals, tests, fast = exports(a.source)
        require(fast == archive.read(a.source / SCORE), "different chart predictions")
        shade_measure.measure_panel(a.out, a.cache, a.stage, goals, tests, "ramp")
    else:
        p.error("need --cache")
