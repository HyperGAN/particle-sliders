"""A matched test of the chosen teaching strength on 320 new requests."""

import argparse
import csv
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import (
    length_forecast,
    mode_game,
    simulate,
    stock,
    strength_search,
    teaching,
    units,
)
from . import recovery as r
from . import recovery_game as game
from . import recovery_readout as readout

TAG = "strength-trial"
PLAN = TAG + "-plan.csv"
FROZEN = "1071c96dde9a9f8f383c0c865cd5df6bab0abd629ce8776237c776eefd554d3f"
COLUMNS = [*game.COLUMNS, "length"]
ARMS = ("clean", "paid", "paid95", "full", "full95")
N = r.N[r.REGULAR]
SHARD_SIZE = len(stock.CELLS) * N * len(ARMS) // stock.SHARDS
COMPARISONS = (
    ("full95", "full"),
    ("paid95", "paid"),
    ("paid95", "full95"),
    ("paid95", "full"),
    ("paid", "full95"),
    ("paid", "full"),
)


def tasks(shard=None):
    if shard is not None:
        require(0 <= shard < stock.SHARDS, "unknown shard")
    for j, (c, e) in enumerate(stock.CELLS):
        for i in range(N):
            if shard is None or shard == 2 * j + i // (N // 2):
                yield c, e, 1270000 + 1000 * j + i


def options(source, c, e, seed):
    drawings, original = r.collect(source, r.REGULAR, c, e, seed)
    estimates = {"clean": original["clean"]}
    for a in ("paid", "full"):
        item = original[a]
        estimates[a] = item
        w = item.weight
        estimates[a + "95"] = replace(item, weight=None if w is None else w * 0.95)
    return drawings, estimates


def jobs(source, shard=None):
    images = mode_game.first(source)
    design = teaching.locked(source)

    @cache
    def calibration(effect):
        w = units.goal(effect)
        matrix = length_forecast.transform(design, *design.schedule(w, False))
        return np.linalg.norm(matrix @ w), matrix @ design.errors(effect, False)

    for c, e, seed in tasks(shard):
        g, estimates = options(source, c, e, seed)
        boards = g, images
        for a in ARMS:
            item = estimates[a]
            job, meta, _ = game.lesson(design, TAG, c, e, seed, a, item, boards)
            pred = None
            if item.weight is not None:
                task = job[0]
                t = length_forecast.transform(design, task.fields, task.scale)
                pred = length_forecast.transport(item.weight, t, *calibration(e))
            count = 0 if pred is None else sum(r.score(boards, e, w)[2] for w in pred)
            yield job, [*meta, str(count)], g


def plan(out, source):
    choice = strength_search.develop(source)
    require(
        choice == archive.read(source / strength_search.FILE)
        and choice["qualifies"]
        and choice["factor"] == 0.95,
        "unverified teaching strength",
    )
    with (out / PLAN).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for _, meta, _ in jobs(source):
            writer.writerow(meta)


def checked(source, shard=None):
    return game.compare_plan(
        source / PLAN, FROZEN, COLUMNS, SHARD_SIZE, shard, jobs(source, shard)
    )


def fit(out, source, shard):
    game.train(out, shard, TAG, checked(source, shard))


def forecast(data, ledger, key, divisor):
    truth = {a: data[a][..., 2] for a in ARMS}
    p = {
        a: np.asarray([int(q[key]) for q in ledger[a]]).reshape(y.shape) / divisor
        for a, y in truth.items()
    }
    require(all(np.isin(x, [0, 0.5, 1]).all() for x in p.values()), "invalid forecast")
    return {
        "by_arm": {a: float(v.sum()) for a, v in p.items()},
        "errors": {
            f"{a}/{b}": readout.miss(truth[a] - truth[b], p[a] - p[b])
            for a, b in COMPARISONS
        },
    }


def summarize(data, ledger, *, forecasts=True):
    counts = readout.tally(ARMS, stock.CELLS, N, data, ledger)
    ready = readout.passed_clean(data["clean"]) and not any(
        x["wrong"] for x in counts.values()
    )
    tests = {
        f"{a}/{b}": readout.contrast(data[a], data[b], r.REGULAR)
        for a, b in COMPARISONS
    }
    full = ready and tests["full95/full"]["gain"]
    kept = ready and tests["paid95/paid"]["preserved"]
    panel = {
        "counts": counts,
        "contrasts": tests,
        "controls": ready,
        "gained_full": full,
        "gained_stopped": ready and tests["paid95/paid"]["gain"],
        "preserved_stopped": kept,
        "common_reduction": full and kept,
        "saving": {
            a: ready
            and counts[a]["mean"] <= 60
            and all(tests[f"{a}/{b}"]["preserved"] for b in ("full", "full95"))
            for a in ("paid", "paid95")
        },
    }
    if forecasts:
        panel["forecasts"] = {
            key: forecast(data, ledger, key, d)
            for key, d in (("direct", 1), ("pilot", 2), ("length", 2))
        }
    return panel


def evaluate(out, source, parts=None):
    scores, ledger, estimates = readout.replay(
        out, source, parts, TAG, {TAG: ARMS}, checked(source)
    )
    shape = len(stock.CELLS), N, len(readout.METRICS)
    data, direct = (
        {a: np.asarray(rows[TAG][a]).reshape(shape) for a in ARMS}
        for rows in (scores, estimates)
    )
    result = summarize(data, ledger[TAG])
    result["training"] = readout.training_value(r.REGULAR, data, direct)
    result["estimates"] = summarize(direct, ledger[TAG], forecasts=False)
    study.dump(out / (TAG + ".json"), result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "fit", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    p.add_argument("--parts", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "plan":
        plan(args.out, args.source)
    elif args.stage == "evaluate":
        evaluate(args.out, args.source, args.parts)
    elif args.shard is None:
        p.error("need --shard")
    else:
        fit(args.out, args.source, args.shard)
