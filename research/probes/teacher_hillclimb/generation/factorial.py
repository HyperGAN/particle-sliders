"""Hold purchases fixed in count and vary retry placement and teaching target."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .. import study
from ..archive import require
from ..summarize import paired
from . import (
    agreement,
    breadth,
    consensus,
    forecast,
    middle,
    middle_game,
    saving,
    stock,
    votes,
)
from . import consensus_game as g
from . import simulate as s

TAG = "factorial"
PLAN = TAG + "-plan.csv"
COLUMNS = [*stock.HEAD, "renders", "fast_1x"]
ARMS = ("random_direct", "random_median", "placed_direct", "middle")
EDGES = {
    "target": ("middle", "placed_direct"),
    "placement": ("middle", "random_median"),
    "target_when_random": ("random_median", "random_direct"),
    "placement_when_direct": ("placed_direct", "random_direct"),
}


def menu(shard=None):
    """Construct four paired treatments from the same minimum purchases."""
    scoring, rank = study.locked()[1], agreement.ranks()[1]
    plan, rule = middle.locked()[0], consensus.locked()
    for c, e, seed in g.tasks(shard):
        task = s.draw(e, c, seed, n=breadth.STREAM)
        for reader in saving.READERS:
            if reader == "coarse" and seed % 1000 >= g.N // 2:
                continue
            prefix = "" if reader == "targeted" else "coarse_"
            table, full, second = middle.setup(task, reader, scoring, rank)
            placed = second.pay(plan)
            shuffled = second.pay(plan, random_seed=seed)
            cost = 32 + int(placed.sum())
            require(placed.sum() == shuffled.sum(), "unequal spend")
            for i, mask in enumerate((shuffled, placed)):
                require(
                    not (mask & ~full).any() and not (second.initial & ~mask).any(),
                    "changed initial purchases",
                )
                ids = saving.choose(task, table, mask, scoring, rank)
                for j in (0, 1):
                    name = prefix + ARMS[2 * i + j]
                    _, head, scenes, coef = stock.packet(
                        task, c, name, ids, mask, cost=cost
                    )
                    if j:
                        coef, _ = consensus.targets(task.gram[scenes], coef, rule)
                    yield task, head, scenes, coef, cost


def panel(shard=None):
    for task, head, ids, coef, _ in menu(shard):
        if head[3] not in ("middle", "coarse_middle"):
            yield task, head, ids, coef


def predict(out):
    with (out / PLAN).open("w", newline="") as f:
        write = csv.writer(f, lineterminator="\n")
        write.writerow(COLUMNS)
        for t, head, scenes, coef, cost in menu():
            raw = s.evaluate(t, scenes, coef, dev=True)[0]
            write.writerow([*head, cost, raw])


def effects(values, qualified):
    differences = {k: values[x] - values[y] for k, (x, y) in EDGES.items()}
    report = {k: paired(d) for k, d in differences.items()}
    for k in ("target", "placement"):
        d = differences[k]
        result = report[k]
        lo, hi = paired(d, quantiles=(0.0125, 0.9875))["interval_pp"]
        worst = float(d.mean(axis=1).min())
        result["interval_97_5_pp"] = [lo, hi]
        result["worst_cell_pp"] = round(100 * worst, 3)
        if qualified is not None:
            result["positive"] = bool(qualified and lo > 0)
            result["large"] = bool(
                result["positive"] and d.mean() >= 0.05 and worst >= -0.05
            )
    report["interaction"] = paired(
        differences["placement"] - differences["placement_when_direct"]
    )
    return report, differences


def summarize(data, plan, costs, coarse):
    prefix = "coarse_" if coarse else ""
    n = g.N // 2 if coarse else g.N
    keys = [t for t in g.tasks() if t[2] % 1000 < n]
    names = [prefix + a for a in ARMS]
    fees = [costs[(*k, names[-1])] for k in keys]
    require(all(74 <= x <= 96 for x in fees), "bad retry cost")
    selections = {}
    changes = {}
    summary = {"requests": len(keys), "mean_renders": float(np.mean(fees))}
    for method in forecast.LEARNERS:
        rows = data[method]
        checked = g.checked(rows, ("clean", *names), n, keys)
        cells = {}
        for name, arm in zip(names, ARMS, strict=True):
            group = [r for r in rows if r["arm"] == name]
            head = [tuple(str(r[k]) for k in stock.HEAD) for r in group]
            require(selections.setdefault(arm, head) == head, "different teachers")
            for h, r, cost in zip(head, group, fees, strict=True):
                require(h in plan and plan[h][0] == cost, "different purchases")
                if method == "fast":
                    require(r["nominal"] == plan[h][1], "changed forecast")
            cells[arm] = np.array([r["nominal"] for r in group]).reshape(
                len(stock.CELLS), n
            )
        # Component credit belongs to the two targeted game contrasts only.
        credit = checked["qualified"] if method == "stock" and not coarse else None
        contrasts, changes[method] = effects(cells, credit)
        summary[method] = {
            "qualified": checked["qualified"],
            "wrong_1x": checked["wrong_1x"],
            "cells": checked["cells"],
            "raw": {k: int(v.sum()) for k, v in cells.items()},
            "edges": contrasts,
        }
    for a, b in (ARMS[:2], ARMS[2:]):
        require(
            [r[4:] for r in selections[a]] == [r[4:] for r in selections[b]],
            "target changed selection",
        )
    require(
        [r[4] for r in selections[ARMS[0]]] == [r[4] for r in selections[ARMS[2]]],
        "different fill",
    )
    summary["forecasts"] = {
        k: forecast.matrix(*(changes[method][k] for method in forecast.LEARNERS))
        for k in EDGES
    }
    return summary


def evaluate(out, source, *, shards=False):
    data = stock.replay(out, source, TAG, panel(), shards=shards, raw_wrong=True)
    require(len(data["stock"]) == 720, "missing factorial fits")
    controls = out if shards else source
    stock.add_controls(data, controls / f"{g.TRIALS}.csv", ("clean",), raw_wrong=True)
    stock.add_controls(
        data,
        controls / f"{middle_game.TRIALS}.csv",
        ("middle", "coarse_middle"),
        raw_wrong=True,
    )
    receipts = list(
        votes.records(controls / f"{middle_game.TRIALS}-cost.csv", g.LEDGER)
    )
    costs = {(r[0], r[1], int(r[2]), r[3]): int(r[4]) for r in receipts}
    locked = list(votes.records(s.DATA / PLAN, COLUMNS))
    plan = {tuple(r[:6]): tuple(map(int, r[6:])) for r in locked}
    require(
        len(receipts) == len(costs) == 480 and len(plan) == len(locked) == 960,
        "bad plan",
    )
    study.dump(
        out / f"{TAG}.json",
        {k: summarize(data, plan, costs, k == "coarse") for k in saving.READERS},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("predict", "fit", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=s.DATA)
    p.add_argument("--combine", action="store_true")
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "predict":
        predict(args.out)
    elif args.stage == "evaluate":
        evaluate(args.out, args.source, shards=args.combine)
    elif args.shard is None:
        p.error("specify --shard for training")
    else:
        stock.fit_trials(args.out, args.shard, TAG, panel(args.shard))
