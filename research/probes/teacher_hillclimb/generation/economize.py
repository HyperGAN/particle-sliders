"""Repeat eligible lower-budget policies on the same stock-game and print requests."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import agreement, breadth, flex, retry, saving, stock, trim
from . import simulate as s

ARMS = ("trim", "flex")


def plans():
    require(
        archive.read(s.DATA / "trim-test.json")["targeted"]["gate"],
        "fixed cut did not advance",
    )
    rules = {"trim": trim.locked()}
    if archive.read(s.DATA / "flex-test.json")["targeted"]["advance"]:
        rules["flex"] = flex.locked()
    require(tuple(rules) == ARMS, "unexpected budget comparison")
    return rules


def choices(table, seed, rank, rules, observe, *, order=None):
    if order is None:
        order = retry.schedule(32, seed)
    full = saving.buy(table, order, None)
    initial = saving.buy(table, order, saving.MANDATORY)
    observed = observe(initial)
    result = {}
    for name, rule in rules.items():
        if name == "trim":
            mask = trim.pay(initial, observed, order, rank, rule)
        else:
            require(name == "flex", "unknown budget")
            mask = saving.buy(table, order, rule)
        require(
            not (mask & ~full).any()
            and not (initial & ~mask).any()
            and np.array_equal(
                (mask & table.valid).any(1), (full & table.valid).any(1)
            ),
            "different opportunities",
        )
        result[name] = observe(mask).pick(rank), mask
    return result


def panel(shard=None, *, ledger=None):
    rank = agreement.ranks()[1]
    rules = plans()
    scoring = study.locked()[1]
    for c, e, seed in stock.tasks(shard):
        task = s.draw(e, c, seed, n=breadth.STREAM)
        table = saving.view(task, "targeted")

        def observations(mask, t=task, view=table):
            return saving.observations(t, view, mask, scoring)

        variants = choices(table, seed, rank, rules, observations)
        for name, (ids, mask) in variants.items():
            cost = 32 + int(mask.sum())
            if ledger is not None:
                ledger.append([c, e, seed, name, cost])
            yield stock.packet(task, c, name, ids, mask, cost=cost)


def report(rows, arm, ledger):
    info = stock.report(rows, ("clean", "agreement", arm))
    before = [r for r in rows if r["arm"] == "agreement"]
    after = [r for r in rows if r["arm"] == arm]
    charges = [r for r in ledger if r[3] == arm]
    require(
        charges and [tuple(x[:3]) for x in charges] == list(stock.tasks()),
        "wrong costs",
    )
    shape = len(stock.CELLS), stock.N
    delta = np.array(
        [a["nominal"] - b["nominal"] for a, b in zip(after, before, strict=True)]
    ).reshape(shape)
    require(
        all(a["teachers"] == b["teachers"] for a, b in zip(after, before, strict=True)),
        "changed fill count",
    )
    costs = np.array([r[4] for r in charges]).reshape(shape)
    require((costs >= 64).all() and (costs <= 96).all(), "invalid charges")
    checks = saving.compare(costs, delta)
    require(
        checks["paired"] == info[f"{arm}_against"]["agreement"]["raw"],
        "unpaired outcomes",
    )
    info.update(checks)
    info["gate"] = info["gate"] and info["qualified"]
    return info


def evaluate(out, source, *, shards=False):
    ledger = []
    data = stock.replay(out, source, "budget", panel(ledger=ledger), shards=shards)
    with (out / "budget-cost.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["condition", "effect", "seed", "arm", "renders"])
        writer.writerows(ledger)
    stock.add_controls(data, source / "game.csv", ("clean",))
    stock.add_controls(data, source / "ranking.csv", ("agreement",))
    result = {
        k: {a: report(group, a, ledger) for a in ARMS} for k, group in data.items()
    }
    study.dump(out / "budget.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    p.add_argument("--source", type=Path, default=s.DATA)
    p.add_argument("--combine", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "evaluate":
        evaluate(args.out, args.source, shards=args.combine)
    else:
        if args.shard is None:
            p.error("specify --shard for training")
        stock.fit_trials(args.out, args.shard, "budget", panel(args.shard))
