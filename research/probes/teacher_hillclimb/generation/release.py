"""Run the two main drawing comparisons on the pinned 0.20.1 stack."""

import argparse
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .. import study
from ..archive import require
from ..policy import COUNT
from . import consensus, consensus_game, forecast, middle_game, simulate, stock

TAG = "release"
VERSION = "0.20.1"
STACK = {"particle-sliders-core": VERSION, "hypergan": "2.10.1", "particlegan": VERSION}
RANKS = ("clean", "balanced", "breadth", "agreement")
PRICES = (
    "clean",
    "balanced",
    "agreement",
    "minimum",
    "common",
    "full_common",
    "middle",
)
RANK_PAIRS = (
    ("agreement", "balanced"),
    ("agreement", "breadth"),
    ("breadth", "balanced"),
)
PRICE_PAIRS = (
    ("middle", "agreement"),
    ("middle", "balanced"),
    ("middle", "full_common"),
    ("full_common", "agreement"),
    ("common", "agreement"),
    ("common", "minimum"),
    ("agreement", "balanced"),
)


def panel(shard=None, *, ledger=None):
    """The same 104 trials per file during distributed fitting and public replay."""
    if shard is None:
        for j in range(stock.SHARDS):
            yield from panel(j, ledger=ledger)
        return
    parts = (
        (stock.panel(shard), RANKS[:3]),
        (stock.panel(shard, supplement=True), RANKS[3:]),
        (consensus_game.panel(shard, ledger=ledger), PRICES[:5]),
        (middle_game.panel(shard, ledger=ledger), PRICES[5:]),
    )
    for trials, arms in parts:
        for trial in trials:
            if trial[1][3] in arms:
                yield trial


def fit(out, shard):
    from .. import field

    require(all(version(k) == v for k, v in STACK.items()), "wrong release stack")
    stock.fit_trials(
        out, shard, TAG, panel(shard), fit=partial(field.fit, release=VERSION)
    )


def previous(source):
    """All original weights, keyed by the full ordered purchase receipt."""
    result = {}
    for tag in ("game", "ranking", consensus_game.TRIALS, middle_game.TRIALS):
        for row in stock.read_exports(source, False, tag):
            head = tuple(row[: len(stock.HEAD)])
            require(head not in result, "duplicated original")
            result[head] = row
    return result


def match(source, rows):
    earlier = previous(source)
    saved = []
    identical = {}
    for row in rows:
        key = tuple(row[: len(stock.HEAD)])
        old = earlier.pop(key, None)
        require(old is not None, "changed release selection")
        saved.append(old)
        if int(key[4]) == COUNT:
            identical[key[2], key[3]] = old == row
    return saved, identical


def recheck(saved):
    rows = []
    for task, head, params in stock.fitted(saved, panel()):
        w = params["stock"]
        values = [
            "original",
            *head,
            *stock.metrics(task, w),
            stock.wrong_at_one(task, w),
        ]
        rows.append(dict(zip(stock.columns(True), values, strict=True)))
    return rows


def summary(data, identical, ledger, *, prices):
    if prices:
        keys = list(consensus_game.tasks())
        arms, contrasts, n = PRICES, PRICE_PAIRS, consensus_game.N
    else:
        keys = list(stock.tasks())
        arms, contrasts, n = RANKS, RANK_PAIRS, stock.N
    seeds = {k[2] for k in keys}
    shape = (len(stock.CELLS), n)
    values, totals, checks = {}, {}, {}
    for method, rows in data.items():
        chosen = [r for r in rows if r["seed"] in seeds]
        require(len(chosen) == len(arms) * len(keys), "wrong release count")
        report = consensus_game.checked(chosen, arms, n, keys)
        checks[method] = {
            "qualified": report["qualified"],
            "cells": report["cells"],
            "wrong_1x": report["wrong_1x"],
        }
        for arm in arms:
            flags = [r["nominal"] for r in chosen if r["arm"] == arm]
            values[method, arm] = np.array(flags).reshape(shape)
            totals.setdefault(arm, {})[method] = sum(flags)

    for arm in arms:
        before, after = (values[a, arm] for a in ("original", "stock"))
        valid = [
            identical[str(seed), arm] for seed in seeds if (str(seed), arm) in identical
        ]
        totals[arm].update(
            {
                "complete": len(valid),
                "identical_exports": sum(valid),
                "same_pass": int((before == after).sum()),
                "became_pass": int((before < after).sum()),
                "became_fail": int((before > after).sum()),
            }
        )

    records = {}
    for left, right in contrasts:
        costs = np.full(shape, 96)
        if prices:
            group = [row for row in ledger if row[3] == left]
            require([tuple(r[:3]) for r in group] == keys, "changed prices")
            costs = np.array([r[4] for r in group]).reshape(shape)
        changes = {k: values[k, left] - values[k, right] for k in data}
        result = consensus.compare(costs, changes["stock"])
        for gate in ("gain", "cost"):
            result[f"passes_{gate}"] = (
                result.pop(f"{gate}_gate") and checks["stock"]["qualified"]
            )
        result["vs_fast"] = forecast.matrix(changes["fast"], changes["stock"])
        prior = forecast.matrix(changes["original"], changes["stock"])
        prior["original"] = prior.pop("fast")
        prior["release_minus_original"] = prior.pop("stock_minus_fast")
        result["vs_original"] = prior
        records[f"{left}_vs_{right}"] = result
    return {
        "draws": len(seeds),
        "arms": totals,
        "comparisons": records,
        "checks": checks,
    }


def evaluate(out, source, parts=None):
    old, identical = match(
        source, stock.read_exports(parts or source, parts is not None, TAG)
    )
    ledger = []
    data = stock.replay(
        out,
        parts or source,
        TAG,
        panel(ledger=ledger),
        shards=parts is not None,
        raw_wrong=True,
    )
    data["original"] = recheck(old)
    study.dump(
        out / "release.json",
        {
            "stack": STACK,
            "rank": summary(data, identical, ledger, prices=False),
            "prices": summary(data, identical, ledger, prices=True),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "evaluate":
        evaluate(args.out, args.source, args.parts)
    elif args.shard is None:
        p.error("provide --shard")
    else:
        fit(args.out, args.shard)
