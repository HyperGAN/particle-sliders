"""Recheck the two fallback policies on the frozen 240-request RGB game.

Train only newly filled requests, using fit OUT --shard I for each stock
shard. Run evaluate OUT --combine to combine those shards. For portable
replay, use evaluate OUT --source DIR with the combined rescue-game-weights.csv.
The original game.csv and ranking.csv supply the unchanged controls.
"""

import argparse
import csv
from pathlib import Path

from .. import study
from ..archive import require
from ..policy import COUNT
from . import rescue, stock
from . import simulate as s

TAG = "rescue-game"
BASELINES = ("balanced", "agreement")


def panel(shard=None, *, ledger=None):
    """Reconstruct both original selections without opening any test outcomes."""

    def original(arm):
        for trial in stock.panel(shard, supplement=arm == "agreement"):
            if trial[1][3] == arm:
                yield trial

    for pair in zip(*(original(a) for a in BASELINES), strict=True):
        require(pair[0][1][:3] == pair[1][1][:3], "unpaired game controls")
        for task, before, _, _ in pair:
            condition, _, _, arm, filled, fingerprint = before
            ids, paid = rescue.select(task, arm)
            trial = stock.packet(task, condition, arm + "_rescue", ids, paid)
            after = trial[1]
            require(after[4] >= filled, "lost teachers")
            # The packet hash binds paid mask, ordered IDs and actual training scenes.
            if filled == COUNT:
                require(after[5] == fingerprint, "changed complete selection")
            if ledger is not None:
                ledger.append((before, after))
            if filled < COUNT == after[4]:
                yield trial


def merge(rows, ledger):
    """Bind baseline selection hashes to the previous results, then reuse them."""

    def head(row):
        return tuple(row[k] for k in stock.HEAD)

    available = {head(r): r for r in rows}
    require(len(available) == len(rows), "duplicate outcome")
    full = [r for r in rows if r["arm"] in ("clean", *BASELINES)]
    for before, after in ledger:
        require(tuple(before) in available, "missing or changed baseline")
        prior = available[tuple(before)]
        if before[4] < COUNT == after[4]:
            require(tuple(after) in available, "missing rescue fit")
            full.append(available[tuple(after)])
        else:
            require(tuple(after) not in available, "unnecessary rescue fit")
            # Both incomplete outcomes are zero. Preserve their actual counts and hashes.
            full.append({**prior, **dict(zip(stock.HEAD, after, strict=True))})
    return full


def report(rows, arm):
    name = arm + "_rescue"
    result = stock.report(rows, ("clean", arm, name))
    before = [r for r in rows if r["arm"] == arm]
    after = [r for r in rows if r["arm"] == name]
    new = []
    for a, b in zip(before, after, strict=True):
        if a["teachers"] == COUNT:
            require(dict(a, arm=name) == b, "changed complete outcome")
        elif b["teachers"] == COUNT:
            new.append(b)
    return {
        "requests": len(before),
        "unchanged_complete": sum(r["teachers"] == COUNT for r in before),
        "new_fits": len(new),
        "new_raw": sum(r["nominal"] for r in new),
        "new_wrong": sum(r["wrong"] for r in new),
        "missing": sum(r["teachers"] < COUNT for r in after),
        "baseline_raw": sum(r["nominal"] for r in before),
        "raw": sum(r["nominal"] for r in after),
        "wrong": sum(r["wrong"] for r in after),
        "clean_raw": sum(r["nominal"] for r in rows if r["arm"] == "clean"),
        "qualified": result["qualified"],
        "paired": result[f"{name}_against"][arm],
        "cells": result["cells"],
    }


def evaluate(out, source, *, shards=False, controls=s.DATA):
    ledger = []
    data = stock.replay(out, source, TAG, panel(ledger=ledger), shards=shards)
    stock.add_controls(data, controls / "game.csv", ("clean", "balanced"))
    stock.add_controls(data, controls / "ranking.csv", ("agreement",))
    summary = {}
    with (out / f"{TAG}-all.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=stock.OUTCOMES, lineterminator="\n")
        writer.writeheader()
        for learner, rows in data.items():
            full = merge(rows, ledger)
            summary[learner] = {arm: report(full, arm) for arm in BASELINES}
            writer.writerows(full)
    study.dump(out / f"{TAG}.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    p.add_argument("--source", type=Path)
    p.add_argument("--controls", type=Path, default=s.DATA)
    p.add_argument("--combine", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "evaluate":
        source = args.source or (args.out if args.combine else s.DATA)
        evaluate(args.out, source, shards=args.combine, controls=args.controls)
    else:
        if args.shard is None:
            p.error("specify --shard for training")
        stock.fit_trials(args.out, args.shard, TAG, panel(args.shard))
