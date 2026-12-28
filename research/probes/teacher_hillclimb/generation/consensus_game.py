"""Repeat the lower-cost common edit on a new panel with the released game."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .. import study
from ..archive import require
from . import agreement, breadth, consensus, forecast, menu, saving, stock
from . import simulate as s

N = 16
ORDINARY = ("clean", "agreement", "balanced", "minimum", "pooled", "common")
COARSE = ("clean", "coarse_agreement", "coarse_minimum", "coarse_common")
TRIALS = "consensus-game"
LEDGER = [
    "condition",
    "effect",
    "seed",
    "arm",
    "renders",
    "filter_only",
    "filter_scenes",
]


def tasks(shard=None):
    for i, (c, e) in enumerate(stock.CELLS):
        for j in range(N):
            if shard is None or shard == 2 * i + j // (N // 2):
                yield c, e, 820000 + 1000 * i + j


def proposals(task, scoring, rank):
    yield "clean", None, None
    first = breadth.prefix(task.menu, 24)
    ids, take = menu.collect(first, "balanced", scoring, task.seed)
    paid = np.zeros_like(first.valid)
    paid[np.arange(24)[:, None], take] = True
    yield "balanced", ids, paid
    for reader in saving.READERS:
        if reader == "coarse" and task.seed % 1000 >= N // 2:
            continue
        prefix = "" if reader == "targeted" else "coarse_"
        full, short = consensus.choices(task, reader, scoring, rank)
        yield prefix + "agreement", *full
        yield prefix + "minimum", *short
        if reader == "targeted":
            yield "pooled", *short
        yield prefix + "common", *short


def panel(shard=None, *, ledger=None):
    rank, scoring = agreement.ranks()[1], study.locked()[1]
    rule = consensus.locked()
    for c, e, seed in tasks(shard):
        task = s.draw(e, c, seed, n=breadth.STREAM)
        for name, ids, paid in proposals(task, scoring, rank):
            cost = 0 if paid is None else len(paid) + int(paid.sum())
            _, head, scenes, coef = stock.packet(task, c, name, ids, paid, cost=cost)
            w = None
            if name in ("common", "coarse_common", "pooled"):
                coef, w = consensus.targets(
                    task.gram[scenes], coef, None if name == "pooled" else rule
                )
            if ledger is not None:
                # Only evaluation uses the test bank. Missing estimates count as zero.
                check = ["", ""]
                if name in ("common", "coarse_common", "pooled"):
                    check = (
                        [0, 0]
                        if w is None
                        else s.evaluate(task, scenes, coef, w, dev=True)
                    )
                ledger.append([c, e, seed, name, cost, *check])
            yield task, head, scenes, coef


def checked(rows, plans, n, keys):
    report = stock.report(rows, plans, n, expected=keys)
    report.pop("gate")  # The primary question concerns cost at similar quality.
    counts = dict.fromkeys(plans, 0)
    for r in rows:
        if r["arm"] in plans and r["seed"] % 1000 < n:
            require(
                r["wrong_1x"] in (0, 1) and (r["teachers"] == 16 or not r["wrong_1x"]),
                "invalid wrong effect",
            )
            counts[r["arm"]] += r["wrong_1x"]
    report["wrong_1x"] = counts
    report["qualified"] = report["qualified"] and not any(counts.values())
    return report


def summarize(data, ledger, *, coarse):
    plans = COARSE if coarse else ORDINARY
    n = N // 2 if coarse else N
    keys = [key for key in tasks() if key[2] % 1000 < n]
    shape = (len(stock.CELLS), n)
    summaries, values, filters = {}, {}, {}
    costs = None
    for arm in plans:
        receipts = [row for row in ledger if row[3] == arm and row[2] % 1000 < n]
        require([tuple(r[:3]) for r in receipts] == keys, "missing cost")
        charges = np.array([r[4] for r in receipts]).reshape(shape)
        if arm == "clean":
            require(not charges.any(), "exact control cost")
        elif arm == "balanced" or arm == plans[1]:
            require((charges == 96).all(), "invalid full cost")
        elif costs is None:
            costs = charges
        else:
            require(np.array_equal(charges, costs), "different charges")
            f = np.asarray([r[5:] for r in receipts])
            require(
                np.isin(f[:, 0], (0, 1)).all()
                and ((f[:, 1] >= 0) & (f[:, 1] <= 64)).all(),
                "missing filter",
            )
            filters[arm] = {"raw": int(f[:, 0].sum()), "scenes": int(f[:, 1].sum())}
    identity = None
    for method in forecast.LEARNERS:
        rows = data[method]
        report = checked(rows, plans, n, keys)
        matched = None
        for arm in plans:
            group = [r for r in rows if r["arm"] == arm and r["seed"] % 1000 < n]
            values[method, arm] = np.array([r["nominal"] for r in group]).reshape(shape)
            if arm in (plans[1], "balanced", "clean"):
                continue
            ids = [(r["teachers"], r["selection_sha256"]) for r in group]
            require(matched is None or matched == ids, "different minimum selections")
            matched = ids
        require(identity is None or identity == matched, "unpaired methods")
        identity = matched
        contrasts = {
            arm: consensus.compare(
                costs, values[method, plans[-1]] - values[method, arm]
            )
            for arm in plans[1:-1]
        }
        quality = report["qualified"]
        holds = quality and contrasts[plans[1]]["cost_gate"]
        improved = (
            quality
            and contrasts["coarse_minimum" if coarse else "minimum"]["gain_gate"]
        )
        report.update(
            comparisons=contrasts,
            passes_cost_comparison=holds,
            improves_direct_targets=improved,
        )
        if not coarse:
            report["beats_pooled"] = (
                quality and contrasts["pooled"]["interval_pp"][0] > 0
            )
        summaries[method] = report
    return {
        **summaries,
        "filter_only": filters,
        "requests": len(keys),
        "forecast": {
            arm: forecast.matrix(
                *(
                    values[method, plans[-1]] - values[method, arm]
                    for method in forecast.LEARNERS
                )
            )
            for arm in plans[1:-1]
        },
    }


def evaluate(out, source, *, shards=False):
    ledger = []
    data = stock.replay(
        out, source, TRIALS, panel(ledger=ledger), shards=shards, raw_wrong=True
    )
    with (out / f"{TRIALS}-cost.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(LEDGER)
        writer.writerows(ledger)
    results = {
        reader: summarize(data, ledger, coarse=reader == "coarse")
        for reader in saving.READERS
    }
    require(len(ledger) == 1200, "wrong number of fits")
    study.dump(out / f"{TRIALS}.json", results)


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
        stock.fit_trials(args.out, args.shard, TRIALS, panel(args.shard))
