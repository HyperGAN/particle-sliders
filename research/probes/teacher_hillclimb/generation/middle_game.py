"""A separate middle price and full-price common target on the same fresh game draws."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .. import study
from ..archive import require
from . import agreement, breadth, consensus, forecast, middle, saving, stock
from . import consensus_game as g
from . import simulate as s

TRIALS = "middle-game"
BASE = ("agreement", "common", "full_common", "middle")


def panel(shard=None, *, ledger=None):
    scoring, rank = study.locked()[1], agreement.ranks()[1]
    plan, rule = middle.locked()[0], consensus.locked()
    for c, e, seed in g.tasks(shard):
        task = s.draw(e, c, seed, n=breadth.STREAM)
        for reader in saving.READERS:
            if reader == "coarse" and seed % 1000 >= g.N // 2:
                continue
            table, full, second = middle.setup(task, reader, scoring, rank)
            for arm, paid in (("full_common", full), ("middle", second.pay(plan))):
                name = arm if reader == "targeted" else "coarse_" + arm
                cost = 32 + int(paid.sum())
                ids = saving.choose(task, table, paid, scoring, rank)
                _, head, scenes, coef = stock.packet(
                    task, c, name, ids, paid, cost=cost
                )
                clean, w = consensus.targets(task.gram[scenes], coef, rule)
                if ledger is not None:
                    check = (
                        [0, 0]
                        if w is None
                        else s.evaluate(task, scenes, clean, w, dev=True)
                    )
                    ledger.append([c, e, seed, name, cost, *check])
                yield task, head, scenes, clean


def summarize(data, ledger, *, coarse):
    n = g.N // 2 if coarse else g.N
    keys = [key for key in g.tasks() if key[2] % 1000 < n]
    shape = len(stock.CELLS), n
    names = tuple("coarse_" + a if coarse else a for a in BASE)
    original, short, full, trial = names
    filters = {}
    for arm in (full, trial):
        group = [r for r in ledger if r[3] == arm]
        require([tuple(r[:3]) for r in group] == keys, "missing purchases")
        charges = np.array([r[4] for r in group]).reshape(shape)
        require(
            (charges == 96).all()
            if arm == full
            else ((charges >= 64) & (charges <= 96)).all(),
            "invalid cost",
        )
        if arm == trial:
            costs = charges
        filters[arm] = {
            "raw": sum(r[5] for r in group),
            "scenes": sum(r[6] for r in group),
        }

    summaries, values = {}, {}
    for method in forecast.LEARNERS:
        rows = data[method]
        report = g.checked(rows, ("clean", *names), n, keys)
        identifiers = {}
        for name in names:
            group = [r for r in rows if r["arm"] == name and r["seed"] % 1000 < n]
            identifiers[name] = [(r["teachers"], r["selection_sha256"]) for r in group]
            values[method, name] = np.array([r["nominal"] for r in group]).reshape(
                shape
            )
        require(identifiers[original] == identifiers[full], "different full selections")
        require(
            len({tuple(a[0] for a in v) for v in identifiers.values()}) == 1,
            "changed fill",
        )
        report["comparisons"] = {
            name: consensus.compare(costs, values[method, trial] - values[method, name])
            for name in (original, full, short)
        }
        report["construction_at_full"] = consensus.compare(
            np.full(shape, 96), values[method, full] - values[method, original]
        )
        report["passes_cost_comparison"] = (
            report["qualified"] and report["comparisons"][original]["cost_gate"]
        )
        summaries[method] = report

    def compare(a, b):
        return forecast.matrix(
            *(values[m, a] - values[m, b] for m in forecast.LEARNERS)
        )

    return {
        **summaries,
        "filter_only": filters,
        "requests": len(keys),
        "forecast": {name: compare(trial, name) for name in (original, full, short)},
        "construction_forecast": compare(full, original),
    }


def evaluate(out, source, *, shards=False):
    ledger = []
    data = stock.replay(
        out, source, TRIALS, panel(ledger=ledger), shards=shards, raw_wrong=True
    )
    require(len(ledger) == 480, "incorrect number of trials")
    stock.add_controls(
        data,
        (out if shards else source) / f"{g.TRIALS}.csv",
        ("clean", "agreement", "common", "coarse_agreement", "coarse_common"),
        raw_wrong=True,
    )
    with (out / f"{TRIALS}-cost.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(g.LEDGER)
        writer.writerows(ledger)
    study.dump(
        out / f"{TRIALS}.json",
        {
            key: summarize(data, ledger, coarse=key == "coarse")
            for key in saving.READERS
        },
    )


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
