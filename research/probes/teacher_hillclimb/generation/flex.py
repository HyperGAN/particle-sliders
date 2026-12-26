"""Separate clear from partial first attempts and relax the floors on rich requests."""

import argparse
import csv
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np

from .. import archive, study
from ..summarize import paired
from . import agreement, breadth, saving, trim
from . import simulate as s

ARMS = ("full", "fixed_cut", "constant", "random", "skip")
DEV = 128


@dataclass(frozen=True)
class Rule:
    partial: float
    clear: float
    discount: float

    def omit(self, valid, review, matched, on):
        bonus = self.discount * max(0, int(valid.sum()) - 22)
        floor = np.where(review >= 1.0, self.clear, self.partial) - bonus
        return (review >= 0.5) & (matched >= floor)


GRID = [
    None,
    *[
        Rule(a, b, d)
        for a, b, d in product(
            (0.75, 0.8, 0.85, 0.9, 0.95), (0.5, 0.8, 0.9), (0.0, 0.01, 0.03)
        )
        if b <= a
    ],
]


def tasks(dev):
    for i, (c, e) in enumerate(saving.CELLS):
        start = (770000 if dev else 780000) + 1000 * i
        for k in range(DEV if dev else saving.N):
            yield c, e, start + k


def develop():
    score = study.locked()[1]
    rank = agreement.ranks()[1]
    data = np.zeros((len(GRID), len(saving.CELLS), 3), dtype=int)
    for i, (c, e, k) in enumerate(tasks(True)):
        t = s.draw(e, c, k, n=breadth.STREAM)
        for r, cost, raw, passing in saving.measures(
            t, "targeted", enumerate(GRID), score, rank, dev=True
        ):
            data[r, i // DEV] += cost, raw, passing
    trace = []
    for i, rule in enumerate(GRID):
        diff = data[i, :, 1] - data[0, :, 1]
        trace.append(
            {
                "rule": None if rule is None else asdict(rule),
                "eligible": bool(
                    diff.mean() / DEV >= -0.005 and diff.min() / DEV >= -0.03
                ),
                "worst_loss": int(-diff.min()),
                **dict(
                    zip(
                        ("spent", "raw", "passing"),
                        data[i].sum(0).tolist(),
                        strict=True,
                    )
                ),
            }
        )

    def objective(i):
        cost, wins, passing = data[i].sum(0)
        return -cost, wins, passing

    best = max((i for i, row in enumerate(trace) if row["eligible"]), key=objective)
    return {"requests": len(saving.CELLS) * DEV, "trace": trace, "winner": best}


def locked():
    result = archive.read(s.DATA / "flex.json")
    plan = result["trace"][result["winner"]]["rule"]
    return None if plan is None else Rule(**plan)


def summarize(rows):
    result = saving.summarize(rows, arms=ARMS, expected=tasks(False), matched_from=3)
    raw = np.array([int(r["raw"]) for r in rows]).reshape(
        len(saving.CELLS), saving.N, len(saving.READERS), len(ARMS)
    )
    delta = raw[:, :, 0, -1] - raw[:, :, 0, 0]
    targeted = result["targeted"]
    interval = paired(delta, quantiles=(0.005, 0.995))["interval_pp"]
    targeted["interval99_pp"] = interval
    targeted["strict_gate"] = targeted["gate"] and interval[0] > -2
    targeted["advance"] = (
        targeted["strict_gate"]
        and targeted["cost_mean"] <= 86
        and targeted["skip_vs"]["fixed_cut"]["raw"]["interval_pp"][0] > 0
    )
    return result


def trial(t, reader, score, rank, cut, plan):
    fixed = next(trim.measures(t, reader, [("fixed_cut", cut)], score, rank))
    static = None if plan is None else replace(plan, discount=0.0)
    rules = [("full", None), ("constant", static), ("random", plan), ("skip", plan)]
    full, *others = saving.measures(t, reader, rules, score, rank, dev=False)
    return [full, fixed, *others]


def confirm(out):
    score = study.locked()[1]
    rank = agreement.ranks()[1]
    cut, plan = trim.locked(), locked()
    rows = []
    for c, e, k in tasks(False):
        t = s.draw(e, c, k, n=breadth.STREAM)
        for reader in saving.READERS:
            for result in trial(t, reader, score, rank, cut, plan):
                rows.append(
                    dict(zip(saving.COLUMNS, [reader, c, e, k, *result], strict=True))
                )
    with (out / "flex-test.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=saving.COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    study.dump(out / "flex-test.json", summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "test"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "dev":
        study.dump(args.out / "flex.json", develop())
    else:
        confirm(args.out)
