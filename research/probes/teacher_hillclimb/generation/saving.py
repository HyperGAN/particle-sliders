"""Can a strong paid first attempt justify skipping that scene's second edit?"""

import argparse
import csv
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from ..summarize import paired
from . import agreement, breadth, menu, retry
from . import simulate as s

READERS = ("targeted", "coarse")
ARMS = ("full", "minimal", "random", "skip")
N = 256
CELLS = list(product(s.CONDITIONS, s.pixels.EFFECTS))
COLUMNS = ("reader", "condition", "effect", "seed", "arm", "cost", *s.METRICS)


@dataclass(frozen=True)
class Rule:
    grade: float = 0.0
    matched: float = 0.5
    on: float = 0.0

    def omit(self, valid, review, matched, on):
        return (review >= self.grade) & (matched >= self.matched) & (on >= self.on)


# A negative independent grade cannot make a valid edit require a retry.
MANDATORY = Rule(grade=-1.0, matched=0.0)

GRID = [
    None,
    *[
        Rule(*x)
        for x in product(
            (0.0, 0.5, 1.0), (0.5, 0.75, 0.85, 0.9, 0.95), (0.0, 0.5, 0.75, 0.9)
        )
    ],
]


def tasks(dev):
    for i, (c, e) in enumerate(CELLS):
        start = (730000 if dev else 740000) + 1000 * i
        for k in range(32 if dev else N):
            yield c, e, start + k


def attempts(valid, order):
    """Check IDs before any indexing. Archive replays have only three columns."""
    require(
        valid.ndim == order.ndim == 2
        and valid.dtype == bool
        and valid.shape[0] == order.shape[0] == 32
        and order.shape[1] >= 2
        and np.issubdtype(order.dtype, np.integer)
        and np.all((order[:, :2] >= 0) & (order[:, :2] < valid.shape[1])),
        "invalid admissions or actions",
    )
    first, second = order[:, :2].T
    require((first != second).all(), "duplicate action")
    return first, second


def minimum(valid, order, *, retries=32):
    """Pay for 32 edits, then retry until 16 qualify or the allowance runs out."""
    require(
        isinstance(retries, (int, np.integer)) and 0 <= retries <= 32, "bad retry count"
    )
    require(
        valid.shape == (32, menu.ACTIONS) and order.shape == valid.shape,
        "expected 32 scenes",
    )
    first, second = attempts(valid, order)
    mask = np.zeros_like(valid)
    mask[np.arange(32), first] = True
    passed = valid[np.arange(32), first]
    count = int(passed.sum())
    for i in np.flatnonzero(~passed)[:retries]:
        if count >= COUNT:
            break
        mask[i, second[i]] = True
        count += int(valid[i, second[i]])
    return mask


def buy(table, order, rule, *, random_seed=None):
    """All OFFs and first attempts are paid. Only their observations may be used."""
    n = len(order)
    rows = np.arange(n)
    first, second = attempts(table.valid, order)
    skip = np.zeros(n, dtype=bool)
    if rule is not None:
        valid = table.valid[rows, first]
        skip = valid & rule.omit(
            valid,
            table.review[rows, first],
            table.matched[rows, first],
            table.on[rows, first],
        )
        if random_seed is not None:
            rng = np.random.default_rng([random_seed, 852])
            skip[valid] = rng.permutation(skip[valid])
    mask = np.zeros_like(table.valid)
    mask[rows, first] = True
    mask[rows[~skip], second[~skip]] = True
    return mask


def view(task, reader):
    table = breadth.prefix(task.menu, 32)
    if reader == "coarse":
        return replace(table, review=np.digitize(table.on, [0.23, 0.75]) / 2)
    require(reader == "targeted", "unknown reader")
    return table


def observations(task, table, paid, scoring):
    scenes, cols = np.nonzero(paid & table.valid)
    cross = task.gram[scenes] @ task.coef[scenes, cols]
    return agreement.paid(table, paid, task.gram[:32], cross, scoring)


def choose(task, table, paid, scoring, rank):
    return observations(task, table, paid, scoring).pick(rank)


def measures(task, reader, rules, scoring, rank, *, dev):
    table = view(task, reader)
    order = retry.schedule(32, task.seed)
    full = buy(table, order, None)
    baseline = (full & table.valid).any(axis=1)
    cache = {}
    for label, policy in rules:
        mask = buy(
            table, order, policy, random_seed=task.seed if label == "random" else None
        )
        require(
            not (mask & ~full).any()
            and np.array_equal(baseline, (mask & table.valid).any(axis=1)),
            "different eligible scenes",
        )
        key = mask.tobytes()
        if key not in cache:
            ids = choose(task, table, mask, scoring, rank)
            cache[key] = s.evaluate(task, *s.teachers(task, ids), dev=dev)
        yield label, 32 + int(mask.sum()), *cache[key]


def develop():
    scoring = study.locked()[1]
    rank = agreement.ranks()[1]
    data = np.zeros((len(GRID), len(READERS), len(CELLS), 3), dtype=int)
    for i, (c, e, k) in enumerate(tasks(True)):
        t = s.draw(e, c, k, n=breadth.STREAM)
        for j, reader in enumerate(READERS):
            for r, cost, raw, passing in measures(
                t, reader, enumerate(GRID), scoring, rank, dev=True
            ):
                data[r, j, i // 32] += cost, raw, passing
    trace = []
    for i, rule in enumerate(GRID):
        diff = data[i, :, :, 1] - data[0, :, :, 1]
        ok = diff.mean(1).min() / 32 >= -0.01 and diff.min() / 32 >= -0.05
        trace.append(
            {
                "rule": None if rule is None else asdict(rule),
                "eligible": bool(ok),
                "outcomes": {
                    reader: dict(
                        zip(
                            ("spent", "raw", "passing"),
                            data[i, j].sum(0).tolist(),
                            strict=True,
                        )
                    )
                    for j, reader in enumerate(READERS)
                },
            }
        )

    def objective(i):
        cost, wins, scenes = data[i].sum((0, 1))
        return -cost, wins, scenes

    winner = max((i for i, row in enumerate(trace) if row["eligible"]), key=objective)
    return {"requests_per_reader": 320, "winner": winner, "trace": trace}


def locked():
    lock = archive.read(s.DATA / "saving.json")
    row = lock["trace"][lock["winner"]]
    require(row["eligible"], "ineligible rule")
    return None if row["rule"] is None else Rule(**row["rule"])


def compare(cost, delta):
    paired_delta = paired(delta)
    mean = float(cost.mean())
    return {
        "cost_mean": round(mean, 5),
        "saving_pct": round(100 * (1 - mean / 96), 4),
        "paired": paired_delta,
        "worst_cell_pp": round(float(delta.mean(1).min() * 100), 3),
        "gate": bool(
            mean <= 86.4
            and paired_delta["interval_pp"][0] >= -2
            and delta.mean(1).min() >= -0.05
        ),
    }


def summarize(rows, *, arms=ARMS, expected=None, matched_from=2):
    expected = tasks(False) if expected is None else expected
    require(
        [
            (r["reader"], r["condition"], r["effect"], int(r["seed"]), r["arm"])
            for r in rows
        ]
        == [
            (reader, *task, arm)
            for task in expected
            for reader in READERS
            for arm in arms
        ],
        "changed saving comparisons",
    )
    reports = {}
    for j, reader in enumerate(READERS):

        def matrix(key, j=j):
            return np.array([int(r[key]) for r in rows]).reshape(
                len(CELLS), N, len(READERS), len(arms)
            )[:, :, j]

        cost, raw, cal, teachers = map(
            matrix, ("cost", "raw", "calibrated", "teachers")
        )
        require(
            (teachers == teachers[:, :, :1]).all()
            and not ((teachers < 16) & ((raw + cal) > 0)).any(),
            "invalid underfill",
        )
        require(
            np.isin(raw, [0, 1]).all()
            and np.isin(cal, [0, 1]).all()
            and (cost[:, :, 0] == 96).all()
            and (cost >= 64).all()
            and (cost[:, :, matched_from:] == cost[:, :, -1:]).all()
            and (cost[:, :, :1] >= cost).all()
            and ("minimal" not in arms or (cost >= cost[:, :, 1:2]).all()),
            "invalid budget",
        )
        cells = {}
        for i, (c, e) in enumerate(CELLS):
            cells[f"{c}/{e}"] = {
                arm: {
                    "spent": int(cost[i, :, k].sum()),
                    "raw": int(raw[i, :, k].sum()),
                    "calibrated": int(cal[i, :, k].sum()),
                    "incomplete": int((teachers[i, :, k] < 16).sum()),
                }
                for k, arm in enumerate(arms)
            }
        reports[reader] = {
            "cells": cells,
            **compare(cost[:, :, -1], raw[:, :, -1] - raw[:, :, 0]),
            "totals": {
                a: {
                    "spent": int(cost[:, :, k].sum()),
                    "raw": int(raw[:, :, k].sum()),
                    "calibrated": int(cal[:, :, k].sum()),
                }
                for k, a in enumerate(arms)
            },
            "skip_vs": {
                a: {
                    "raw": paired(raw[:, :, -1] - raw[:, :, k]),
                    "calibrated": paired(cal[:, :, -1] - cal[:, :, k]),
                }
                for k, a in enumerate(arms[:-1])
            },
        }
    return reports


def confirm(out):
    plan = locked()
    scoring = study.locked()[1]
    rank = agreement.ranks()[1]
    policies = list(zip(ARMS, (None, Rule(), plan, plan), strict=True))
    rows = []
    for c, e, k in tasks(False):
        t = s.draw(e, c, k, n=breadth.STREAM)
        for reader in READERS:
            for outcome in measures(t, reader, policies, scoring, rank, dev=False):
                rows.append(
                    dict(zip(COLUMNS, [reader, c, e, k, *outcome], strict=True))
                )
    with (out / "saving-test.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    study.dump(out / "saving-test.json", summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "test"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "dev":
        study.dump(args.out / "saving.json", develop())
    else:
        confirm(args.out)
