"""Compare zero to four targeted grades on the old stopped development draws."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from . import (
    breadth,
    graded,
    middle,
    mode_game,
    simulate,
    stock,
    stream,
    strength_search,
    teaching,
    units,
)
from . import recovery as r

FILE = "grade-search.json"
DIGEST = "cd5061e25c3bb14d7691419e75edfa53521101c9076b2f05353f2ac710f5fd07"


def estimates(t, rules, *, floor=24, stop_order=None):
    paid = stream.purchase(t, t.menu, floor)
    i, k = np.nonzero(paid & t.menu.valid[: len(paid)])
    cross = dict(zip(zip(i, k, strict=True), t.gram[i] @ t.coef[i, k], strict=True))
    groups = {}
    for rule in rules:
        bonus = rule is None or rule.bonus
        if bonus not in groups:
            groups[bonus] = graded.prepare(t.menu, paid, t.gram, cross, bonus)
        current = groups[bonus]

        def ask(row, action):
            value = t.menu.review[row, action]
            require(value in (0, 0.5, 1), "wrong grade")
            return int(2 * value)

        ids, w, limited, checks = current.estimate(rule, ask, stop_order=stop_order)
        yield r.estimate(t, paid, current.ids, ids, w, limited, checks)


def predict(boards, e, options, errors):
    complete = [w.weight is not None for w in options]
    if not any(complete):
        return np.zeros((len(options), 3), int)
    require(all(complete), "different completeness")
    w = np.stack([item.weight for item in options])
    trials = (w[:, None] + np.concatenate([np.zeros((1, 13, 3)), errors])).reshape(
        -1, 1, 13, 3
    )
    goal = units.goal(e)
    ok = np.ones(len(trials), bool)
    for gram in boards:
        passing = pixels.passing(*pixels.readings(gram, trials, goal))
        counts = passing.reshape(len(trials), 4, 16).sum(-1)
        ok &= (counts.sum(1) >= 52) & (counts.min(-1) >= 8)
    return ok.reshape(len(options), 3).astype(int)


def select(candidates, n, full):
    def rank(row):
        return (row["predicted"], min(row["by_cell"]), row["direct"], -row["checks"])

    winners = {
        k: max(
            (row for row in candidates if (row["rule"]["each"] > 0) == more), key=rank
        )
        for k, more in (("few", True), ("none", False))
    }
    total = n * len(stock.CELLS)
    return {
        "chosen": {k: v["rule"] for k, v in winners.items()},
        "advance": any(
            x["predicted"] >= 0.93 * total
            and min(x["by_cell"]) >= 0.8 * n
            and x["predicted"] >= full - 0.03 * total
            for x in winners.values()
        ),
    }


def develop(source):
    design = teaching.locked(source)
    images = mode_game.first(source)
    rules = (*graded.GRID, None)
    totals = np.zeros((len(rules), len(stock.CELLS), 3), int)
    grades = np.zeros(len(rules), int)
    renders = 0
    for c, e, seed in middle.tasks(True):
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        items = list(estimates(t, rules))
        renders += items[0].starts + len(items[0].paid)
        grades += np.array([len(item.checks) for item in items])
        totals[:, stock.CELLS.index((c, e))] += predict(
            (t.test, images), e, items, design.errors(e, False)
        )
    before = archive.read(source / strength_search.FILE)
    require(
        before["renders"]["paid"] == renders
        and before["cells"] == list(map(list, stock.CELLS)),
        "different development set",
    )
    targeted = {
        str(row["factor"]): row["paid"]["predicted"]
        for row in before["counts"]
        if row["factor"] in (1, 0.95)
    }
    rows = []
    for rule, count, readings in zip(rules, totals, grades, strict=True):
        predicted = count[:, 1:].mean(1)
        rows.append(
            {
                "rule": asdict(rule) if rule else None,
                "checks": int(readings),
                "direct": int(count[:, 0].sum()),
                "predicted": float(predicted.sum()),
                "by_cell": predicted.tolist(),
            }
        )
    return {
        "cells": before["cells"],
        "renders": renders,
        "targeted": targeted,
        "coarse": rows[-1],
        "grid": rows[:-1],
        **select(rows[:-1], middle.DEV, max(targeted.values())),
    }


def locked(source=simulate.DATA):
    require(
        archive.digest((source / FILE).read_bytes()) == DIGEST, "changed grading search"
    )
    choice = archive.read(source / FILE)
    require(choice["advance"], "grade search did not advance")
    return {k: graded.Rule(**v) for k, v in choice["chosen"].items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    study.dump(a.out / FILE, develop(a.source))
