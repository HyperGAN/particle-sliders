"""Decide whether to buy more pairs from changes measured so far."""

import argparse
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np

from .. import study
from ..archive import require
from . import (
    breadth,
    collect,
    few_pairs,
    mode_game,
    recovery_game,
    simulate,
    sparse,
    stock,
    stream,
    teaching,
)

COUNTS = {4: "four", 6: "six", 8: "eight", 12: "twelve"}
LIMITS = {4: 15, 6: 11, 8: 10}
ARTIFACT = "staged-dev.json"


def rule(n):
    require(n in COUNTS, "invalid stage")
    return few_pairs.Rule(n, 6, 0, 0.875, False, 0.95)


def strength(gram, products):
    """Response length of each purchased map on the same mix of subjects."""
    n = len(gram)
    require(
        n in LIMITS
        and gram.shape == (n, 13, 13)
        and products.shape == (n, 13, 3)
        and np.isfinite(gram).all()
        and np.isfinite(products).all(),
        "incomplete or invalid purchased products",
    )
    w = np.linalg.solve(gram + 0.001 * np.eye(13), products)
    lengths = np.sqrt(np.maximum(0, (w * (gram.mean(0) @ w)).sum((1, 2))))
    return float(lengths.max() if n == 4 else lengths.mean())


def choose(buy):
    """The buyer supplies only the eligible products in the current prefix."""
    trace = []
    for n in COUNTS:
        gram, products = buy(n)
        require(len(gram) == len(products) <= n, "bad purchase count")
        if len(gram) < n or n == 12:
            return n, tuple(trace)
        value = strength(gram, products)
        trace.append(value)
        if value >= LIMITS[n]:
            return n, tuple(trace)
    raise AssertionError("missing final stage")


def simulate_count(t):
    def buy(n):
        mask = stream.purchase(t, t.menu, n, required=n)
        i, k = np.nonzero(mask & t.menu.valid[: len(mask)])
        return t.gram[i], t.gram[i] @ t.coef[i, k]

    return choose(buy)


def purchase(start, edit, *, seed, actions=None):
    """Reuse each paid neutral and proposal, including rejections and retries."""
    inputs = collect.Purchases(start, edit)
    order = collect.prompts(seed, actions)
    open_once, acquire_once = cache(inputs.open), cache(inputs.acquire)
    paid = None

    def buy(n):
        nonlocal paid
        paid = stream.buy(order, open_once, acquire_once, floor=n, required=n)
        require(
            len(paid) == len(inputs.x)
            and paid.sum() == len(inputs.bought)
            and all(paid[key] for key in inputs.bought),
            "purchases are not nested",
        )
        i, _ = np.nonzero(paid & inputs.table.valid[: len(paid)])
        return inputs.gram()[i], inputs.products()

    n, trace = choose(buy)
    return inputs, paid, n, trace


def run(start, edit, ask, *, seed, actions=None):
    inputs, paid, n, _ = purchase(start, edit, seed=seed, actions=actions)
    return few_pairs.finish(inputs, paid, ask, rule(n), refine=sparse.prune)


def develop(source):
    """Reproduce the selected stopping rule and all four fixed alternatives."""
    design = teaching.locked(source)
    photos = mode_game.first(source)
    hits = Counter()
    scores = {
        name: np.zeros((len(stock.CELLS), 5), int)
        for name in (*COUNTS.values(), "staged")
    }
    for j, (c, e) in enumerate(stock.CELLS):
        for i in range(128):
            t = simulate.draw(e, c, 2010000 + j * 1000 + i, n=breadth.STREAM)
            selected, _ = simulate_count(t)
            hits[COUNTS[selected]] += 1
            for n, a in COUNTS.items():
                item = few_pairs.simulate_choice(
                    t, rule(n), source=source, refine=sparse.prune
                )
                direct, pilot = recovery_game.predict(
                    (t.test, photos), e, item.weight, design.errors(e, False) * 0.95
                )
                row = [
                    2 * direct,
                    pilot,
                    item.starts + len(item.paid),
                    len(item.checks),
                    item.weight is None,
                ]
                scores[a][j] += row
                if n == selected:
                    scores["staged"][j] += row

    return {
        "cells": [list(k) for k in stock.CELLS],
        "requests_per_cell": 128,
        "stops": dict(hits),
        "columns": ["direct", "pilot", "renders", "grades", "short"],
        "policies": {
            a: {
                "totals": (v.sum(0) / [2, 2, 1, 1, 1]).tolist(),
                "cells": (v / [2, 2, 1, 1, 1]).tolist(),
            }
            for a, v in scores.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    study.dump(args.out / ARTIFACT, develop(args.source))
