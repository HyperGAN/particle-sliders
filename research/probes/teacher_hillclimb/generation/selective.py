"""Reserve targeted questions for uncertain eight-pair decisions."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import study
from ..archive import require
from . import (
    breadth,
    collect,
    few_pairs,
    few_search,
    grade_order,
    grade_search,
    graded,
    menu,
    mode_game,
    simulate,
    sparse,
    stock,
    stream,
    teaching,
)
from .stream_readout import loss_bound

N = 8
RULE = sparse.rule(N)
CHECK = graded.Rule(False, "intensity", 2, False, 0.95)
ORDER = (0, 1, 2, 3)
CUTS = {"selective": 0.10, "first": None}


def choose(groups, ask, cutoff=0.10):
    """Return positions and the grades actually used. None always asks first."""
    require(len(groups.ids) <= N, "excess pairs")
    if len(groups.ids) < N:
        return np.empty(0, int), ()
    if groups.partition is None:
        return groups.select(CHECK, ask)
    a, b = sorted(groups.ordered(CHECK), key=lambda v: v[0], reverse=True)
    margin = a[0][0] - b[0][0] + 0.1 * (a[0][1] - b[0][1]) / N
    if cutoff is not None and margin >= cutoff:
        return a[1], ()
    key = int(groups.ids[a[1][0]])
    i, k = divmod(key, menu.ACTIONS)
    top = ask(i, k)
    require(type(top) is int and top in (0, 1, 2), "invalid grade")
    if top == 2:
        return a[1], ((key, top),)

    def cached(row, action):
        return top if (row, action) == (i, k) else ask(row, action)

    return groups.select(CHECK, cached, stop_order=ORDER)


def run(start, edit, ask, *, seed, actions=None, policy="selective"):
    """Use normal purchase callbacks. Read a grade only if still undecided."""
    require(policy in CUTS, "unknown question policy")
    inputs = collect.Purchases(start, edit)
    paid = stream.buy(
        collect.prompts(seed, actions), inputs.open, inputs.acquire, floor=N, required=N
    )
    groups = graded.prepare(
        inputs.table, paid, inputs.gram(), inputs.cross, False, required=N
    )
    selected, answers = choose(groups, ask, CUTS[policy])
    return few_pairs.assemble(
        inputs, paid, RULE, groups, selected, answers, refine=sparse.prune
    )


def verify_rules(source):
    require(
        grade_search.locked(source) == {"few": CHECK, "none": replace(CHECK, each=0)}
        and grade_order.locked(source) == ORDER,
        "changed grading baseline",
    )


def replay(groups, answers, cutoff):
    """Supply only the next answer. All shortcuts must read a prefix."""
    used = []

    def ask(i, k):
        key = i * menu.ACTIONS + k
        require(
            len(used) < len(answers) and answers[len(used)][0] == key,
            "asked for an unplanned grade",
        )
        used.append(answers[len(used)])
        return used[-1][1]

    selected, checks = choose(groups, ask, cutoff)
    require(tuple(used) == checks, "unrecorded question")
    return selected, checks


def estimate(groups, positions):
    return few_pairs.estimate(groups, positions, RULE, refine=sparse.prune)[1]


def develop(source):
    """Final development sweep with and without the zero-question shortcut."""
    verify_rules(source)
    photos = mode_game.first(source)
    design = teaching.locked(source)
    cuts = {"eight": None, **CUTS, "none": None}
    cuts.update({str(x): x for x in (0.05, 0.075, 0.09, 0.11, 0.125, 0.15)})
    totals = {k: np.zeros(4) for k in cuts}
    for j, (c, e) in enumerate(stock.CELLS):
        for i in range(128):
            t = simulate.draw(e, c, 2010000 + 1000 * j + i, n=breadth.STREAM)
            _, g, full, checks = few_pairs.draw(t, N, source=source)
            if len(g.ids) < N:
                continue
            a, _ = g.select(replace(CHECK, each=0), None)
            weights = np.stack([estimate(g, x) for x in (full, a)])
            scores = (
                few_search.sweep(
                    (t.test, photos),
                    e,
                    weights,
                    design.errors(e, False) * RULE.multiplier,
                    (1,),
                )[:, 0, :]
                / 2
            )
            for k, cut in cuts.items():
                if k == "eight":
                    pos, used = full, checks
                elif k == "none":
                    pos, used = a, ()
                else:
                    pos, used = replay(g, checks, cut)
                idx = int(not np.array_equal(pos, full))
                require(not idx or np.array_equal(pos, a), "new group")
                totals[k] += (len(used), idx, *scores[idx])
    return {
        k: dict(
            zip(("questions", "changes", "direct", "forecast"), v.tolist(), strict=True)
        )
        for k, v in totals.items()
    }


def compare(groups, full, answers):
    """An identical direction implies the same estimate. Check the converse."""
    before = None
    result = [len(answers)]
    for cut in CUTS.values():
        choice, used = replay(groups, answers, cut)
        different = False
        if not np.array_equal(full, choice):
            if before is None:
                before = estimate(groups, full)
            different = before.tobytes() != estimate(groups, choice).tobytes()
        result.extend((len(used), int(different)))
    return np.array(result)


def adverse(g, t):
    if len(g.ids) < N:
        return g, np.empty(0, int), ()
    g = replace(g, matched=1 - g.matched)
    return (
        g,
        *g.select(CHECK, lambda i, k: int(2 * t.menu.review[i, k]), stop_order=ORDER),
    )


def bounds(counts):
    """Every changed success decision requires a different input filter."""
    n = 1000 * len(stock.CELLS)
    full, *rest = map(int, counts.sum(0))
    result = {"requests": n, "eight": full, "by_cell": counts.tolist()}
    for i, (key, saving) in enumerate((("selective", 50), ("first", 25))):
        total, changed = rest[2 * i : 2 * i + 2]
        bound = loss_bound(changed, n)
        result[key] = {
            "grades": total,
            "filters_changed": changed,
            "worst_loss_pp": 100 * changed / n,
            "upper_pp": bound,
            "passed": 100 * total <= (100 - saving) * full and bound < 2,
        }
    return result


def stress(source):
    verify_rules(source)
    counts = np.zeros((2, len(stock.CELLS), 5), int)
    for j, (c, e) in enumerate(stock.CELLS):
        for i in range(1000):
            t = simulate.draw(e, c, 2610000 + 1000 * j + i, n=breadth.STREAM)
            _, g, full, checks = few_pairs.draw(t, N, source=source)
            counts[0, j] += compare(g, full, checks)
            counts[1, j] += compare(*adverse(g, t))
    return {
        "cells": [list(k) for k in stock.CELLS],
        "columns": [
            "eight",
            "selective",
            "selective_changed",
            "first",
            "first_changed",
        ],
        "ordinary": bounds(counts[0]),
        "reversed": bounds(counts[1]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    study.dump(a.out / "selective-dev.json", develop(a.source))
    study.dump(a.out / "selective-risk.json", stress(a.source))
