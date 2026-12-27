"""Verify the purchased pairs, on-demand judgments and common map on whole images."""

from dataclasses import replace

import numpy as np

from .. import study
from ..archive import require
from ..policy import COUNT
from . import (
    agreement,
    breadth,
    collect,
    consensus,
    few_search,
    grade_game,
    menu,
    modes,
    simulate,
    stream,
    teaching,
)
from . import few_game as game
from . import few_pairs as few


def full(start, edit, ask, *, seed, rule):
    """Repeat the 96-render comparator. Every eligible pair gets graded."""

    def neutral(i):
        return replace(start(i), grade=0)

    def positive(i, k):
        item = edit(i, k)
        if item is None:
            return None
        return replace(item, grade=ask(i, k))

    inputs = collect.Purchases(neutral, positive)
    admitted = np.array([inputs.open(i) for i in range(32)])
    gram = inputs.gram()

    def visible(mask):
        return agreement.paid(
            inputs.table,
            mask,
            gram,
            inputs.products(),
            study.locked()[1],
            admitted=admitted,
        )

    mask, ids = collect.schedule(
        collect.prompts(seed, None),
        admitted,
        inputs.acquire,
        visible,
        plan="full",
        max_renders=96,
    )
    w, limited = None, False
    selected = []
    if len(ids) == COUNT:
        rank = agreement.ranks()[1]
        pos = stream.direction(visible(mask), rank, ids, method="top")
        selected = ids[pos]
        products = np.stack([inputs.cross[divmod(int(j), menu.ACTIONS)] for j in ids])
        weights, limit = consensus.scaled(
            gram[ids // menu.ACTIONS], products, [stream.RULE], direction=pos
        )
        w, limited = weights[0] * rule.multiplier, bool(limit[0])

    def key(i):
        return divmod(int(i), menu.ACTIONS)

    result = collect.Collection(
        tuple(inputs.bought),
        tuple(map(key, ids)),
        w,
        tuple(inputs.cross),
        32,
        tuple(map(key, selected)),
        limited,
    )
    answers = tuple((k, int(2 * inputs.table.review[k])) for k in inputs.cross)
    return modes.Reviewed(result, answers)


def verify(source):
    design = teaching.locked(source)
    small = few_search.locked(source)
    totals = {
        a: {"requests": 0, "max_abs": 0.0, "renders": 0, "checks": 0, "measured": 0}
        for a in game.ARMS[game.TAG]
        if a != "clean"
    }
    for (_, head, _, target), info, _ in game.checked(source):
        c, e, seed, a = head[:4]
        if a not in totals:
            continue
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        rule = small if a == "small" else few.REFERENCE
        runner = full if a == "full" else few.run
        error = grade_game.verify_one(t, rule, info, target, design, runner=runner)
        record = totals[a]
        record["requests"] += 1
        record["max_abs"] = max(record["max_abs"], error)
        record["renders"] += int(info["renders"])
        record["checks"] += len(info["votes"]) + int(info["targeted_pairs"])
        record["measured"] += int(info["supplied_pairs"])
    require(
        all(v["requests"] == game.N * len(game.stock.CELLS) for v in totals.values()),
        "incomplete replay",
    )
    return totals
