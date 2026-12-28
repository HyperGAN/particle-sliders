"""Estimate a filter from fewer purchased pairs and teach it on 16 fresh fields."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from ..archive import require
from ..policy import COUNT
from . import (
    collect,
    consensus,
    grade_order,
    grade_search,
    graded,
    menu,
    modes,
    simulate,
    stream,
)
from . import recovery as r

SIZES = (4, 6, 8, 10, 12)
KEEP = (1, 3, 6)
SHAPES = tuple(
    (consensus.Rule(shrink, q, 1), subset)
    for shrink in (0, 0.25, 1)
    for q in (None, 0.5, 0.75, 0.875)
    for subset in ((False, True) if q is not None else (False,))
)
FACTORS = tuple(i / 40 for i in range(34, 45))


@dataclass(frozen=True)
class Rule:
    count: int
    strongest: int
    shrink: float
    quantile: float | None
    subset: bool
    multiplier: float

    def shape(self):
        return consensus.Rule(self.shrink, self.quantile, 1), self.subset


REFERENCE = Rule(COUNT, 6, 0, 0.75, False, 0.95)
SHRUNK = Rule(COUNT, 6, 1, 0.75, False, 0.95)
UPPER = Rule(COUNT, 6, 0, 0.875, False, 0.95)
GRID = tuple(
    Rule(n, k, rule.strength, rule.quantile, subset, m)
    for n, k, (rule, subset), m in product(SIZES, KEEP, SHAPES, FACTORS)
)


def decide(table, paid, gram, products, n, ask, *, source, review=True):
    groups = graded.prepare(table, paid, gram, products, False, required=n)
    if len(groups.ids) < n:
        return groups, np.empty(0, int), ()
    rule = grade_search.locked(source)["few" if review else "none"]
    order = grade_order.locked(source) if review else None
    selected, answers = groups.select(rule, ask, stop_order=order)
    return groups, selected, answers


def base_weights(groups, direction, shapes):
    """Return one unscaled filter per shrinkage and length rule."""
    result = {}
    for subset in (False, True):
        rules = [a for a, b in shapes if b == subset]
        if not rules:
            continue
        w, limited = consensus.scaled(
            groups.gram,
            groups.products,
            rules,
            direction=direction,
            scale_on_direction=subset,
            required=len(groups.ids),
        )
        for rule, item, flag in zip(rules, w, limited, strict=True):
            result[rule, subset] = item, bool(flag)
    return result


def estimate(groups, selected, rule, *, refine=None):
    if len(groups.ids) < rule.count:
        return np.empty(0, int), None, False
    direction = selected[: rule.strongest]
    shape = rule.shape()
    w, limited = base_weights(groups, direction, [shape])[shape]
    w = w * rule.multiplier
    if refine is not None:
        w = refine(groups.gram.mean(0), w)
    return groups.ids[direction], w, limited


def draw(t, n, *, source, review=True):
    """Simulator access to only the purchased RGB products and requested grades."""
    mask = stream.purchase(t, t.menu, n, required=n)
    i, k = np.nonzero(mask & t.menu.valid[: len(mask)])
    products = dict(zip(zip(i, k, strict=True), t.gram[i] @ t.coef[i, k], strict=True))

    def ask(a, b):
        z = t.menu.review[a, b]
        require(mask[a, b] and t.menu.valid[a, b] and z in (0, 0.5, 1), "unpaid grade")
        return int(2 * z)

    return mask, *decide(
        t.menu, mask, t.gram, products, n, ask, source=source, review=review
    )


def simulate_choice(t, rule, *, source=simulate.DATA, review=True, refine=None):
    mask, groups, selected, answers = draw(t, rule.count, source=source, review=review)
    direction, w, limited = estimate(groups, selected, rule, refine=refine)
    return r.estimate(
        t, mask, groups.ids, direction, w, limited, answers, required=rule.count
    )


def run(start, edit, ask, *, seed, rule=None, actions=None, review=True, refine=None):
    """Request only the paid pairs. No estimate when the declared count falls short."""
    if rule is None:
        from .few_search import locked

        rule = locked()
    require(
        rule in (REFERENCE, SHRUNK, UPPER) or rule in GRID,
        "unknown small-collection policy",
    )
    n = rule.count
    inputs = collect.Purchases(start, edit)
    paid = stream.buy(
        collect.prompts(seed, actions), inputs.open, inputs.acquire, floor=n, required=n
    )
    return finish(inputs, paid, ask, rule, review=review, refine=refine)


def finish(inputs, paid, ask, rule, *, review=True, refine=None):
    """Ask for grades only after the last purchase, even if the price was adaptive."""
    n = rule.count
    groups, selected, answers = decide(
        inputs.table,
        paid,
        inputs.gram(),
        inputs.cross,
        n,
        ask,
        source=simulate.DATA,
        review=review,
    )
    return assemble(inputs, paid, rule, groups, selected, answers, refine=refine)


def assemble(inputs, paid, rule, groups, selected, answers, *, refine=None):
    """Build a collection after choosing a group and recording any answers."""
    ids, w, limited = estimate(groups, selected, rule, refine=refine)
    return pack(inputs, paid, rule.count, groups, answers, ids, w, limited)


def pack(inputs, paid, n, groups, answers, ids, w, limited):
    """Return the estimate with the actual queries, purchases and direction pairs."""

    def key(i):
        return divmod(int(i), menu.ACTIONS)

    result = collect.Collection(
        tuple(inputs.bought),
        tuple(map(key, groups.ids)),
        w,
        tuple(inputs.cross),
        len(paid),
        tuple(map(key, ids)),
        limited,
        required=n,
    )
    return modes.Reviewed(result, tuple((key(i), v) for i, v in answers))
