"""Ask up to two ordinal questions in each group of similar edits."""

from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from .. import study
from ..archive import require
from ..policy import COUNT
from . import agreement, breadth, collect, consensus, menu, modes, stream


@dataclass(frozen=True)
class Rule:
    bonus: bool
    order: str
    each: int
    subset: bool
    multiplier: float


GRID = tuple(
    Rule(*args)
    for args in product(
        (True, False), ("intensity", "central"), (0, 1, 2), (False, True), (1.0, 0.95)
    )
)


def until_decided(a, b, read, order):
    """A wins a tie. Slots 0, 1 are in A, slots 2, 3 in B."""
    sizes = (len(a), len(b))
    require(
        min(sizes) >= 1
        and max(sizes) <= 2
        and len({*a, *b}) == sum(sizes)
        and sorted(order) == list(range(4))
        and all(type(i) is int for i in order),
        "need two disjoint groups and a four-slot permutation",
    )
    remaining, lead, answers = list(sizes), 0, []
    for index in order:
        group, slot = divmod(index, 2)
        if slot >= sizes[group]:
            continue
        key = (a, b)[group][slot]
        value = read(key)
        require(type(value) is int and 0 <= value <= 2, "need a grade from 0 to 2")
        answers.append((key, value))
        remaining[group] -= 1
        lead += value * (sizes[1] if group == 0 else -sizes[0])
        if lead >= 2 * sizes[0] * remaining[1]:
            return 0, tuple(answers)
        if lead + 2 * sizes[1] * remaining[0] < 0:
            return 1, tuple(answers)
    raise ValueError("incomplete grade sequence")


@dataclass(frozen=True)
class Groups:
    ids: np.ndarray
    gram: np.ndarray
    products: np.ndarray
    matched: np.ndarray
    intensity: np.ndarray
    fallback: np.ndarray
    partition: tuple | None

    def ordered(self, rule):
        labels, centrality = self.partition
        values = self.intensity if rule.order == "intensity" else centrality
        options = []
        for group in (0, 1):
            members = np.flatnonzero(labels == group)
            order = members[np.argsort(-values[members], kind="stable")]
            options.append(((self.matched[members].mean(), len(members)), order[:6]))
        return options

    def select(self, rule, ask, *, stop_order=None):
        """A low grade is evidence about this group alone. A tie uses match."""
        if self.partition is None:
            return np.argsort(-self.intensity, kind="stable")[:6], ()
        options = self.ordered(rule)
        if stop_order is not None:
            require(rule.each == 2, "stopping needs a two-grade allowance per group")
            orders = [
                x[1] for x in sorted(options, key=lambda row: row[0], reverse=True)
            ]
            a, b = [self.ids[row[:2]].tolist() for row in orders]
            winner, answers = until_decided(
                a, b, lambda key: ask(*divmod(key, menu.ACTIONS)), stop_order
            )
            return orders[winner], answers
        answers = []
        ranked = []
        for tie, order in options:
            scores = []
            for i in order[: rule.each]:
                key = int(self.ids[i])
                grade = ask(*divmod(key, menu.ACTIONS))
                require(
                    type(grade) is int and grade in (0, 1, 2),
                    "need a grade from 0 to 2",
                )
                scores.append(grade)
                answers.append((key, grade))
            value = sum(scores) / len(scores) if scores else 0
            ranked.append(((value, *tie), order))
        return max(ranked, key=lambda a: a[0])[1], tuple(answers)

    def estimate(self, rule, ask, *, stop_order=None):
        require(rule is None or rule in GRID, "unrecognized grading rule")
        require(
            stop_order is None or (rule and rule.each == 2), "need two grades per group"
        )
        if len(self.ids) < COUNT:
            return np.empty(0, int), None, False, ()
        if rule is None:
            indices, answers = self.fallback, ()
        else:
            indices, answers = self.select(rule, ask, stop_order=stop_order)
        weights, limited = consensus.scaled(
            self.gram,
            self.products,
            [stream.RULE],
            direction=indices,
            scale_on_direction=bool(rule and rule.subset),
        )
        w = weights[0] if rule is None else weights[0] * rule.multiplier
        return self.ids[indices], w, bool(limited[0]), answers


def prepare(table, paid, gram, products, bonus, *, required=COUNT):
    """Expose coarse intensity on paid cells. Never read the targeted grades."""
    n = len(paid)
    visible = breadth.prefix(table, n)
    grades = np.zeros(paid.shape)
    grades[paid] = np.digitize(visible.on[paid], [0.23, 0.75]) / 2
    visible = replace(visible, review=grades)
    keys = list(zip(*np.nonzero(visible.valid & paid), strict=True))
    require(set(keys) == set(products), "need exactly the eligible products")
    pairs = agreement.paid(
        visible,
        paid,
        gram[:n],
        np.array([products[k] for k in keys]),
        study.locked()[1],
        admitted=paid.any(1),
    )
    rank = agreement.ranks()[1]
    if not bonus:
        rank = replace(rank, direction=0.0)
    ids = pairs.pick(rank)
    require(0 < required <= COUNT and len(ids) <= required, "wrong eligible count")
    if len(ids) < required:
        empty = np.array([])
        return Groups(ids, empty, empty, empty, empty, empty, None)
    i, k = np.divmod(ids, menu.ACTIONS)
    x = gram[i]
    y = np.stack([products[pos] for pos in zip(i, k, strict=True)])
    default = (
        stream.direction(pairs, rank, ids, method="top")
        if required == COUNT
        else np.arange(min(6, required))
    )
    return Groups(
        ids, x, y, visible.matched[i, k], visible.on[i, k], default, modes.split(x, y)
    )


def run(start, edit, ask, *, seed, rule, actions=None, stop_order=None, floor=24):
    """Use grade -1 when buying the images. Ask for 0, 1 or 2 only on demand.

    Pass None as the rule to replay the original coarse baseline. For the
    four-grade rule, pass grade_order.locked() to stop when grades cannot
    change the selected group.
    """
    require(rule is None or rule in GRID, "unrecognized grading rule")
    inputs = collect.Purchases(start, edit)
    paid = stream.buy(
        collect.prompts(seed, actions), inputs.open, inputs.acquire, floor=floor
    )
    groups = prepare(
        inputs.table, paid, inputs.gram(), inputs.cross, rule is None or rule.bonus
    )
    direction, w, limited, answers = groups.estimate(rule, ask, stop_order=stop_order)

    def key(i):
        return divmod(int(i), menu.ACTIONS)

    result = collect.Collection(
        tuple(inputs.bought),
        tuple(map(key, groups.ids)),
        w,
        tuple(inputs.cross),
        len(paid),
        tuple(map(key, direction)),
        limited,
    )
    return modes.Reviewed(result, tuple((key(i), v) for i, v in answers))
