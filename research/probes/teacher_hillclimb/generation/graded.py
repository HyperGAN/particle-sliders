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


@dataclass(frozen=True)
class Groups:
    ids: np.ndarray
    gram: np.ndarray
    products: np.ndarray
    matched: np.ndarray
    intensity: np.ndarray
    fallback: np.ndarray
    partition: tuple | None

    def select(self, rule, ask):
        """A low grade is evidence about this group alone. A tie uses match."""
        if self.partition is None:
            return np.argsort(-self.intensity, kind="stable")[:6], ()
        labels, centrality = self.partition
        values = self.intensity if rule.order == "intensity" else centrality
        answers = []
        options = []
        for group in (0, 1):
            members = np.flatnonzero(labels == group)
            order = members[np.argsort(-values[members], kind="stable")]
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
            options.append(
                ((value, self.matched[members].mean(), len(members)), order[:6])
            )
        return max(options, key=lambda a: a[0])[1], tuple(answers)

    def estimate(self, rule, ask):
        require(rule is None or rule in GRID, "unrecognized grading rule")
        if len(self.ids) < COUNT:
            return np.empty(0, int), None, False, ()
        if rule is None:
            indices, answers = self.fallback, ()
        else:
            indices, answers = self.select(rule, ask)
        weights, limited = consensus.scaled(
            self.gram,
            self.products,
            [stream.RULE],
            direction=indices,
            scale_on_direction=bool(rule and rule.subset),
        )
        w = weights[0] if rule is None else weights[0] * rule.multiplier
        return self.ids[indices], w, bool(limited[0]), answers


def prepare(table, paid, gram, products, bonus):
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
    if len(ids) < COUNT:
        empty = np.array([])
        return Groups(ids, empty, empty, empty, empty, empty, None)
    i, k = np.divmod(ids, menu.ACTIONS)
    x = gram[i]
    y = np.stack([products[pos] for pos in zip(i, k, strict=True)])
    default = stream.direction(pairs, rank, ids, method="top")
    return Groups(
        ids, x, y, visible.matched[i, k], visible.on[i, k], default, modes.split(x, y)
    )


def run(start, edit, ask, *, seed, rule, actions=None):
    """Use grade -1 when buying the images. Ask for 0, 1 or 2 only on demand.

    Pass None as the rule to replay the original coarse baseline.
    """
    require(rule is None or rule in GRID, "unrecognized grading rule")
    inputs = collect.Purchases(start, edit)
    paid = stream.buy(
        collect.prompts(seed, actions), inputs.open, inputs.acquire, floor=24
    )
    groups = prepare(
        inputs.table, paid, inputs.gram(), inputs.cross, rule is None or rule.bonus
    )
    direction, w, limited, answers = groups.estimate(rule, ask)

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
