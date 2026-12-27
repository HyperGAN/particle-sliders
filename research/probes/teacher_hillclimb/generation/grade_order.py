"""Keep the four-grade choices while stopping as soon as remaining scores cannot matter."""

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import breadth, grade_search, graded, middle, simulate, stream

ORDERS = tuple(permutations(range(4)))
FILE = "grade-order.json"
DIGEST = "7ea789f93f5403c5c3d168793878cc0e0e483d4d598169ec4f6e82bdfe4ae15b"


def locked(source=simulate.DATA):
    require(
        archive.digest((source / FILE).read_bytes()) == DIGEST,
        "different question order",
    )
    return tuple(archive.read(source / FILE)["order"])


def candidates(t, rule):
    paid = stream.purchase(t, t.menu, 24)
    i, k = np.nonzero(paid & t.menu.valid[: len(paid)])
    cross = dict(zip(zip(i, k, strict=True), t.gram[i] @ t.coef[i, k], strict=True))
    return graded.prepare(t.menu, paid, t.gram, cross, rule.bonus)


def prices(groups, rule, grades):
    """Cost for every order. Verify against the exact winner with all four."""
    if not groups.partition:
        require(not grades, "unexpected grades without groups")
        return [0] * len(ORDERS), 0
    options = groups.ordered(rule)
    original = (0, 1, 2, 3) if options[0][0] >= options[1][0] else (2, 3, 0, 1)
    indices = [
        groups.ids[v[:2]].tolist()
        for _, v in sorted(options, key=lambda x: x[0], reverse=True)
    ]
    a, b = indices
    require(set(grades) == set(a + b), "different grade pool")
    second = sum(grades[i] for i in a) * len(b) < sum(grades[i] for i in b) * len(a)
    costs = []
    for order in ORDERS:
        winner, seen = graded.until_decided(a, b, grades.__getitem__, order)
        require(winner == second, "different winner on early exit")
        costs.append(len(seen))
    return costs, costs[ORDERS.index(original)]


def develop(source):
    rule = grade_search.locked(source)["few"]
    total = np.zeros(len(ORDERS), dtype=int)
    full = 0
    for c, e, seed in middle.tasks(True):
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        groups = candidates(t, rule)
        *_, answers = groups.estimate(
            rule, lambda i, k, t=t: int(2 * t.menu.review[i, k])
        )
        full += len(answers)
        total += prices(groups, rule, dict(answers))[0]
    return {
        "full": full,
        "order": list(ORDERS[int(total.argmin())]),
        "totals": total.tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    study.dump(a.out / FILE, develop(a.source))
