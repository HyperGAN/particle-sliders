"""Keep the four-grade choices while stopping as soon as remaining scores cannot matter."""

import argparse
from dataclasses import replace
from itertools import permutations
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import (
    breadth,
    grade_game,
    grade_search,
    graded,
    menu,
    middle,
    simulate,
    stream,
    teaching,
)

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


def evaluate(source):
    rule = grade_search.locked(source)["few"]
    order = locked(source)
    choice = ORDERS.index(order)
    design = teaching.locked(source)
    rows, errors = [], []
    for (_, head, _, w), receipt, _ in grade_game.checked(source):
        c, e, seed, arm = head[:4]
        if arm != "few":
            continue
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        groups = candidates(t, rule)
        grades = dict(
            zip(
                map(int, receipt["inspections"].split()),
                map(int, receipt["votes"]),
                strict=True,
            )
        )
        counts, original = prices(groups, rule, grades)
        # Give the collector access only to answers in the full record.
        selected, common, limited, trace = groups.estimate(
            rule,
            lambda i, k, grades=grades: grades[i * menu.ACTIONS + k],
            stop_order=order,
        )
        require(
            len(trace) == counts[choice]
            and int(limited) == int(receipt["limited"])
            and " ".join(map(str, selected)) == receipt["direction"]
            and np.array_equal(common, None if w is None else w[0]),
            "different early direction or target",
        )
        partial = dict(
            receipt,
            inspections=" ".join(str(i) for i, _ in trace),
            votes="".join(str(v) for _, v in trace),
        )
        # Rebuild the paid RGB observations with even the skipped scores hidden.
        exposed = np.full_like(t.menu.review, np.nan)
        for i, v in trace:
            require(t.menu.review.flat[i] == v / 2, "different grade")
            exposed.flat[i] = v / 2
        masked = replace(t, menu=replace(t.menu, review=exposed))
        errors.append(
            grade_game.verify_one(
                masked, rule, partial, common, design, stop_order=order
            )
        )
        rows.append(
            {
                "seed": seed,
                "full": len(grades),
                "original": original,
                "stopped": len(trace),
                "minimum": min(counts),
                "inspections": partial["inspections"],
                "votes": partial["votes"],
            }
        )
    return {
        "rows": rows,
        "max_abs": max(errors),
        "totals": {
            k: sum(r[k] for r in rows)
            for k in ("full", "original", "stopped", "minimum")
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.test:
        study.dump(a.out / "grade-stopping.json", evaluate(a.source))
    else:
        study.dump(a.out / FILE, develop(a.source))
