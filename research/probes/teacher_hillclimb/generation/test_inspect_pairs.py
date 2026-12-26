"""Check the query bound by exhaustive enumeration on small menus."""

from itertools import product

import numpy as np
import pytest

from .. import policy, transfer
from .. import replace as repair
from . import inspect_pairs as q

pytestmark = pytest.mark.research


def test_certificate_is_the_smallest_sufficient_set():
    items = [("one", i, k) for i, k in ((1, 1), (2, 1), (1, 2), (3, 1), (2, 2), (4, 1))]
    assignments = list(product((False, True), repeat=len(items)))

    def choice(bits):
        winners = {}
        for i in sorted(range(len(items)), key=lambda i: bits[i], reverse=True):
            winners.setdefault(items[i][1], items[i])
            if len(winners) == 2:
                break
        return set(winners.values())

    seats = [choice(a) for a in assignments]
    for i, labels in enumerate(assignments):
        fail = [
            {j for j, (a, b) in enumerate(zip(labels, x, strict=True)) if a != b}
            for x, y in zip(assignments, seats, strict=True)
            if y != seats[i]
        ]
        subsets = [{j for j, bit in enumerate(mask) if bit} for mask in assignments]
        minimum = min(len(s) for s in subsets if all(s & wrong for wrong in fail))
        assert minimum == q.certificate(
            items, seats[i], {k for k, b in zip(items, labels, strict=True) if b}
        )


def test_exact_replacement_order_under_ties_and_hidden_grade_changes():
    for seed in range(96):
        rng = np.random.default_rng(seed)
        rows = [
            {
                "vibe": "demo",
                "scene": i,
                "option": j,
                "kept": i <= policy.COUNT and j == 2,
                "valid": True,
                "boss": float(rng.choice([0.4, 0.7, 1.0])),
            }
            for i in range(1, 25)
            for j in range(1, 4)
        ]
        rng.shuffle(rows)
        original, priority = q.order(rows)
        positive = {k for k in priority if rng.random() < seed / 95}

        def expected(grades, rows=rows, original=original):
            return repair.protect(
                [
                    (transfer.key(r), r["scene"], transfer.key(r) in grades, r["boss"])
                    for r in rows
                ],
                original,
            )

        for schedule in (q.LOCK, (1, 0), (2, 16)):
            asked = []

            def inspect(k, asked=asked, good=positive):
                assert k not in asked
                asked.append(k)
                return k in good

            actual, keys = q.inspect(rows, inspect, schedule=schedule)
            assert tuple(asked) == keys and actual == expected(positive)
            known = positive & set(keys)
            assert (
                expected(known)
                == actual
                == expected(known | (set(priority) - set(keys)))
            )
            assert q.certificate(priority, actual, positive) <= len(keys)


def test_development_trace():
    from ..archive import read
    from .simulate import DATA

    got = q.develop(DATA)
    assert got == read(DATA / "checks-dev.json")
    assert got["total"]["challenger_first"] < got["total"]["incumbent_first"]
