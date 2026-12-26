"""Check the query bound by exhaustive enumeration on small menus."""

from itertools import product

import numpy as np
import pytest

from .. import policy, transfer
from .. import replace as repair
from . import inspect_pairs as q

pytestmark = pytest.mark.research


@pytest.mark.parametrize(
    "bad",
    [
        {"valid": "False"},
        {"kept": "0"},
        {"boss": np.nan},
        {"boss": np.inf},
        {"scene": 16.5},
        {"option": "1"},
    ],
)
def test_reject_ambiguous_candidates_before_inspection(bad):
    rows = [
        {
            "vibe": "print",
            "scene": i,
            "option": 1,
            "kept": i < 16,
            "valid": True,
            "boss": 1,
        }
        for i in range(17)
    ]
    rows[-1].update(bad)
    with pytest.raises(ValueError, match="valid pool"):
        q.inspect(rows, lambda k: pytest.fail("charged an invalid pool"))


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


def test_budget_is_a_real_prefix_and_two_inspected_answers_are_required():
    from .. import archive
    from . import limited

    rows = [r for r in archive.load() if r["valid"] and r["vibe"] == "sunlight"]
    original, priority = q.order(rows)
    for seed in (0, 1, 2, 3, 4):
        rng = np.random.default_rng(seed)
        positive = {k for k in priority if rng.random() < seed / 4}
        full, answers = q.inspect(rows, positive.__contains__)
        for n in (None, 0, 1, 2, 8, 16, 32, 90):
            prefix = answers[:n]
            log = []

            def review(k, log=log, prefix=prefix, good=positive):
                assert k == prefix[len(log)]
                log.append(k)
                return k in good

            result, paid = limited.select(rows, review, n)
            assert paid == prefix == tuple(log)
            if n in (None, 90):
                assert full == result
            if n in (0, 1):
                assert result == original
            assert set(result) - set(original) <= set(prefix) & positive
            assert set(original) - set(result) <= set(prefix) - positive
            ranked = [
                (
                    transfer.key(r),
                    r["scene"],
                    transfer.key(r) in positive
                    if transfer.key(r) in paid
                    else r["kept"],
                    r["boss"],
                )
                for r in rows
            ]
            assert result == repair.protect(ranked, original)
    for bad in (-1, True, 1.1):
        with pytest.raises(ValueError, match="invalid limit"):
            limited.select(rows, pytest.fail, bad)
