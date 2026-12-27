"""Check finite population tails against enumeration and inspect both correction signs."""

from itertools import product
from math import comb

import numpy as np
import pytest

from . import corrections as c

pytestmark = pytest.mark.research


def brute_tails(size, paid, x):
    counts = []
    for k in range(x, x + size - paid + 1):
        mass = [comb(k, j) * comb(size - k, paid - j) for j in range(paid + 1)]
        assert sum(mass) == comb(size, paid)
        counts.append((k, sum(mass[: x + 1]), sum(mass[x:])))
    return counts


def test_all_possible_small_populations():
    for m in range(11):
        for n in range(m + 1):
            for x in range(n + 1):
                den, lower, upper = c.tails(m, n, x)
                assert den == comb(m, n)
                assert list(
                    zip(range(x, x + m - n + 1), lower, upper, strict=True)
                ) == brute_tails(m, n, x)


@pytest.mark.parametrize(
    "m,n,p,q", [(0, 0, 13, 6), (10, 4, 8, 3), (20, 8, 31, 23), (17, 17, 8, 5)]
)
def test_inversion_in_both_directions(m, n, p, q):
    den = comb(m, n) * comb(p, q)
    for x, y in product(range(n + 1), range(q + 1)):
        cases = []
        for i, lo, hi in brute_tails(m, n, x):
            for j, a, b in brute_tails(p, q, y):
                if min(lo * b, hi * a) * 1000 > den:
                    cases.append(j - i)
        assert c.bounds((m, n, x), (p, q, y)) == (min(cases), max(cases))


def test_risk_for_every_total_on_two_small_panels():
    # Count all positions of the disagreements at each planned look. For a
    # fixed pair of totals, union bound the chance of losing its net value.
    m, p = 19, 21
    odds = [[0] * (p + 1) for _ in range(m + 1)]
    for pct in c.LOOKS:
        a, b = ((pct * z + 99) // 100 for z in (m, p))
        den = comb(m, a) * comb(p, b)
        for x, y in product(range(a + 1), range(b + 1)):
            low, high = c.bounds((m, a, x), (p, b, y))
            for i, j in product(range(x, m - a + x + 1), range(y, p - b + y + 1)):
                if not low <= j - i <= high:
                    odds[i][j] += (
                        comb(i, x)
                        * comb(m - i, a - x)
                        * comb(j, y)
                        * comb(p - j, b - y)
                        / den
                    )
    assert 0 < np.max(odds) < 0.048


def test_charges_only_requested_fits_and_trusts_no_outcomes_in_advance():
    y = np.ones((2, 160), int)
    y[1] = 0
    mask = np.ones_like(y, bool)
    mask[0, 0] = False
    y[0, 0] = 0
    z = y.copy()
    z[:, 1:6] = -1
    calls = []

    def acquire(a, i):
        assert mask[a, i] and (a, i) not in calls
        calls.append((a, i))
        return y[a, i]

    result = c.screen(z, seed=670, acquire=acquire, complete=mask)
    assert result["priority"] == 10
    assert result["fits"] == len(calls) < 240
    assert result["interval_pp"][0] <= 100 * 159 / 160 <= result["interval_pp"][1]
    assert result["interval_pp"][1] - result["interval_pp"][0] <= 10
    assert np.array_equal(z[:, 1:6], -np.ones((2, 5)))
    assert set(calls[:10]) == set(product((0, 1), range(1, 6)))


def test_no_uninspected_ids_when_all_unknown_and_missing_inputs_are_free():
    def never(a, i):
        raise AssertionError

    y = np.array([[0, 1], [1, 1]])
    result = c.screen(-np.ones_like(y), seed=5, acquire=lambda a, i: y[a, i])
    assert result["fits"] == 4 and result["interval_pp"] == [-50, -50]
    x = c.screen(y, seed=5, acquire=never, complete=np.zeros_like(y, bool))
    assert x["fits"] == 0 and x["estimate_pp"] == 0
    with pytest.raises(ValueError):
        c.screen([[1], [2]], seed=5, acquire=never)


def test_changed_decisions_have_the_correct_sign_at_full_inspection():
    for p in product((-1, 0, 1), repeat=4):
        plan = c.design(np.reshape(p, (2, -1)), seed=71)
        for y in product((0, 1), repeat=4):
            result = c.run(plan, lambda a, i, y=y: y[2 * a + i])
            assert result["estimate_pp"] == 50 * (sum(y[:2]) - sum(y[2:]))
