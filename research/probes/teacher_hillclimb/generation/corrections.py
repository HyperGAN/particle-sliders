"""Estimate a fixed-panel difference by checking binary predictions one fit at a time."""

from bisect import bisect_right
from dataclasses import dataclass
from math import comb

import numpy as np

from ..archive import require

LOOKS = (25, 45, 65)
THRESHOLD = 1000


def tails(size, paid, found):
    """Numerators of P(X <= found) and P(X >= found) for each possible total.

    The total runs from found through found + size - paid. Changing one
    population failure to success crosses the observed count only for
    samples containing that item and exactly 'found' other successes.
    """
    require(0 <= found <= paid <= size, "invalid inspection counts")
    denominator = comb(size, paid)
    low = denominator
    lower, upper = [], []
    for k in range(found, found + size - paid + 1):
        ways = comb(k, found)
        lower.append(low)
        upper.append(denominator - low + ways * comb(size - k, paid - found))
        if paid > found and k < size - paid + found:
            low -= ways * comb(size - k - 1, paid - found - 1)
    return denominator, lower, upper


def bounds(negative, positive):
    """Invert both products of independent one-sided tests using integer counts."""
    a, down, up = tails(*negative)
    b, left, right = tails(*positive)
    reverse = down[::-1]
    start = positive[2] - negative[2]
    lower, upper = 1, 0
    for i, (lo, hi) in enumerate(zip(left, right, strict=True)):
        # Of the possible negative totals, keep the central range where
        # both products are strictly above 1/1000.
        first = bisect_right(up, (a * b) // (THRESHOLD * lo))
        last = len(up) - 1 - bisect_right(reverse, (a * b) // (THRESHOLD * hi))
        if first <= last:
            lower_candidate, upper_candidate = start + i - last, start + i - first
            if upper < lower:
                lower, upper = lower_candidate, upper_candidate
            else:
                lower, upper = min(lower, lower_candidate), max(upper, upper_candidate)
    return lower, upper


@dataclass(frozen=True)
class Design:
    predictions: np.ndarray
    priority: tuple
    groups: tuple


def design(predictions, *, seed, complete=None):
    """Rows are proposed and alternative. -1 buys a fit up front, 0/1 predicts it.

    A missing collection is already known to fail. Use a fresh seed fixed
    before any outcomes. Freeze the entire population and each fit's seed.
    """
    z = np.array(predictions, copy=True)
    require(
        z.ndim == 2
        and z.shape[0] == 2
        and 0 < z.shape[1] <= 320
        and np.isin(z, [-1, 0, 1]).all(),
        "need two predictions per request",
    )
    mask = np.ones_like(z, bool) if complete is None else np.asarray(complete)
    require(mask.shape == z.shape and mask.dtype == bool, "invalid completion mask")
    z = z.astype(int)
    z[~mask] = 0
    priority = tuple(np.flatnonzero(z < 0).tolist())
    positive = np.arange(2)[:, None] == z
    groups = tuple(
        tuple(
            np.random.default_rng(seed + i)
            .permutation(np.flatnonzero(mask & (z >= 0) & (positive == bool(i))))
            .tolist()
        )
        for i in range(2)
    )
    z.flags.writeable = False
    return Design(z, priority, groups)


def run(plan, acquire):
    """Call acquire(arm, request) only for purchased fits. Return percentage points."""
    p = plan.predictions
    size = p.shape[1]
    inspected = set()

    def buy(i):
        require(i not in inspected, "repeated fit")
        inspected.add(i)
        y = acquire(*divmod(i, size))
        require(y in (0, 1), "expected a binary outcome")
        return int(y)

    base = int(np.maximum(p[0], 0).sum() - np.maximum(p[1], 0).sum())
    for i in plan.priority:
        base += buy(i) * (1 if i < size else -1)
    counts = [[len(ids), 0, 0] for ids in plan.groups]
    lower, upper = -counts[0][0], counts[1][0]
    history = []
    for pct in (*LOOKS, 100):
        for ids, record in zip(plan.groups, counts, strict=True):
            n = (len(ids) * pct + 99) // 100
            for i in ids[record[1] : n]:
                record[2] += int(buy(i) != p.flat[i])
            record[1] = n
        if pct == 100:
            lower = upper = counts[1][2] - counts[0][2]
        else:
            low, high = bounds(*counts)
            lower, upper = max(low, lower), min(high, upper)
        valid = lower <= upper
        interval = [base + lower, base + upper] if valid else None
        history.append(
            {
                "look": pct,
                "fits": len(inspected),
                "net_interval": interval,
                "negative": counts[0].copy(),
                "positive": counts[1].copy(),
            }
        )
        if valid and (upper - lower) * 10 <= size:
            return {
                "fits": len(inspected),
                "priority": len(plan.priority),
                "estimate_pp": 50 * (2 * base + lower + upper) / size,
                "interval_pp": [100 * x / size for x in interval],
                "history": history,
            }
    raise AssertionError("full inspection must give the exact count")


def screen(predictions, *, seed, acquire, complete=None):
    return run(design(predictions, seed=seed, complete=complete), acquire)
