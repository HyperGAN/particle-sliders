"""Postpone redundant renders, then rescue short requests at the original budget.

With stable action identities, the hard validity of an existing scene
is known at its first pass. Every later attempt on that scene can wait
until we know whether the fixed schedule fills. Decisions below query
only OFF rejections and paid validity bits. Ranking happens afterward.
"""

from dataclasses import dataclass

import numpy as np

from .. import study
from ..archive import require
from ..policy import COUNT
from . import agreement, breadth, menu, retry


@dataclass(frozen=True)
class Collection:
    starts: int
    paid: np.ndarray
    scheduled_starts: int
    scheduled: np.ndarray
    reserved: int
    redirected: int


def collect(valid, order, limit, *, budget, rejected=None):
    """Return paid and counterfactual *schedule* masks, never unseen grades.

    In the two-attempt setting all 32 rows are admitted. In the
    three-attempt archive replay we retain the rejected starts too.
    If the budget cuts through a start, finish it before new starts.
    """
    n, width = valid.shape
    require(
        limit in (2, 3)
        and order.shape[0] == n
        and order.shape[1] >= 3
        and np.issubdtype(order.dtype, np.integer)
        and np.all((order[:, :3] >= 0) & (order[:, :3] < width))
        and np.all(np.diff(np.sort(order[:, :3], axis=1), axis=1) > 0),
        "need ordered distinct actions",
    )
    require(
        limit == 3 or (rejected is None and budget == 96 and n == 32),
        "two attempts require the complete 32-start schedule",
    )
    scheduled = np.zeros((n, width), dtype=bool)
    paid = np.zeros_like(scheduled)
    occupied = np.zeros(n, dtype=bool)
    pending = []
    starts = 0
    spent = 0

    def buy(i, k):
        nonlocal spent
        require(not paid[i, k] and spent < budget, "duplicate or over budget")
        spent += 1
        paid[i, k] = True
        occupied[i] |= valid[i, k]

    # Count all slots of the original order without looking through a
    # reservation. Remember an incomplete last start, including a bare OFF.
    partial = None
    while spent + len(pending) < budget:
        require(starts < n, "cannot spend the original allowance")
        i = starts
        starts += 1
        spent += 1
        if rejected is not None and rejected[i]:
            continue
        for j, k in enumerate(order[i, :limit]):
            if spent + len(pending) == budget:
                if not occupied[i]:
                    partial = (i, j)
                break
            scheduled[i, k] = True
            if occupied[i]:
                pending.append((i, k))
            else:
                buy(i, k)

    before = starts
    enough = occupied.sum() >= COUNT
    if not enough:
        if limit == 2:
            for i in range(24):
                if spent == budget or occupied.sum() >= COUNT:
                    break
                if not occupied[i]:
                    buy(i, order[i, 2])
        else:
            if partial is not None:
                i, j = partial
                for k in order[i, j:limit]:
                    if spent == budget or occupied[i]:
                        break
                    buy(i, k)
            while starts < n and spent + 2 <= budget and occupied.sum() < COUNT:
                i = starts
                starts += 1
                spent += 1
                if rejected is not None and rejected[i]:
                    continue
                for k in order[i, :2]:
                    if spent == budget or occupied[i]:
                        break
                    buy(i, k)

    # Restore the remaining slots in original order, without any lookahead.
    changed = len(pending) - (budget - spent)
    for i, k in pending[: budget - spent]:
        buy(i, k)
    require(
        0 <= changed <= len(pending)
        and spent == starts + int(paid.sum()) == before + int(scheduled.sum()) == budget
        and (not enough or (starts == before and np.array_equal(paid, scheduled))),
        "changed complete schedule or incorrect charge",
    )
    return Collection(starts, paid, before, scheduled, len(pending), changed)


def purchase(valid, order, baseline):
    """The two schedules can borrow only from each other's recorded actions."""
    require(baseline in ("balanced", "agreement"), "unknown starting plan")
    require(valid.shape == (32, menu.ACTIONS), "expected 32 scenes")
    d = collect(
        valid, order, 3 if baseline == "balanced" else 2, budget=breadth.RENDERS
    )
    mask = d.paid[: d.starts]
    require(mask.any(1).all() and not d.paid[d.starts :].any(), "missed a paid scene")
    return mask


def choose(table, mask, gram, cross, baseline):
    """Apply the original rank, including action order for tied scores."""
    base = study.locked()[1]
    pairs = agreement.paid(
        breadth.prefix(table, len(mask)), mask, gram[: len(mask)], cross, base
    )
    return pairs.pick(
        agreement.Rank() if baseline == "balanced" else agreement.ranks()[1]
    )


def select(t, baseline):
    order = retry.schedule(32, t.seed)
    mask = purchase(t.menu.valid[:32], order, baseline)
    scenes, cols = np.nonzero(mask & t.menu.valid[: len(mask)])
    cross = t.gram[scenes] @ t.coef[scenes, cols]
    return choose(t.menu, mask, t.gram, cross, baseline), mask
