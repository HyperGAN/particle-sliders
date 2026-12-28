"""Postpone redundant renders, then rescue short requests at the original budget.

With stable action identities, the hard validity of an existing scene
is known at its first pass. Every later attempt on that scene can wait
until we know whether the fixed schedule fills. Decisions below query
only OFF rejections and paid validity bits. Ranking happens afterward.
"""

from collections.abc import Callable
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
    eligible: np.ndarray


def run(
    order: np.ndarray,
    limit: int,
    *,
    width: int,
    budget: int,
    start: Callable[[int], bool],
    edit: Callable[[int, int], bool],
) -> Collection:
    """Collect online. Call the supplied functions once per charged render.

    start(i) buys OFF and returns whether edits are allowed. edit(i, k)
    buys action k there and returns its hard validity. Use stable per-cell
    seeds and save scores and images in the caller. Only use paid cells to
    rank afterward. No images or grades are required up front.

    Three-attempt schedules support rejected starts, with enough rows to
    spend the original budget. Two-attempt schedules require exactly 32
    admitted starts. If a callback fails, the caller owns any partial work.
    """
    require(
        all(
            isinstance(a, (int, np.integer)) and not isinstance(a, bool)
            for a in (budget, width, limit)
        )
        and order.ndim == 2
        and budget > 0
        and width >= 3,
        "invalid schedule or budget",
    )
    budget, width, limit = map(int, (budget, width, limit))
    n = len(order)
    require(budget <= n * (limit + 1), "budget exceeds available actions")
    require(
        limit in (2, 3)
        and order.shape[1] >= 3
        and np.issubdtype(order.dtype, np.integer)
        and np.all((order[:, :3] >= 0) & (order[:, :3] < width))
        and np.all(np.diff(np.sort(order[:, :3], axis=1), axis=1) > 0),
        "need ordered distinct actions",
    )
    require(
        limit == 3 or (budget == 96 and n == 32),
        "two attempts require the complete 32-start schedule",
    )
    scheduled = np.zeros((n, width), dtype=bool)
    paid = np.zeros_like(scheduled)
    eligible = np.zeros_like(paid)
    occupied = np.zeros(n, dtype=bool)
    pending = []
    starts = 0
    spent = 0

    def begin():
        nonlocal spent, starts
        require(starts < n and spent < budget, "exhausted starts or budget")
        i = starts
        starts += 1
        spent += 1
        allowed = start(i)
        require(isinstance(allowed, (bool, np.bool_)), "expected an OFF admission bit")
        require(limit == 3 or allowed, "two-attempt trial requires admitted starts")
        return i, allowed

    def buy(i, k):
        nonlocal spent
        require(not paid[i, k] and spent < budget, "duplicate or over budget")
        spent += 1
        paid[i, k] = True
        passed = edit(i, k)
        require(isinstance(passed, (bool, np.bool_)), "expected an edit validity bit")
        eligible[i, k] = passed
        occupied[i] |= passed

    # Count all slots of the original order without looking through a
    # reservation. Remember an incomplete last start, including a bare OFF.
    partial = None
    while spent + len(pending) < budget:
        i, allowed = begin()
        if not allowed:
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
                i, allowed = begin()
                if not allowed:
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
    return Collection(starts, paid, before, scheduled, len(pending), changed, eligible)


def collect(valid, order, limit, *, budget, rejected=None):
    """Replay using exactly the same callbacks as live collection."""
    require(
        valid.shape[0] == len(order)
        and (rejected is None or len(rejected) == len(order)),
        "unpaired schedule",
    )
    return run(
        order,
        limit,
        width=valid.shape[1],
        budget=budget,
        start=lambda i: rejected is None or not rejected[i],
        edit=lambda i, k: valid[i, k],
    )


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
