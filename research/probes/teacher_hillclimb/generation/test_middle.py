"""The middle budget cannot see unpaid retries or skip a required render."""

from dataclasses import replace

import numpy as np
import pytest

from .. import study
from . import agreement, breadth, middle, retry, saving
from . import simulate as s

pytestmark = pytest.mark.research


@pytest.mark.parametrize("reader", saving.READERS)
def test_costs_and_choices_depend_only_on_known_pairs(reader):
    c, e, seed = next(middle.tasks(True))
    task = s.draw(e, c, seed, n=breadth.STREAM)
    scoring, rank = study.locked()[1], agreement.ranks()[1]
    table, full, buy = middle.setup(task, reader, scoring, rank)
    first = buy.initial
    order = retry.schedule(32, seed)
    assert first[np.arange(32), order[:, 0]].all()
    for plan in middle.GRID:
        paid = buy.pay(plan)
        random = buy.pay(plan, random_seed=task.seed)
        assert paid.sum() == random.sum()
        for x in (paid, random):
            assert not (x & ~full).any()
            assert not (first & ~x).any()
            assert (x & table.valid).any(1).sum() >= 16
        if plan.deficit == "fixed":
            assert paid.sum() == max(first.sum(), 32 + plan.base)
    # Make everything outside the already bought pool uninformative.
    changed = replace(task.menu)
    unseen = np.ones_like(changed.valid, dtype=bool)
    unseen[:32] = ~first
    edited = replace(
        task,
        menu=replace(
            changed,
            valid=changed.valid & ~unseen,
            on=np.where(unseen, 0, changed.on),
            review=np.where(unseen, -0.5, changed.review),
        ),
        coef=np.where(unseen[..., None, None], np.nan, task.coef),
    )
    _, _, alt = middle.setup(edited, reader, scoring, rank)
    for plan in middle.GRID:
        np.testing.assert_array_equal(alt.pay(plan), buy.pay(plan))
    with pytest.raises(ValueError):
        buy.pay(replace(middle.GRID[0], base=100))


def test_retries_on_required_scenes_remain_even_if_schedule_says_stop():
    c, e, seed = next(middle.tasks(True))
    task = s.draw(e, c, seed, n=breadth.STREAM)
    edited = replace(
        task, menu=replace(task.menu, valid=np.zeros_like(task.menu.valid))
    )
    _, full, buy = middle.setup(
        edited, "coarse", study.locked()[1], agreement.ranks()[1]
    )
    for plan in middle.GRID:
        np.testing.assert_array_equal(full, buy.pay(plan))


def test_tied_order_has_all_three_invalid_positions():
    c, e, seed = next(middle.tasks(True))
    task = s.draw(e, c, seed, n=breadth.STREAM)
    _, _, buy = middle.setup(task, "targeted", study.locked()[1], agreement.ranks()[1])
    single = np.flatnonzero(buy.initial.sum(1) == 1)
    assert len(buy.orders) == 3 and len(middle.GRID) == 48
    for order in buy.orders.values():
        np.testing.assert_array_equal(np.sort(order), single)
    assert not np.array_equal(buy.orders["first"], buy.orders["last"])
