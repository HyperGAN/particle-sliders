"""Check every charge before examining a grade and preserve complete baselines."""

import numpy as np
import pytest

from .. import archive, policy, study, transfer
from . import agreement, breadth, menu, replay, rescue, rescue_archive, retry
from . import simulate as s

pytestmark = pytest.mark.research


def test_all_intermediate_cuts_including_rejected_offs():
    n = 32
    for seed in range(4):
        rng = np.random.default_rng(seed)
        valid = rng.random((n, 3)) < 0.4
        order = rng.random((n, 3)).argsort(1)
        rejected = rng.random(n) < 0.15
        schedule = []
        for i, row in enumerate(order):
            schedule.append((i, None))
            if not rejected[i]:
                schedule.extend((i, j) for j in row)
        old = np.zeros_like(valid)
        for budget, (i, j) in enumerate(schedule, 1):
            if j is not None:
                old[i, j] = True
            got = rescue.collect(valid, order, 3, budget=budget, rejected=rejected)
            assert got.scheduled_starts == i + 1
            np.testing.assert_array_equal(old, got.scheduled)
            assert not got.paid[rejected].any()
            assert got.starts + got.paid.sum() == budget
            assert (old & ~got.paid).sum() == got.redirected
            before = (valid & old).any(1)
            after = (valid & got.paid).any(1)
            assert not (before & ~after).any()
            if before.sum() >= policy.COUNT:
                np.testing.assert_array_equal(got.paid, old)


def test_masks_change_only_incomplete_requests_and_never_depend_on_skipped_values():
    for seed in range(12):
        order = retry.schedule(32, seed)
        rng = np.random.default_rng(seed)
        for baseline, n, width in (("balanced", 24, 3), ("agreement", 32, 2)):
            original = np.zeros((32, 6), dtype=bool)
            original[np.arange(n)[:, None], order[:n, :width]] = True
            potential = np.zeros_like(original)
            potential[np.arange(32)[:, None], order[:, :2]] = True
            potential[np.arange(24), order[:24, 2]] = True
            for fraction in (0.0, 0.1, 0.25, 0.32, 0.4, 0.6, 1.0):
                valid = rng.random(original.shape) < fraction
                mask = rescue.purchase(valid, order, baseline)
                assert len(mask) + mask.sum() == 96
                assert not (mask & ~potential[: len(mask)]).any()
                hidden = np.logical_not(valid)
                hidden[: len(mask)][mask] = valid[: len(mask)][mask]
                np.testing.assert_array_equal(
                    mask, rescue.purchase(hidden, order, baseline)
                )
                before = (valid & original).any(1).sum()
                after = (valid[: len(mask)] & mask).any(1).sum()
                assert after >= before
                if before >= policy.COUNT:
                    np.testing.assert_array_equal(mask, original[:n])


def test_both_plans_rescue_exactly_one():
    order = retry.schedule(32, 51)
    valid = np.zeros((32, 6), dtype=bool)
    valid[np.arange(15), order[:15, 0]] = True
    valid[24, order[24, 1]] = True
    first = rescue.purchase(valid, order, "balanced")
    assert len(first) == 25 and first[24, order[24, 1]]
    valid[24] = False
    valid[22, order[22, 2]] = True
    second = rescue.purchase(valid, order, "agreement")
    assert second[22, order[22, 2]]
    assert not second[23, order[23, 2]]


def test_filled_rank_keeps_slot_order_with_both_plans():
    rule = study.locked()[1]
    for seed in range(5):
        t = s.draw("prismatic", "unmasked", seed, 48)
        previous = menu.collect(breadth.prefix(t.menu, 24), "balanced", rule, seed)[0]
        wide = agreement.prepare(t, breadth.locked(), rule).pick(agreement.ranks()[1])
        assert len(previous) == len(wide) == policy.COUNT
        for baseline, ids in (("balanced", previous), ("agreement", wide)):
            got, _ = rescue.select(t, baseline)
            np.testing.assert_array_equal(ids, got)


def test_archive_keeps_original_replay_ids():
    from dataclasses import replace

    from .. import active
    from . import anima

    rows = archive.load()
    a = transfer.ratings("a", rows)
    frames = archive.read(study.DATA / "frames.json")
    for v, table in anima.pools(rows):
        pool, review, rejected, budget = replay.budget(table, frames[v], a)
        order = np.random.default_rng(999).random(pool.valid.shape).argsort(1)
        _, ids, _ = rescue_archive.three(pool, review, budget, rejected, order)
        original, _ = active.collect(
            pool,
            order,
            study.locked()[1],
            replace(active.DEFAULT, limit=3),
            review=review,
            rejected=rejected,
            budget=budget,
        )
        assert ids == original


@pytest.mark.parametrize("limit", [2, 3])
def test_online_callbacks_only_buy_paid_cells(limit):
    for seed in range(16):
        rng = np.random.default_rng(seed)
        attempts = retry.schedule(32, seed)
        valid = rng.random((32, 6)) < 0.1 + 0.035 * seed
        rejected = (rng.random(32) < 0.2) & (limit == 3)
        events = []

        def start(i, log=events, invalid=rejected):
            assert len(log) < 96 and (i, None) not in log
            log.append((i, None))
            return not invalid[i]

        def edit(i, k, log=events, invalid=rejected, bits=valid):
            assert len(log) < 96 and (i, None) in log and not invalid[i]
            assert (i, k) not in log
            log.append((i, k))
            return bits[i, k]

        budget = 96 if limit == 2 else 79
        got = rescue.run(
            attempts, limit, width=6, budget=budget, start=start, edit=edit
        )
        assert len(events) == budget and got.starts == sum(j is None for _, j in events)
        assert {cell for cell in events if cell[1] is not None} == set(
            zip(*np.nonzero(got.paid), strict=True)
        )
        np.testing.assert_array_equal(got.eligible, valid & got.paid)
        assert not got.paid[rejected].any()
        assert sum(got.scheduled.any(1)) <= got.scheduled_starts


def test_fail_explicitly_on_invalid_assumptions():
    order = retry.schedule(32, 1)
    with pytest.raises(ValueError, match="admitted starts"):
        rescue.run(
            order, 2, width=6, budget=96, start=lambda i: False, edit=lambda i, k: True
        )
    with pytest.raises(ValueError, match="validity bit"):
        rescue.run(
            order, 3, width=6, budget=96, start=lambda i: True, edit=lambda i, k: np.nan
        )


@pytest.mark.parametrize(
    "limit,budget", [(3.0, 96), (3, 3.5), (3, 96.0), (3, 129), (3, True)]
)
def test_reject_bad_budgets_before_paying(limit, budget):
    def paid(*_):
        pytest.fail("charged an invalid budget")

    with pytest.raises(ValueError, match="budget"):
        rescue.run(
            retry.schedule(32, 5), limit, width=6, budget=budget, start=paid, edit=paid
        )
