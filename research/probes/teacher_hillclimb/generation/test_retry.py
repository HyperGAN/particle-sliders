"""Check retry allocation independently of the development winner."""

from dataclasses import replace

import numpy as np
import pytest

from .. import study
from ..policy import Pool, scores
from . import menu, retry
from . import simulate as s

pytestmark = pytest.mark.research


def test_even_padded_cells_never_retrieve_an_unpaid_edit():
    class Guard(np.ndarray):
        def __getitem__(self, index):
            assert (np.asarray(index[1]) == 5).all()
            return super().__getitem__(index)

    t = s.draw("prismatic", "null", 12).menu
    on = t.on.view(Guard)
    shop = retry.Budget(replace(t, on=on, valid=np.zeros_like(t.valid)), 2 * len(on))
    shop.buy(np.arange(len(on)), np.full(len(on), 5))
    assert shop.finish(study.locked()[1]).size == 0


@pytest.mark.parametrize("effect", ("cyanotype", "prismatic"))
def test_exactly_three_agrees_with_balanced(effect):
    rule = study.locked()[1]
    for seed in range(12, 17):
        t = s.draw(effect, "scarce", seed)
        prior, actions = menu.collect(t.menu, "balanced", rule, seed)
        ids, seen = retry.collect(t.menu, retry.Plan(cap=3), rule, seed)
        assert seen[np.arange(len(actions))[:, None], actions].all()
        assert seen.sum() == 72
        np.testing.assert_array_equal(prior, ids)


@pytest.mark.parametrize("reward", retry.GRID["reward"])
def test_unseen_readings_do_not_affect_any_decision(reward):
    rule = study.locked()[1]
    m = s.draw("cyanotype", "weak", 4023).menu
    p = retry.Plan(start=1, batch=2, reward=reward)
    ids, mask = retry.collect(m, p, rule, 15)
    assert mask.shape == (24, 6) and mask.sum() == 72
    assert mask.ravel()[ids].all()
    assert len(set(ids // 6)) == len(ids) <= 16
    empty = replace(
        m,
        on=np.where(mask, m.on, np.nan),
        quality=np.where(mask, m.quality, np.nan),
        matched=np.where(mask, m.matched, np.nan),
        review=np.where(mask, m.review, np.nan),
        valid=np.where(mask, m.valid, True),
    )
    ids2, mask2 = retry.collect(empty, p, rule, 15)
    np.testing.assert_array_equal(mask, mask2)
    np.testing.assert_array_equal(ids, ids2)


def test_cost_when_every_candidate_fails_and_illegal_purchases():
    rule = study.locked()[1]
    m = s.draw("prismatic", "unmasked", 444).menu
    m = replace(m, valid=np.zeros_like(m.valid))
    shop = retry.Budget(m)
    with pytest.raises(ValueError):
        shop.buy(np.array([2, 2]), np.array([3, 3]))
    with pytest.raises(ValueError):
        shop.finish(rule)
    for plan in (retry.Plan(start=1, cap=4), retry.Plan(start=2, cap=5)):
        selected, seen = retry.collect(m, plan, rule, 26)
        assert len(selected) == 0 and seen.sum() == 72
        assert seen.sum(1).min() >= plan.start and seen.sum(1).max() <= plan.cap


def test_flat_and_batch_rewards_and_rank():
    rule = study.locked()[1]
    m = s.draw("prismatic", "null", 1226).menu
    inputs = [a[:, :3] for a in (m.on, m.quality, m.matched, m.valid, m.review)]
    r = menu.Readings(*inputs)
    orig = Pool(m.frame, m.off, *inputs[:4])
    for k in range(3):
        flat = menu.Readings(*(a[:, k] for a in inputs))
        for kind in ("gain", "grade", "mixed", "clear"):
            np.testing.assert_array_equal(
                flat.reward(m.off, kind), r.reward(m.off, kind)[:, k]
            )
        np.testing.assert_array_equal(
            retry.rank(flat, m.off, rule), scores(orig, rule, r.review)[:, k]
        )
    with pytest.raises(ValueError):
        retry.rank(flat, m.off, replace(rule, peers=0.25))


def test_every_retry_summary_entry_and_one_per_cell():
    import csv

    from ..archive import read

    with (s.DATA / "retry-test.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert retry.summarize(rows) == read(s.DATA / "retry-test.json")
    with pytest.raises(ValueError):
        retry.summarize(rows[1:])
    for i in range(0, len(rows), s.N * len(retry.ARMS)):
        item = rows[i]
        task = s.draw(item["effect"], item["condition"], int(item["seed"]))
        arms = retry.selections(task, retry.locked(), s.locked(), study.locked()[1])
        for row in rows[i : i + len(retry.ARMS)]:
            ids = arms[row["arm"]]
            assert tuple(int(row[k]) for k in s.METRICS) == s.evaluate(
                task, *s.teachers(task, ids)
            )
