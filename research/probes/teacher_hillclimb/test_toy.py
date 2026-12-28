"""Gate toy feasibility, selector blindness, hard gates and sample accounting."""

from dataclasses import replace

import numpy as np
import pytest

from .policy import COUNT, Pool, Rule, choose, evidence, random_valid, scores
from .study import climb, sanity, seeds
from .toy import (
    DEVELOPMENT,
    calibrate,
    evaluate,
    fit,
    make,
    measure,
    render,
    run,
    works,
)

pytestmark = pytest.mark.research


def test_clean_ceiling_and_controls():
    tasks = {f.name: [make(f, s) for s in range(20, 25)] for f in DEVELOPMENT}
    assert sanity(tasks) == {f.name: 5 for f in DEVELOPMENT}
    for t in tasks["plain"]:
        p = t.test
        assert measure(p, p.goal)[0].all()
        for bad in (
            np.zeros_like(p.goal),
            p.goal * 1.5,
            np.ones_like(p.goal),
            np.roll(p.goal, 1, axis=1),
        ):
            assert not measure(p, bad)[0].any()
        w = fit(t.clean.x, t.clean.goal, seed=t.seed)
        assert render(p, w, 0).tobytes() == p.neutral.tobytes()
        assert evaluate(p, w, 1).scenes == 64
        assert not evaluate(p, w * 2, 1).working
        assert calibrate(t.calibration, 0.8 * w) == 1.25


def test_damaged_or_missing_group_fails():
    assert not works(
        np.arange(64) >= 9
    )  # 55/64 passes but only 7/16 in the first group
    assert works(np.arange(64) >= 8)
    assert not works(np.tile(np.arange(16) >= 4, 4))


def test_score_access_and_distinct_scenes():
    t = make(DEVELOPMENT[1], 104)
    p = t.pool
    ids = choose(p)
    assert len(ids) == len(set(np.array(ids) // 3)) == COUNT
    assert np.array_equal(scores(p, Rule())[p.valid], p.case[p.valid])
    with pytest.raises(ValueError):
        choose(p, Rule(review=1.0))
    with pytest.raises(ValueError):
        t.training(ids[:-1] + ids[:1])
    assert not run(t, ids[:-1]).working
    # Permuting unobserved candidate responses or test cases cannot change selection.
    changed = replace(t, responses=t.responses[::-1], test=t.clean)
    assert choose(changed.pool) == ids
    assert len(p.frame) <= 64
    assert np.all(p.valid.ravel()[t.sequential])


def test_order_ties_rejections_and_declining_coverage():
    on = np.full((4, 3), 0.9)
    valid = np.array([[0, 1, 1], [1, 1, 1], [0, 0, 0], [1, 1, 0]], dtype=bool)
    p = Pool(np.array([0, 0, 0, 1]), np.zeros(4), on, on, on, valid)
    assert choose(p) == [1, 3, 9]
    assert choose(p, Rule(coverage=1.0)) == [1, 9, 3]
    p = replace(p, valid=np.zeros_like(valid))
    assert not choose(p)
    assert not random_valid(p, np.random.default_rng(5))
    with pytest.raises(ValueError):
        replace(p, on=on * np.nan)
    with pytest.raises(ValueError):
        replace(p, off=np.ones(4), valid=valid)


def test_review_does_not_reward_unknowns():
    assert evidence(np.uint8(1), np.uint8(0)) == -0.5
    assert evidence(np.uint8([2, 1]), np.uint8([0, 2])).tolist() == [-1.0, 0.5]
    assert evidence([0, 2, 0, 1, -1], [2, 1, -1, 2, 2]).tolist() == [
        1.0,
        -0.5,
        0.0,
        0.5,
        0.0,
    ]
    with pytest.raises(ValueError):
        evidence(0, 3)


def test_search_makes_local_moves_and_reserves_new_requests():
    assert not set(seeds(0, "dev")) & set(seeds(0, "test"))
    assert set(seeds(0, "stock")) < set(seeds(0, "test"))
    assert climb(lambda r: (1, 1), with_review=True) == [Rule()]

    def reward(rule):
        return rule.review + rule.coverage, rule.peers

    assert climb(reward, with_review=False)[-1] == Rule(coverage=4.0, peers=1.0)
    assert climb(reward, with_review=True)[-1].review == 4.0
