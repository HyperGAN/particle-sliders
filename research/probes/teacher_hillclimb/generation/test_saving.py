"""Cheap stopping cannot expose an unpurchased second edit or lose a valid scene."""

from dataclasses import replace

import numpy as np
import pytest

from .. import study
from . import agreement, breadth, retry, saving
from . import simulate as s

pytestmark = pytest.mark.research


def test_eligibility_and_different_first_orders():
    for seed in range(10):
        t = s.draw("prismatic", "scarce", seed, 48)
        order = retry.schedule(32, seed)
        m = saving.view(t, "targeted")
        full = saving.buy(m, order, None)
        _, observed = breadth.collect(t.menu, breadth.locked(), study.locked()[1], seed)
        np.testing.assert_array_equal(observed, full)
        assert (order[:, :2] != np.sort(order[:, :2], axis=1)).any()
        for rule in saving.GRID:
            mask = saving.buy(m, order, rule)
            control = saving.buy(m, order, rule, random_seed=seed)
            assert mask.sum() == control.sum()
            for paid in (mask, control):
                assert paid[np.arange(32), order[:, 0]].all()
                assert not (paid & ~full).any()
                assert paid[m.valid[np.arange(32), order[:, 0]] == 0].sum(1).min() == 2
                assert np.array_equal((paid & m.valid).any(1), (full & m.valid).any(1))


def test_skipped_scores_and_rgb_cannot_influence_rank():
    t = s.draw("cyanotype", "unmasked", 45, 48)
    rule = study.locked()[1]
    rank = agreement.ranks()[1]
    for reader in saving.READERS:
        m = saving.view(t, reader)
        order = retry.schedule(32, t.seed)
        full = saving.buy(m, order, None)
        got = saving.choose(t, m, full, rule, rank)
        old = agreement.prepare(t, breadth.locked(), rule, coarse=reader == "coarse")
        np.testing.assert_array_equal(got, old.pick(rank))
        skip = saving.Rule(0.5, 0.80, 0.6)
        mask = saving.buy(m, order, skip)
        assert 32 < mask.sum() < 64
        attrs = {
            k: np.where(mask, getattr(m, k), np.nan)
            for k in ("on", "quality", "matched", "review")
        }
        hidden = replace(m, valid=m.valid | ~mask, **attrs)
        coef = t.coef.copy()
        coef[:32][~mask] = np.nan
        masked = replace(t, coef=coef)
        np.testing.assert_array_equal(saving.buy(hidden, order, skip), mask)
        np.testing.assert_array_equal(
            saving.choose(t, m, mask, rule, rank),
            saving.choose(masked, hidden, mask, rule, rank),
        )


def test_cost_alone_cannot_pass():
    cost = np.full((10, 100), 86)
    raw = np.zeros_like(cost)
    assert saving.compare(cost, raw)["gate"]
    assert not saving.compare(cost + 1, raw)["gate"]
    raw[5, :6] = -1
    assert not saving.compare(cost, raw)["gate"]
    raw[:, :3] = -1
    assert not saving.compare(cost, raw)["gate"]
