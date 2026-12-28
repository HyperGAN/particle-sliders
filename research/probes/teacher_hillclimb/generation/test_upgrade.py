from itertools import combinations

import numpy as np
import pytest

from . import upgrade as u

pytestmark = pytest.mark.research


def test_nearest_24_count_net_wins_and_losses_on_the_same_requests():
    library = np.array([[3.0, -1]] * 5 + [[2.0, 1]] * 10 + [[1.0, 0]] * 65)
    # Center 2 has ten exact matches. Take the five earlier equal-distance
    # losses before the later ties.
    assert u.predict(2.0, library) == (5, 5)
    assert u.predict(1.0, library) == (0, 5)
    assert u.predict(None, library) == (0, 5)
    with pytest.raises(ValueError):
        u.predict(np.nan, library)


def test_budget_includes_ties_at_the_cut():
    assert np.array_equal(u.keep(np.arange(320)), np.arange(320) >= 280)
    ties = u.keep(np.ones(320))
    assert ties.sum() == 40 and len(np.unique(ties)) == 2
    np.testing.assert_array_equal(ties, u.keep(np.zeros(320)))
    with pytest.raises(ValueError):
        u.keep(np.arange(321))


def test_exact_uniform_subset_tail_for_signed_outcomes():
    changes = np.array([-1, 0, 1, 1, 0, -1, 0, 1])
    for n in range(len(changes) + 1):
        totals = np.array([sum(s) for s in combinations(changes, n)])
        for t in range(-n - 1, n + 2):
            assert u.random_tail(changes, n, t) == (totals >= t).mean()
    with pytest.raises(ValueError):
        u.random_tail(np.array([0, 2]), 1, 1)


def test_prediction_receipts_and_subset():
    folder = u.simulate.DATA
    rows = list(u.votes.records(folder / u.FILE, u.HEADER))
    keys = [(r[0], r[1], int(r[2])) for r in rows]
    assert keys == list(u.amplitude.tasks())
    assert all(int(r[6]) == 74 and int(r[4]) == 16 and r[3] == u.TEN for r in rows)
    flags = np.array([int(r[-1]) for r in rows])
    np.testing.assert_array_equal(flags, u.keep([int(r[-3]) for r in rows]))
    assert np.where(flags, 96, 74).mean() == 76.75
    assert sum(int(r[-3]) * int(r[-1]) for r in rows) == 342


def test_resampling_same_assignment_can_hide_capacity_loss():
    rows = u.votes.records(u.simulate.DATA / u.FILE, u.HEADER)
    scores = np.array([int(r[-1]) for r in rows])
    picked = u.keep(scores)
    # Only 40 specific requests benefit. The old flags always give zero
    # loss to full even if the resample contains 50 such requests.
    assert np.array_equal(picked, scores)
    d = u.sensitivity(scores, picked, picked)
    assert d["fixed_flags_capacity_interval"] == [30, 50]
    assert d["reassigned_interval_pp"] == [-3.125, 0]
    assert d["fixed_flags_over_capacity"] > 0.4


def test_batched_allocation_matches_independent_permutations():
    r = np.random.default_rng(56).integers(-2, 3, (10, 320))
    assigned = u.slots(r)
    for slot, scores in zip(assigned, r, strict=True):
        reference = list(np.random.default_rng(875000).permutation(320))
        reference.sort(key=lambda i: -scores[i])
        assert slot.tolist() == reference[:40]
