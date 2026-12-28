"""Check the two-look confidence calculation independently of any full training run."""

from collections import Counter
from itertools import combinations
from math import comb

import numpy as np
import pytest

from .. import archive
from . import stopping as s

pytestmark = pytest.mark.research


@pytest.mark.parametrize("size,n", [(8, 2), (10, 6), (12, 4), (7, 7)])
def test_enumerate_every_sample_and_population(size, n):
    # Construct the full population as a list. Directly enumerate subsets,
    # including every tied probability in the exact test.
    allowed = {counts: [] for counts in s.counts(n)}
    for w, l, t in s.counts(size):
        votes = [1] * w + [-1] * l + [0] * t
        frequencies = Counter(
            (row.count(1), row.count(-1), row.count(0))
            for row in combinations(votes, n)
        )
        missed = 0
        for observed, ways in frequencies.items():
            tail = sum(count for count in frequencies.values() if count <= ways)
            if 40 * tail > comb(size, n):
                allowed[observed].append(w - l)
            a, b = s.limits(size, *observed)
            if not a <= w - l <= b:
                missed += ways
        assert missed * 40 <= comb(size, n)
    for observed, nets in allowed.items():
        assert s.limits(size, *observed) == (min(nets), max(nets))


def test_zero_changes_still_leave_sampling_error_and_unseen_fits():
    stage = np.repeat([0, 1, 2, 3], [60, 20, 40, 40])
    calls = []

    def read(i):
        assert i < 120 and i not in calls
        calls.append(i)
        return int(i < 8)

    audit = s.audit(np.zeros(160, dtype=int), stage, read)
    half, three_quarters = audit["looks"]
    assert not half["stop"] and half["interval_pp"] == [-5, 15]
    assert three_quarters["stop"] and three_quarters["interval_pp"] == [3.125, 6.875]
    assert three_quarters["estimate_pp"] == 5
    assert len(calls) == audit["pairs"] == 120 and audit["saved"] == 40


def test_discordant_pairs_require_the_full_population():
    stage = np.repeat([0, 1, 2, 3], [60, 20, 40, 40])
    forecast = np.arange(160) % 7 - 4
    calls = []

    def read(i):
        calls.append(i)
        return 1 if i % 2 else -1

    audit = s.audit(forecast, stage, read)
    assert len(calls) == len(set(calls)) == 160
    a, b, c = audit["looks"]
    assert not a["stop"] and not b["stop"] and c["stop"]
    assert c["estimate_pp"] == 0 and c["interval_pp"] == [0, 0]


def test_sealed_plan_matches_original_half_sample():
    raw, panels = s.plan(s.simulate.DATA)
    assert (
        archive.digest(raw)
        == "3575f94c06d77433509d044db36e32e752870034f79aac94002a0fbc66adfea9"
    )
    assert raw == (s.simulate.DATA / s.FILE).read_bytes()
    assert np.array_equal(np.bincount(panels["strength"][1]), [120, 40, 80, 80])
    result = s.evaluate(s.simulate.DATA, "prices")
    old = archive.read(s.simulate.DATA / "sample.json")
    assert result["looks"][0]["estimate_pp"] == pytest.approx(
        old["designs"]["proposed"]["estimate_pp"]
    )
    assert result["full_pp"] == old["full_pp"] and result["useful_stop"]


def test_bad_plan_never_touches_a_fit():
    f, stage = s.plan(s.simulate.DATA)[1]["prices"]

    def fail(i):
        raise AssertionError("unexpected purchase")

    with pytest.raises(ValueError):
        s.audit(f, stage[::-1] * 2, fail)
    with pytest.raises(ValueError):
        s.audit(f + 100, stage, fail)
    with pytest.raises(ValueError):
        s.audit(f, stage, lambda i: None)
    with pytest.raises(ValueError):
        s.limits(9, 1, 0, 9)


@pytest.mark.parametrize("size", [160, 320])
def test_half_panel_cannot_certify_five_points(size):
    """Find two retained populations over ten points apart for EVERY first sample."""
    n = size // 8
    pool = 5 * n
    gap = size // 10 + 1

    def witnesses(wins, losses, ties):
        keep = s.retention(pool, wins, losses, ties)

        def possible(net):
            low = max(wins, losses + net)
            high = (pool + net - ties) // 2
            # Start near the observed proportion of discordant cases.
            order = sorted(
                range(low, high + 1),
                key=lambda w: abs(2 * w - net - 5 * (wins + losses)),
            )
            return any(keep(w, w - net, pool - 2 * w + net) for w in order)

        center = 5 * (wins - losses)
        offsets = sorted(range(gap + 1), key=lambda i: abs(gap - 2 * i))
        return any(possible(center - i) and possible(center - i + gap) for i in offsets)

    for observed in s.counts(n):
        assert witnesses(*observed), observed
