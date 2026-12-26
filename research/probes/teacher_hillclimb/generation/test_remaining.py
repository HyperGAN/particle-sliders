"""Verify cost and simultaneous risk by independent enumeration of random orders."""

from itertools import product
from math import comb

import numpy as np
import pytest

from . import remaining as r

pytestmark = pytest.mark.research


@pytest.mark.parametrize("m,k", [(9, 0), (10, 3), (12, 2), (14, 6)])
def test_every_binary_change_pattern(m, k):
    times, cost, risk = r.boundaries(m, k)
    attempted = [0] * (m + 1)
    failures = [0] * (m + 1)
    for events in product((0, 1), repeat=m):
        total = sum(events)
        changes = 0
        for inspected, value in enumerate(events, 1):
            changes += value
            if inspected >= times[changes]:
                attempted[total] += inspected
                failures[total] += int(total - changes > k)
                break
        else:
            raise AssertionError("no stopping decision")
    for total in range(m + 1):
        assert attempted[total] / comb(m, total) == cost[total]
        assert failures[total] / comb(m, total) == risk[total]
        assert 20 * failures[total] <= comb(m, total)


@pytest.mark.parametrize("n", [160, 320])
def test_forward_counts_at_all_proposed_prices(n):
    for m in range(n // 2, n + 1, n // 8):
        k = n // 20
        times, cost, risk = r.boundaries(m, k)
        # Propagate the counts of surviving paths one observed pair at a time.
        paths = {0: 1}
        counts = [0] * (m + 1)
        missed = [0] * (m + 1)
        spent = [0] * (m + 1)
        for t in range(1, m + 1):
            pending = {}
            for x in range(t + 1):
                u = paths.get(x - 1, 0) + paths.get(x, 0)
                if not u:
                    continue
                if t < times[x]:
                    pending[x] = u
                    continue
                for y in range(m - t + 1):
                    ways = u * comb(m - t, y)
                    counts[x + y] += ways
                    spent[x + y] += ways * t
                    if y > k:
                        missed[x + y] += ways
            paths = pending
            if not paths:
                break
        assert not paths
        for i in range(m + 1):
            assert counts[i] == comb(m, i)
            assert spent[i] / counts[i] == cost[i]
            assert missed[i] / counts[i] == risk[i] <= 0.05


def test_sealed_choices_and_indexed_acquisition():
    source = r.simulate.DATA
    assert (
        r.archive.digest((source / r.FILE).read_bytes())
        == "7347cace8e5f7845572aee52b23c8cc393711c81518204cb4f198a34e1e4176a"
    )
    data = r.plan(source)
    assert r.archive.read(source / r.FILE) == data
    assert [
        data[a]["designs"]["proposed"]["priority"] for a in ("prices", "strength")
    ] == [20, 80]
    calls = []

    def acquire(i):
        assert i not in calls
        calls.append(i)
        return int(i < 20)

    hits = np.zeros((160, 2), dtype=int)
    hits[:20, 0] = 24
    result = r.screen(hits, seed=4437, acquire=acquire)
    assert result["priority"] == 20 and calls[:20] == list(range(20))
    assert result["pairs"] == len(calls) < 80
    assert result["estimate_pp"] == 12.5
    assert result["random_changes"] == 0


def test_invalid_plan_or_counts_do_not_buy_fits():
    def fail(_):
        raise AssertionError("unexpected purchase")

    for item in (
        np.zeros((160, 2)),
        np.full((160, 2), -1),
        np.zeros((160, 1), dtype=int),
    ):
        with pytest.raises(ValueError):
            r.screen(item, seed=99, acquire=fail)
    with pytest.raises(ValueError):
        r.run([0] * 160, 10, fail)
    with pytest.raises(ValueError):
        r.run(list(range(160)), 81, fail)
    with pytest.raises(ValueError):
        r.run(list(range(160)), 0, lambda _: None)
    for size in (160, 320):
        result = r.run(list(range(size)), 0, lambda _: 1)
        assert result["pairs"] == size * 19 // 20 and result["estimate_pp"] == 95


def test_small_price_replay_reports_actual_and_expected_cost(capsys):
    from . import __main__ as quick

    quick.sampling(("prices",))
    report = capsys.readouterr().out
    assert "160 requests" in report and "-1.25" in report
    assert "104.44" in report and "113" in report
    assert "118.34" in report and "99.76" in report
    with pytest.raises(SystemExit):
        quick.main(["--release", "0.20.1", "--sampling"])
