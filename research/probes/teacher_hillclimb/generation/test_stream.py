"""Check charges, hidden rows and subset estimation on actual bought fields."""

import numpy as np
import pytest

from .. import pixels, study
from . import (
    agreement,
    breadth,
    collect,
    consensus,
    middle,
    retry,
    saving,
    simulate,
    stream,
)

pytestmark = pytest.mark.research


@pytest.mark.parametrize("floor", stream.FLOORS)
def test_stop_at_first_valid_prefix(floor):
    calls = []

    def start(i):
        assert i < floor
        calls.append(("off", i))
        return collect.Neutral(i % 4, 0.1, 0, np.ones((32, 1)))

    def edit(i, k):
        assert calls[-1] == ("off", i)
        calls.append((i, k))
        return collect.Edit(0.8, 2, 0.85, 0.95, np.full((32, 3), 0.3))

    request = stream.run(start, edit, seed=82, actions=(2, 5), floor=floor)
    assert request.renders == len(calls) == floor * 2
    assert request.starts == floor and len(request.chosen) == 16
    assert len(request.direction) == 6 and set(request.direction) <= set(request.chosen)
    assert request.bought == tuple((i, 2) for i in range(floor))
    assert not request.limited
    np.testing.assert_allclose(request.common, 0.3, atol=1.0e-5)


def test_rejected_offs_failed_edits_and_duplicate_scenes():
    calls = []

    def start(i):
        calls.append((-1, i))
        return collect.Neutral(
            i % 4, 0.4 if i == 0 else 0.1, 0, np.ones((32, 2)), i != 1
        )

    def edit(i, k):
        assert i >= 2 and (i, k) not in calls
        calls.append((i, k))
        if i >= 18 or k == 2 and i >= 15:
            return None
        return collect.Edit(0.8, 2, 0.85, 0.95, np.full((32, 3), 0.3))

    for cap, success in [(63, False), (64, False), (65, True), (96, True)]:
        calls.clear()
        r = stream.run(start, edit, seed=0, actions=(2, 5), max_renders=cap, floor=16)
        assert r.starts == 32 and r.renders == len(calls) == min(65, cap)
        assert r.bought[30:] == ((15, 5), (16, 5), (17, 5))[: cap - 62]
        assert (r.common is not None) == success
        assert len({i for i, _ in r.chosen}) == len(r.chosen) == min(16, 13 + cap - 62)


def test_no_call_over_cap_or_with_invalid_floor():
    def never(*args):
        pytest.fail("unexpected purchase")

    for floor, cap in ((14, 96), (16, 31), (17, 64), (32, 97), (24.0, 60)):
        with pytest.raises(ValueError):
            stream.run(never, never, seed=1, floor=floor, max_renders=cap)

    r = stream.run(
        lambda i: collect.Neutral(1, 0.1, 0, np.ones((20, 2)), False),
        never,
        seed=2,
        floor=16,
    )
    assert r.starts == r.renders == 32 and not r.chosen and r.common is None


def test_purchases_at_32_and_scale_use_all_16():
    order = retry.schedule(32, 72)
    rng = np.random.default_rng(44)
    for fraction in (0, 0.1, 0.4, 0.5, 0.8, 1):
        valid = rng.random((32, 6)) < fraction
        mask = stream.buy(
            order, lambda i: True, lambda i, k, valid=valid: valid[i, k], floor=32
        )
        np.testing.assert_array_equal(mask, saving.minimum(valid, order))
    g = np.ones((16, 1, 1))
    w = np.zeros((16, 1, 3))
    w[:6, :, 0] = 0.8
    w[6:, :, 1] = 1
    pos = np.arange(6)
    result, limited = consensus.scaled(g, g @ w, [stream.RULE], direction=pos)
    assert not limited[0]
    np.testing.assert_allclose(result[0, 0], [1 / 1.001, 0, 0])
    w[:6, :, 0] = 0.4
    clipped, limited = consensus.scaled(g, g @ w, [stream.RULE], direction=pos)
    assert limited[0]
    np.testing.assert_allclose(clipped[0, 0], [0.6 / 1.001, 0, 0])
    for bad in ([-1], [16], [1, 1], [], [True], [1.5]):
        with pytest.raises(ValueError, match="direction"):
            consensus.scaled(g, g @ w, [stream.RULE], direction=bad)


@pytest.mark.parametrize("reader", saving.READERS)
def test_pixel_callback_matches_replay_and_ignores_unbought_starts(reader):
    rank = agreement.ranks()[1]
    scoring = study.locked()[1]
    c, e, seed = next(middle.tasks(True))
    t = simulate.draw(e, c, seed, n=breadth.STREAM)
    table = saving.view(t, reader)
    mask = stream.purchase(t, table, 16)
    n = len(mask)
    assert n < 32
    x = {}

    def start(i):
        assert i < n
        x[i] = pixels.drawing(0, table.frame[i], t.indices[i])[1]
        return collect.Neutral(table.frame[i], table.off[i], 0, x[i])

    def edit(i, k):
        assert mask[i, k]
        if not table.valid[i, k]:
            return None
        return collect.Edit(
            table.on[i, k],
            int(2 * table.review[i, k]),
            table.quality[i, k],
            table.matched[i, k],
            x[i] @ t.coef[i, k],
        )

    actual = stream.run(start, edit, seed=seed, floor=16)
    expected = stream.paid_pairs(t, table, mask, scoring)
    ids = expected.pick(rank)
    w, chosen, limited = stream.target(t, ids, expected, rank, "top")
    assert actual.chosen == tuple(divmod(i, 6) for i in ids)
    assert actual.direction == tuple(divmod(i, 6) for i in chosen)
    assert actual.limited == limited and actual.renders == n + mask.sum()
    np.testing.assert_allclose(actual.common, w[0], atol=1.0e-9)
    t.gram[n:] = np.nan
    t.coef[~np.pad(mask, ((0, len(t.coef) - n), (0, 0)))] = np.nan
    pairs = stream.paid_pairs(t, table, mask, scoring)
    np.testing.assert_array_equal(expected.gaps, pairs.gaps)
    np.testing.assert_array_equal(stream.target(t, ids, pairs, rank, "top")[0], w)


def test_screen_uses_both_readers_and_all_cells():
    data = {
        str(f): {
            "targeted": {"working": 320, "by_cell": [32] * 10, "renders": 640 * f},
            "coarse": {"working": 288},
        }
        for f in stream.FLOORS
    }
    assert stream.screen(data) == 16
    data["16"]["targeted"]["by_cell"][0] = 29
    data["20"]["coarse"]["working"] = 287
    data["24"]["targeted"]["working"] = 313
    assert stream.screen(data) == 28
    data["28"]["targeted"]["working"] = data["32"]["targeted"]["working"] = 300
    assert stream.screen(data) is None
