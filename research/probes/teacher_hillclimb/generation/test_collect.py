"""Exercise the public collector with actual rendered differences, including failures."""

import numpy as np
import pytest

from .. import pixels, study
from . import agreement, breadth, collect, consensus, middle, saving
from . import simulate as s

pytestmark = pytest.mark.research


@pytest.mark.parametrize("reader", saving.READERS)
@pytest.mark.parametrize("plan", ("full", "minimum", "middle"))
@pytest.mark.parametrize("upper", (False, True))
def test_online_matches_exhaustive_replay(plan, reader, upper):
    c, e, seed = next(middle.tasks(True))
    task = s.draw(e, c, seed, n=breadth.STREAM)
    scoring, rank = study.locked()[1], agreement.ranks()[1]
    table, full, second = middle.setup(task, reader, scoring, rank)
    valid = table.valid
    starts, calls = {}, []

    def start(i):
        assert i not in starts
        x = pixels.drawing(0, table.frame[i], task.indices[i])[1]
        starts[i] = x
        return collect.Neutral(table.frame[i], table.off[i], 0, x)

    def attempt(i, k):
        assert (i, k) not in calls and i in starts
        calls.append((i, k))
        if not valid[i, k]:
            return None
        return collect.Edit(
            table.on[i, k],
            int(2 * table.review[i, k]),
            table.quality[i, k],
            table.matched[i, k],
            starts[i] @ task.coef[i, k],
        )

    result = collect.run(start, attempt, seed=seed, plan=plan, upper_quartile=upper)
    mask = {
        "full": full,
        "minimum": second.initial,
        "middle": second.pay(middle.locked()[0]),
    }[plan]
    expected = saving.choose(task, table, mask, scoring, rank)
    assert result.bought == tuple(calls)
    assert result.renders == 32 + len(calls) == 32 + mask.sum()
    assert set(result.bought) == set(zip(*np.nonzero(mask), strict=True))
    assert result.chosen == tuple(divmod(int(i), 6) for i in expected)
    scenes, coef = s.teachers(task, expected)
    rule = consensus.Rule(0, 0.75, 1) if upper else consensus.locked()
    w = consensus.targets(task.gram[scenes], coef, rule)[1]
    np.testing.assert_allclose(result.common, w, atol=1e-9, rtol=1e-9)


def test_rejected_costs_retained_and_no_estimate_for_short_pool():
    def start(i):
        return collect.Neutral(i % 4, 0.1, 0, np.ones((10, 2)))

    def edit(i, k):
        return collect.Edit(0.7, 2, 0.9, 0.9, np.ones((10, 3))) if i < 12 else None

    run = collect.run(start, edit, seed=320)
    assert len(run.chosen) == 12 and run.common is None
    assert run.renders == 84
    none = collect.run(start, lambda i, k: None, seed=0)
    assert not none.chosen and none.common is None
    assert none.renders == 96


def test_stops_on_malformed_callbacks():
    x = np.ones((10, 2))

    def base(i):
        return collect.Neutral(i % 4, 0.1, 0, x)

    def wrong(i, k):
        return collect.Edit(0.7, 2, 0.9, 0.9, np.ones((9, 3)))

    with pytest.raises(ValueError, match="accepted"):
        collect.run(base, wrong, seed=0)

    def poor(i, k):
        return collect.Edit(0.7, 2, 0.49, 0.9, np.ones((10, 3)))

    with pytest.raises(ValueError, match="accepted"):
        collect.run(base, poor, seed=0)
    with pytest.raises(ValueError, match="neutral"):
        collect.run(lambda i: collect.Neutral(i, np.nan, 0, x), wrong, seed=1)
    with pytest.raises(ValueError, match="price"):
        collect.run(base, wrong, seed=1, plan="unbounded")


def test_unsigned_rgb_differences_cannot_be_silently_used():
    grid = np.ones((256, 2))

    def start(i):
        return collect.Neutral(i % 4, 0.15, np.uint8(1), grid)

    def edit(i, k):
        return collect.Edit(
            0.7, np.uint8(0), 0.9, 0.9, np.zeros((256, 3), dtype=np.uint8)
        )

    with pytest.raises(ValueError, match="signed RGB"):
        collect.run(start, edit, seed=1)


def test_constant_pixel_count_before_buying_any_edits():
    def start(i):
        return collect.Neutral(0, 0.1, 0, np.ones((i + 1, 1)))

    with pytest.raises(ValueError, match="neutral"):
        collect.run(start, lambda *_: pytest.fail("unnecessary edit"), seed=9)


def test_redundant_features_at_large_pixel_counts():
    gram = np.full((16, 2, 2), 256.0**2)
    change = np.array([0.5, 0.2, -0.4])
    cross = np.ones((16, 2, 1)) * change * 256.0**2
    gaps = agreement.gaps(gram, np.arange(16), cross, np.ones(16, dtype=bool))
    np.testing.assert_allclose(gaps, 0, atol=1e-9)


@pytest.mark.parametrize("available,expected", [(5, 15), (6, 16), (16, 16)])
def test_optional_hard_cap_can_stop_short_of_the_sixteenth_teacher(available, expected):
    calls = []

    def start(i):
        calls.append((i, None))
        return collect.Neutral(i % 4, 0.1, 0, np.ones((16, 1)))

    def edit(i, k):
        first = (i, k) not in calls and not any(
            a == i and b is not None for a, b in calls
        )
        calls.append((i, k))
        if first and i >= available:
            return None
        return collect.Edit(0.9, 2, 0.95, 0.92, np.ones((16, 3)) * 0.2)

    with pytest.raises(ValueError, match="max_renders"):
        collect.run(start, edit, seed=12, max_renders=73)
    assert not calls
    capped = collect.run(start, edit, seed=12, max_renders=74)
    assert len(calls) == capped.renders == 74
    assert len(capped.chosen) == expected
    assert (capped.common is None) == (expected < 16)
    calls.clear()
    original = collect.run(start, edit, seed=12)
    assert original.bought[:42] == capped.bought
    assert len(original.chosen) == 16
    assert original.renders == max(74, 64 + 16 - available)
    if expected == 16:
        assert original.chosen == capped.chosen
        np.testing.assert_array_equal(capped.common, original.common)
    calls.clear()
    first = collect.run(start, edit, seed=12, plan="minimum", max_renders=64)
    assert len(calls) == first.renders == 64
    assert len(first.chosen) == available


@pytest.mark.parametrize("admitted", [0, 7, 16, 21, 28, 32])
@pytest.mark.parametrize("plan", ["minimum", "middle", "full"])
def test_paid_menu_skips_impossible_offs_and_reinvests_only_at_middle_price(
    admitted, plan
):
    calls = []
    features = np.arange(12.0).reshape(4, 3)

    def start(i):
        return collect.Neutral(
            i % 4,
            0.1 if i < admitted or i % 2 else 0.36,
            0,
            features,
            admitted=i < admitted or i % 2 == 0,
        )

    def edit(i, k):
        assert i < admitted and (i, k) not in calls and k in (2, 5)
        calls.append((i, k))
        return collect.Edit(0.9, 2, 0.9, 0.9, 0.01 * features)

    result = collect.run(
        start,
        edit,
        seed=981,
        plan=plan,
        actions=(2, 5),
        max_renders=96 if plan == "full" else 74,
    )
    count = {
        "minimum": admitted,
        "middle": min(42, 2 * admitted),
        "full": 2 * admitted,
    }[plan]
    assert result.renders == 32 + count
    assert result.bought == tuple(calls)
    assert calls[:admitted] == [(i, 2) for i in range(admitted)]
    assert len(result.chosen) == min(16, admitted)
    assert all(k == 2 for _, k in result.chosen)
    assert (result.common is None) == (admitted < 16)


def test_ten_retries_reassigns_cancelled_attempts_to_incomplete_set():
    def start(i):
        return collect.Neutral(i % 4, 0.5 if i < 6 else 0.1, 0, np.ones((4, 1)))

    def edit(i, k):
        assert i >= 6
        if k == 2:
            return None
        return collect.Edit(0.8, 2, 0.95, 0.9, np.ones((4, 3)))

    discounted = collect.run(start, edit, seed=7, max_renders=74, actions=(2, 5))
    assert discounted.renders == 74 and len(discounted.chosen) == 16
    assert discounted.bought[26:] == tuple((i, 5) for i in range(6, 22))
    for actions in [(2, 2), (-1, 2), (5, 6), ("2", 5), [2, 5]]:
        with pytest.raises(ValueError, match="distinct action"):
            collect.run(
                lambda _: pytest.fail("paid for malformed input"),
                edit,
                seed=7,
                actions=actions,
            )


def test_readiness_separates_review_from_repeated_and_failed_purchases():
    def start(i):
        return collect.Neutral(i % 4, 0.1, 0, np.ones((10, 1)))

    def render(i, k):
        if i >= 18:
            return None
        return collect.Edit(0.8, 2, 0.7, 0.8, np.full((10, 3), 0.1))

    result = collect.run(start, render, seed=4, plan="full")
    assert len(result.eligible) == 36 and len(result.chosen) == 16
    assert result.readiness() == {
        "renders": 96,
        "eligible_scenes": 18,
        "unreviewed_scenes": 18,
        "confirmed_scenes": 0,
        "failed_scenes": 0,
        "inconclusive_scenes": 0,
        "possible_scenes": 18,
        "chosen": 16,
        "confirmed_chosen": 0,
        "action": "review",
    }
    reviews = {key: True for key in result.chosen}
    assert result.readiness(reviews)["action"] == "confirmed"
    failed = {key: key[0] < 3 for key in result.eligible}
    report = result.readiness(failed)
    assert report["confirmed_scenes"] == 3 and report["failed_scenes"] == 15
    assert report["possible_scenes"] == 3 and report["action"] == "collect"
    replacements = {key: key not in result.chosen for key in result.eligible}
    assert result.readiness(replacements)["action"] == "reselect"
    assert result.readiness(replacements)["confirmed_chosen"] == 0
    with pytest.raises(ValueError):
        result.readiness({(18, 0): True})
    with pytest.raises(ValueError):
        result.readiness({result.chosen[0]: -1})


def test_one_scene_counts_once_with_partial_reviews():
    result = collect.Collection(
        ((0, 1), (0, 3), (1, 2)), ((0, 1), (1, 2)), None, ((0, 1), (0, 3), (1, 2))
    )
    review = {(0, 1): None, (1, 2): None}
    report = result.readiness(review)
    assert report["unreviewed_scenes"] == report["inconclusive_scenes"] == 1
    assert report["action"] == "collect"
    review[0, 3] = np.bool_(True)
    report = result.readiness(review)
    assert report["confirmed_scenes"] == 1 and report["confirmed_chosen"] == 0
    assert report["unreviewed_scenes"] == 0 and report["inconclusive_scenes"] == 1
