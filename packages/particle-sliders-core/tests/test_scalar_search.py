"""Recorded scalar searches preserve their probe path and measured selection."""

import json
import math

import pytest

from particle_sliders.scalar_search import search_constant, select_constant, verify_search


def test_default_adaptive_walk_matches_archived_probe_order():
    result = search_constant(lambda a: 1 - abs(a - 1.125))
    assert list(result) == [
        1., .75, 1.25, .875, 1.125, .9375, 1.3125, 1.03125, 1.21875,
        .5, 1.5, 2., 1.078125, 1.171875, 1.1015625, 1.1484375,
    ]
    saved = json.loads(json.dumps(list(result.items())))
    assert verify_search(saved, 1.125) == 1.125


def test_grid_measures_all_unique_strengths_and_allows_nonmonotone_thresholds():
    scores = {.125: None, .25: .4, .5: -.2, 1.: .8, 1.5: .8}
    grid = [1.5, 1., .125, .5, .25, .5]
    calls = []

    def measure(a):
        calls.append(a)
        return scores[a]

    result = search_constant(measure, grid=iter(grid))
    assert calls == list(result) == list(scores)
    assert result == scores
    assert select_constant(result) == 1.
    assert select_constant(result, target=.4) == .25
    assert verify_search(result.items(), .25, grid=grid, target=.4) == .25
    assert verify_search(result.items(), None, grid=grid, target=.81) is None
    with pytest.raises(ValueError, match="Reserved alpha"):
        verify_search(result.items(), 1., grid=grid, target=.4)


def test_measured_negative_score_is_distinct_from_missing_or_unattainable():
    assert select_constant({.2: None, .5: -3, 1: -1}) == 1
    assert select_constant({.2: None, .5: -3, 1: -1}, target=-4) == .5
    assert select_constant({.5: -3, 1: -1}, target=0) is None
    unmeasured = search_constant(lambda a: None)
    assert select_constant(unmeasured) is None
    assert verify_search(unmeasured.items(), None) is None


@pytest.mark.parametrize(("maximum", "tolerance"), [(.8, .05), (.01, 1 / 32), (.5, 1.)])
def test_small_maximum_bounds_every_probe_including_initial_anchor(maximum, tolerance):
    visited = []

    def measure(a):
        visited.append(a)
        return a

    result = search_constant(measure, maximum, tolerance)
    assert visited[0] == maximum
    assert visited == list(result)
    assert all(0 < a <= maximum for a in visited)
    assert verify_search(result.items(), maximum, maximum=maximum, tolerance=tolerance) == maximum


def test_refinement_stops_when_no_representable_midpoint_remains():
    result = search_constant(lambda a: -abs(a - 1.), tolerance=math.ulp(0.))
    assert select_constant(result) == 1.
    assert math.nextafter(1., 0.) in result and math.nextafter(1., 2.) in result


def test_replay_never_rounds_a_score_strength_or_target():
    low, high = 1., math.nextafter(1., 2.)
    base = 2**53
    trials = search_constant({low: base, high: base + 1}.__getitem__, grid=[low, high])
    assert verify_search(trials.items(), high, grid=[low, high], target=base + 1) == high
    with pytest.raises(ValueError, match="Reserved alpha"):
        verify_search(trials.items(), low, grid=[low, high])
    with pytest.raises(ValueError, match="Missing"):
        verify_search(trials.items(), high, grid=[low, math.nextafter(high, 2.)])


@pytest.mark.parametrize("grid", [
    [], [0], [-1], [1, 5.01], [1, True], [math.inf], [math.nan], [None], "1", b"\x01", 1,
])
def test_entire_grid_is_validated_before_the_first_callback(grid):
    with pytest.raises(ValueError, match="grid"):
        search_constant(lambda _: pytest.fail("Invalid grid reached callback"), grid=grid)


@pytest.mark.parametrize("bad", [True, False, "1", math.inf, -math.inf, math.nan, 10**400])
def test_invalid_numbers_cannot_be_scores_bounds_strengths_or_targets(bad):
    for kw in (dict(maximum=bad), dict(tolerance=bad)):
        with pytest.raises(ValueError):
            search_constant(lambda _: 1, **kw)
    with pytest.raises(ValueError):
        search_constant(lambda _: bad)
    for mapping in ({bad: .3}, {1.: bad}):
        with pytest.raises(ValueError):
            select_constant(mapping)
    with pytest.raises(ValueError):
        select_constant({1.: 1.}, target=bad)
    with pytest.raises(ValueError):
        verify_search([(bad, 1.)], 1., grid=[1.])
    with pytest.raises(ValueError):
        verify_search([(1., 1.)], bad, grid=[1.])


@pytest.mark.parametrize("bad", [0, -1, None])
def test_bounds_must_be_strictly_positive_even_for_a_grid(bad):
    with pytest.raises(ValueError):
        search_constant(lambda _: 1, maximum=bad)
    with pytest.raises(ValueError):
        search_constant(lambda _: 1, tolerance=bad, grid=[1.])


@pytest.mark.parametrize("record", [
    [(1., .3)], [(2., .4), (1., .3)], [(1., .3), (2., .4), (3., 0.)],
    [(1., .3), (2., .4), (2., .4)], [(1., .3), (2., True)], [(1., .3), (2.,)],
    [b"\x01\x01", (2., .4)], None,
])
def test_replay_rejects_missing_reordered_extra_duplicate_or_malformed_trials(record):
    with pytest.raises(ValueError):
        verify_search(record, 2., grid=[1., 2.])


CLIMB = dict(maximum=3., tolerance=1 / 128, hillclimb=True)
ANCHORS = (.25, .5, .75, 1., 1.25, 1.5, 1.75, 2., 2.5, 3.)


@pytest.mark.parametrize("early_failure", [False, True])
def test_hillclimb_finds_later_peak_and_closes_both_sides(early_failure):
    calls = []

    def score(a):
        calls.append(a)
        if a < 2:
            return None if early_failure else .4 - a
        return 1 - abs(a - 2.6875)

    trials = search_constant(score, **CLIMB)
    assert calls[:3] == [1., .75, 1.25]
    assert calls == list(trials) and set(ANCHORS) <= set(calls)
    assert 18 <= len(calls) <= 24
    best = select_constant(trials, minimum_score=0.)
    assert best == 2.6875
    assert best - CLIMB["tolerance"] in trials and best + CLIMB["tolerance"] in trials
    saved = json.loads(json.dumps(list(trials.items())))
    assert verify_search(saved, best, minimum_score=0., **CLIMB) == best
    with pytest.raises(ValueError):
        verify_search(saved, best, maximum=3., tolerance=1 / 128)
    with pytest.raises(ValueError):
        verify_search(saved[:-1], best, **CLIMB)


def test_negative_feedback_reaches_a_single_qualifying_zero():
    peak = 1.796875
    trials = search_constant(lambda a: -abs(a - peak), **CLIMB)
    assert all(trials[a] < 0 for a in ANCHORS)
    assert select_constant(trials, minimum_score=0.) == peak
    assert verify_search(trials.items(), peak, minimum_score=0., **CLIMB) == peak
    floor = math.nextafter(0., 1.)
    assert verify_search(trials.items(), None, minimum_score=floor, **CLIMB) is None
    with pytest.raises(ValueError, match="Reserved alpha"):
        verify_search(trials.items(), peak, minimum_score=floor, **CLIMB)


def test_minimum_score_accepts_the_best_qualifier_where_target_uses_first():
    scores = {.25: None, .5: 0., .75: .8, 1.: .8}
    assert select_constant(scores, minimum_score=0.) == .75
    assert select_constant(scores, target=0.) == .5
    assert select_constant({.25: -.2, .5: -.1}, minimum_score=0.) is None
    missing = search_constant(lambda _: None, **CLIMB)
    assert set(ANCHORS) <= set(missing)
    assert verify_search(missing.items(), None, minimum_score=0., **CLIMB) is None


@pytest.mark.parametrize("maximum", [.001, .125, .73, 2.9, 3., 3.125, 5., 11.5])
def test_hillclimb_handles_caps_and_rising_edges(maximum):
    params = dict(CLIMB, maximum=maximum)
    trials = search_constant(lambda a: a, **params)
    assert {min(maximum, a) for a in ANCHORS} <= trials.keys()
    assert max(trials) == maximum and min(trials) > 0
    if maximum > params["tolerance"]:
        assert maximum - max(a for a in trials if a < maximum) <= params["tolerance"]
    assert verify_search(trials.items(), maximum, **params) == maximum


@pytest.mark.parametrize("options", [
    {"hillclimb": 1}, {"hillclimb": None}, {"hillclimb": "yes"},
    {"hillclimb": True, "grid": [1.]},
])
def test_invalid_search_modes_do_not_probe(options):
    with pytest.raises(ValueError, match="hillclimb"):
        search_constant(lambda _: pytest.fail("Invalid mode reached callback"), **options)
    with pytest.raises(ValueError, match="hillclimb"):
        verify_search([(1., .3)], 1., **options)


@pytest.mark.parametrize("options", [
    {"minimum_score": x} for x in (True, False, "0", math.inf, math.nan, 10**400)
] + [{"target": 0., "minimum_score": 0.}])
def test_invalid_selection_policy_is_rejected_on_selection_and_replay(options):
    with pytest.raises(ValueError, match="minimum_score"):
        select_constant({1.: 0.}, **options)
    with pytest.raises(ValueError, match="minimum_score"):
        verify_search([(1., 0.)], 1., grid=[1.], **options)
