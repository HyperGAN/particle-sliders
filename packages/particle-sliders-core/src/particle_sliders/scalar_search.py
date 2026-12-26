"""Adaptive, hillclimb and fixed-grid scalar searches with exact replay."""

import math
from collections.abc import Mapping


def _finite(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _positive(value, name):
    if not _finite(value) or value <= 0:
        raise ValueError(f"Alpha {name} must be finite and positive")


def _reading(value):
    if value is not None and not _finite(value):
        raise ValueError("Alpha objective must be finite or unmeasured")


def select_constant(trials, *, target=None, minimum_score=None):
    """Maximize the measured score, breaking ties toward a lower strength.

    A minimum score filters final results without changing the search path.
    Alternatively, a target chooses the lowest tested strength reaching it.
    Return None when no measurement qualifies.
    """
    if not isinstance(trials, Mapping):
        raise ValueError("Expected a mapping of scalar strengths to scores")
    if target is not None and not _finite(target):
        raise ValueError("Alpha target must be finite")
    if minimum_score is not None:
        if target is not None:
            raise ValueError("Choose either target or minimum_score")
        if not _finite(minimum_score):
            raise ValueError("Alpha minimum_score must be finite")
    measured = []
    for alpha, value in trials.items():
        _positive(alpha, "strength")
        _reading(value)
        if value is not None and (minimum_score is None or value >= minimum_score):
            measured.append(alpha)
    if target is not None:
        return min((a for a in measured if trials[a] >= target), default=None)
    return max(measured, key=lambda a: (trials[a], -a), default=None)


def search_constant(score, maximum=5.0, tolerance=1 / 32, *, grid=None, hillclimb=False):
    """Search adaptively or measure every distinct grid strength in ascending order.

    Hillclimb mode probes the full range before refining both neighbors of
    the best observed strength. Signed scores guide every step. Use None
    for ineligible trials. The result preserves probe order and scores.
    """
    _positive(maximum, "maximum")
    _positive(tolerance, "tolerance")
    if type(hillclimb) is not bool:
        raise ValueError("hillclimb must be a boolean")
    if hillclimb and grid is not None:
        raise ValueError("hillclimb and grid cannot be combined")
    if not callable(score):
        raise ValueError("Expected a scalar score callback")
    trials = {}

    def probe(alpha):
        if alpha not in trials:
            value = score(alpha)
            _reading(value)
            trials[alpha] = value

    if grid is not None:
        if isinstance(grid, (str, bytes, bytearray, Mapping)):
            raise ValueError("Alpha grid must be an iterable of strengths")
        try:
            points = tuple(grid)
        except TypeError as error:
            raise ValueError("Alpha grid must be an iterable of strengths") from error
        if not points or any(not _finite(a) or not 0 < a <= maximum for a in points):
            raise ValueError("Alpha grid must be nonempty and inside (0, maximum]")
        for alpha in sorted(set(points)):
            probe(alpha)
        return trials

    # The archived two-sided walk visits measured local rivals even when the first step worsens.
    step, anchor = 0.25, min(1.0, maximum)
    probe(anchor)
    # Hillclimb spends the remaining exploratory probes on range coverage.
    for _ in range(2 if hillclimb else 9):
        below = min(maximum, max(tolerance, anchor - step))
        above = min(maximum, anchor + step)
        for a in (below, above):
            probe(a)
        new = select_constant(trials)
        if new is None:
            step *= 1.5
        else:
            step *= 0.5 if new == anchor else 1.5
            anchor = new
        if step < tolerance or len(trials) >= 9:
            break

    if hillclimb:
        # Cover later peaks even if every early probe fails. Above three,
        # double the spacing every three anchors to keep large caps bounded.
        for a in (.25, .5, .75, 1., 1.25, 1.5, 1.75, 2., 2.5, 3.):
            probe(min(a, maximum))
        spacing = 1.
        while 3 * spacing < maximum:
            for a in (4., 5., 6.):
                probe(min(a * spacing, maximum))
            spacing *= 2
    else:
        # Include a weak control and an overdrive probe.
        for a in (0.5, 1.5, 2.0):
            probe(min(a, maximum))

    # Recompute the leader after each pair of closer neighbors.
    while (leader := select_constant(trials)) is not None:
        smaller = [a for a in trials if a < leader]
        larger = [a for a in trials if a > leader]
        fresh = []
        if not smaller and leader > tolerance:
            fresh.append(max(tolerance, leader / 2))
        elif smaller and leader - max(smaller) > tolerance:
            fresh.append(max(smaller) / 2 + leader / 2)
        if not larger and leader < maximum:
            fresh.append(min(maximum, leader * 1.5))
        elif larger and min(larger) - leader > tolerance:
            fresh.append(min(larger) / 2 + leader / 2)
        before = len(trials)
        for a in fresh:
            probe(a)
        # Adjacent representable strengths can be farther apart than tolerance.
        if len(trials) == before:
            break
    return trials


def verify_search(
    record, selection, *, maximum=5.0, tolerance=1 / 32, grid=None,
    target=None, hillclimb=False, minimum_score=None,
):
    """Replay ordered (strength, score) pairs, checking the exact path and selection."""
    if selection is not None:
        _positive(selection, "selection")
    by_alpha = {}
    try:
        for row in record:
            if isinstance(row, (str, bytes, bytearray, Mapping)):
                raise ValueError("Expected ordered scalar trial pairs")
            alpha, value = row
            _positive(alpha, "strength")
            _reading(value)
            if alpha in by_alpha:
                raise ValueError("Duplicate scalar trial")
            by_alpha[alpha] = value
    except TypeError as error:
        raise ValueError("Expected ordered scalar trial pairs") from error
    try:
        replay = search_constant(by_alpha.__getitem__, maximum, tolerance, grid=grid, hillclimb=hillclimb)
    except KeyError as error:
        kind = "adaptive" if grid is None else "grid"
        raise ValueError(f"Missing {kind} scalar trial") from error
    if list(replay.items()) != list(by_alpha.items()):
        raise ValueError("The recorded alpha path differs from the objective")
    expected = select_constant(replay, target=target, minimum_score=minimum_score)
    if expected != selection:
        if target is not None:
            raise ValueError("Reserved alpha differs from the lowest setting meeting the target")
        raise ValueError("Reserved alpha differs from the strongest measured search setting")
    return expected
