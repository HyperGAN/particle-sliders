"""Rounding, comparison boundaries and the two independent test banks."""

import numpy as np
import pytest

from .. import pixels
from . import display_check as d
from . import region, units

pytestmark = pytest.mark.research


def test_inclusive_limits_and_zero_signal_after_rounding():
    y = np.array(
        [
            [15, 0, 0],
            [14, 0, 0],
            [25, 0, 0],
            [26, 0, 0],
            [20, 3, 0],
            [20, 3, 1],
            [0, 0, 0],
        ],
        dtype=float,
    )[:, None]
    goal = np.zeros_like(y)
    goal[:-1, 0, 0] = 20
    flags = [True, False, True, False, True, False, False]
    np.testing.assert_array_equal(d.scenes(y, goal), flags)
    # Check integer products larger than 2**53.
    np.testing.assert_array_equal(
        d.scenes(np.repeat(12 * y, 4096, axis=1), np.repeat(12 * goal, 4096, axis=1)),
        flags,
    )


def test_quantize_pixels_before_subtraction():
    field = np.zeros((1, 4, 13))
    field[0, :, 1] = np.array([0.5, 1.5, 253.5, 254.5]) / 255
    field[0, :, 0] = 1
    board = d.Display(field)
    w = np.zeros((13, 3))
    w[0] = [1.0, -1.0, 0.5 / 255]
    expected = np.array([[[255, 0, 1], [253, -2, 0], [1, -254, 0], [1, -254, 1]]])
    np.testing.assert_array_equal(board.difference(w), expected)
    np.testing.assert_array_equal(board.difference(w * 0), np.zeros_like(expected))


def test_displayed_exact_maps_pass_and_the_competing_location_does_not():
    for e in ("prismatic", "rim"):
        seed = 1210000 if e == "prismatic" else 1232000
        x = d.drawings(seed, e)
        if e == "rim":
            np.testing.assert_array_equal(
                x.transpose(0, 2, 1) @ x, region.drawings(seed)
            )
        panel = d.Display(x)
        w = units.goal(e)
        gray = x[..., 1:2]
        target = np.rint(255 * np.clip(gray + x @ w, 0, 1)) - np.rint(255 * gray)
        np.testing.assert_array_equal(panel.difference(w), target)
        assert panel.check(e, w) == [1, 0]
        other = "cyanotype" if e == "prismatic" else region.other(e)
        assert panel.check(e, units.goal(other)) == [0, 1]
        assert d.score((panel, panel), e, None) == [0, 0, 0, 0]
        if e == "prismatic":
            assert panel.check(e, pixels.filters(e)[2]) == [0, 0]
