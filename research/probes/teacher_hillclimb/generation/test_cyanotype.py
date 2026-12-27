"""Reproduce the 1x output of the frozen filters on RGBA and RGB bytes."""

import numpy as np
import pytest

from . import color, cyanotype, donor_check, donors, simulate

pytestmark = pytest.mark.research


def test_matches_displayed_pixels_and_retains_alpha():
    rgba = np.random.default_rng(631).integers(0, 256, (273, 19, 4), dtype=np.uint8)
    original = rgba.copy()
    for name, w in donor_check.filters(donors.table(simulate.DATA)).items():
        for strength in (0, 0.5, 1, 1.78, 2):
            direct = color.codes(color.edit(rgba[:, :, :3] / 255, w, strength))
            out = cyanotype.apply(rgba, method=name, strength=strength)
            assert out.dtype == np.uint8
            np.testing.assert_array_equal(out[:, :, :3], direct)
            np.testing.assert_array_equal(out[:, :, 3], original[:, :, 3])
            np.testing.assert_array_equal(original, rgba)
            if strength == 0:
                np.testing.assert_array_equal(out, rgba)
    assert np.array_equal(
        cyanotype.apply(rgba), cyanotype.apply(rgba, method="fast_approved")
    )


def test_input_limits():
    a = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="unknown print"):
        cyanotype.apply(a, method="other")
    for strength in (np.nan, -1, 2.01, "one"):
        with pytest.raises(ValueError, match="strength"):
            cyanotype.apply(a, strength=strength)
    for data in (a[:0], a.astype(float), a[:, :, 0], a[:, :, :2]):
        with pytest.raises(ValueError, match="RGB"):
            cyanotype.apply(data)
