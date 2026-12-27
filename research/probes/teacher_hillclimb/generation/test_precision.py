from itertools import product

import numpy as np
import pytest

from . import precision, simulate

pytestmark = pytest.mark.research


def test_convolution_matches_every_small_resample():
    z = np.array([[1, 0, 1], [-1, -1, 0]])
    brute = np.zeros(13)
    for a, b, c, d, e, f in product(range(3), repeat=6):
        v = z[0, [a, b, c]].sum() + z[1, [d, e, f]].sum()
        brute[6 + v] += 1
    check = precision.distribution(z)
    np.testing.assert_allclose(check, brute / 3**6, atol=2.0e-16, rtol=0)
    np.testing.assert_array_equal(check, precision.distribution(z[:, ::-1]))
    with pytest.raises(ValueError, match="paired differences"):
        precision.bounds(z * 0.5)


def test_full_mass_on_a_constant_and_no_order_dependence():
    for k in [-1, 0, 1]:
        assert precision.bounds(np.full((10, 100), k)) == [100 * k, 100 * k]
    a = np.random.default_rng(62).integers(-1, 2, (10, 100))
    assert precision.bounds(a) == precision.bounds(a[::-1, ::-1])
    np.testing.assert_allclose(
        precision.bounds(-a), -np.array(precision.bounds(a)[::-1])
    )


def test_primary_quality_rule_is_unchanged_without_sampling():
    v = precision.evaluate(simulate.DATA, "few")
    assert set(v) == {"game", "direct"}
    y = v["game"]["small/reference"]
    assert y["limits_pp"]["joint"] == [-1.1, 1.5]
    assert y["min_lower_pp"] == -1.3 and y["same_preservation_bound"]
