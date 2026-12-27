"""Training unit and constrained field selection invariants."""

import numpy as np
import pytest

from . import band, units

pytestmark = pytest.mark.research


def test_common_units_preserve_least_squares_solution_with_nonzero_residual():
    rng = np.random.default_rng(12042)
    x = rng.normal(size=(16, 64, 7))
    y = rng.normal(scale=0.3, size=(16, 64, 3))

    def fit(a, b):
        return np.linalg.lstsq(a.reshape(-1, 7), b.reshape(-1, 3), rcond=None)[0]

    for target in (0.125, 8.0, 150.0, None):
        a, b, s = units.change_units(x, y, target)
        assert 0.25 <= s <= 4.0
        np.testing.assert_allclose(fit(a, b), fit(x, y), rtol=0, atol=1e-14)
        assert np.linalg.norm(a @ fit(a, b) - b) == pytest.approx(
            s * np.linalg.norm(x @ fit(x, y) - y)
        )
        if target == 8.0:
            assert np.sqrt(np.square(b).sum((1, 2)).mean()) == pytest.approx(8.0)
        if target is None:
            assert s == 1


def test_zero_targets_and_bad_units():
    x = np.ones((16, 3, 2))
    y = np.zeros((16, 3, 3))
    assert units.change_units(x, y, 12)[2] == 1
    for length in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            units.change_units(x, y, length)
    with pytest.raises(ValueError):
        units.change_units(x, y[:4], 12)


def test_geometry_uses_a_supplied_map_only(monkeypatch):
    gram = band.pool()
    ref = band.reference(band.simulate.DATA)
    targets = [units.goal(e) for e in units.EFFECTS]

    def fail(*args):
        raise AssertionError("looked up a desired effect or new source")

    monkeypatch.setattr(units, "goal", fail)
    monkeypatch.setattr(units.pixels, "filters", fail)
    monkeypatch.setattr(units.region, "goal", fail)
    monkeypatch.setattr(units.region, "photos", fail)
    for w in targets:
        ids = band.choose(gram, ref, w)
        assert len(set(ids)) == len(ids) == 16
        x = band.bank(ids)
        np.testing.assert_array_equal(gram[ids], x.transpose(0, 2, 1) @ x)
        length = np.linalg.norm(x @ w, axis=(1, 2))
        assert length.min() >= 10 and length.max() <= 15


def test_keep_nearest_full_rank_maps_and_break_ties_by_index():
    gram = np.repeat(np.eye(13)[None], 20, axis=0)
    gram[1] = 0
    gram[0] *= 2
    ref = gram[[0, 2]]
    w = np.zeros((13, 3))
    assert band.choose(gram, ref, w) == [0, *range(2, 17)]
    w[0, 0] = 14
    assert band.choose(gram, ref, w) == list(range(2, 18))
    w[0, 0] = 8
    assert band.choose(gram, ref, w) == [0, *range(2, 17)]
    with pytest.raises(ValueError):
        band.choose(gram[:16], ref, w)
