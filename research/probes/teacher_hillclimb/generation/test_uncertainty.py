"""Fix the orientation, historical unit, strength convention and forecast scoring."""

import numpy as np
import pytest

from .. import pixels
from . import uncertainty as u

pytestmark = pytest.mark.research


def test_residual_has_training_units_and_never_uses_unseen_outputs():
    rng = np.random.default_rng(673)
    x = rng.normal(size=(16, 95, 13))
    y = rng.normal(size=(16, 95, 3))
    xt = x.transpose(0, 2, 1)
    model = u.describe(xt @ x, xt @ y, (y * y).sum())
    expected = np.linalg.lstsq(
        np.vstack([x.reshape(-1, 13), np.sqrt(0.001) * np.eye(13)]),
        np.vstack([y.reshape(-1, 3), np.zeros((13, 3))]),
        rcond=None,
    )[0]
    np.testing.assert_allclose(model.weight, expected, atol=1e-12)
    np.testing.assert_allclose(model.scatter, np.linalg.norm(y - x @ expected) / 4)
    np.testing.assert_allclose(
        model.transform.T @ model.transform, (xt @ x).mean(0) + 1e-8 * np.eye(13)
    )
    with pytest.raises(ValueError):
        u.describe(xt @ x, xt @ y, 0)


def test_one_error_per_previous_draw_and_invert_whitening():
    eye = np.eye(13)
    root = 3 * eye
    w = np.ones((13, 3))
    fit = u.Fit(w, root, root @ w, 1.0)
    offsets = np.random.default_rng(991).normal(size=(24, 4, 13, 3))
    spread = np.tile([0, 1, 1, 0.8], (24, 1))
    responses = np.zeros_like(offsets)
    responses[:, 2] = fit.response
    for j, mode in enumerate(("clean", "scatter", "joint")):
        residual = u.errors(fit, (spread, responses, offsets), mode)
        np.testing.assert_allclose(residual, offsets[:, j] / 3)
    with pytest.raises(ValueError):
        u.errors(fit, (spread[:20], responses, offsets), "joint")


def test_probabilities_match_scoring_one_filter_at_a_time():
    t, _, scenes, coef = next(u.stock.panel())
    bank = u.history()
    raw, vec = u.probabilities(t, scenes, coef, bank, u.GRID)
    assert raw == 1
    fit = u.observe(t.gram[scenes], coef)
    np.testing.assert_allclose(fit.weight, pixels.fit(t.gram[scenes], coef))
    goal = pixels.filters(t.effect)[0]
    for i, (k, scale) in enumerate(u.GRID):
        slopes = fit.weight + scale * u.errors(fit, bank[t.effect], k)
        assert vec[i] == np.mean(
            [
                u.s.works(pixels.passing(*pixels.readings(t.test, w, goal)))
                for w in slopes
            ]
        )
    raw, vec = u.probabilities(t, scenes[:-1], coef[:-1], {}, u.GRID)
    assert raw == 0 and not vec.any()


def test_calibration_and_predicting_differences_are_distinct():
    y = np.zeros((2, 10, 8), dtype=int)
    y[0] = 1
    p = {"raw": 1 - y, "frequency": np.full(y.shape, 0.5), "residual": y.copy()}
    perfect = u.check(y, p)
    assert perfect["requests"] == 80 and perfect["game"]["wins"] == 80
    assert perfect["beats_raw"] and perfect["beats_frequency"]
    assert perfect["models"]["residual"]["within_five_points"]
    biased = u.check(y, dict(p, residual=y * 0.8))
    assert (
        biased["beats_raw"] and not biased["models"]["residual"]["within_five_points"]
    )
    assert biased["models"]["residual"]["game_minus_estimate"]["mean_points"] == 20
    with pytest.raises(ValueError):
        u.check(y, dict(p, residual=y + 0.01))


def test_forecast_receipt_and_reliability_bin_boundaries(tmp_path):
    assert u.archive.digest((u.s.DATA / u.FILE).read_bytes()) == u.FROZEN
    with (tmp_path / u.FILE).open("wb") as f:
        f.write((u.s.DATA / u.FILE).read_bytes() + b"\n")
    with pytest.raises(ValueError, match="forecasts changed"):
        u.evaluate(tmp_path)
    bins = u.reliability(
        np.array([0, 0, 1, 1, 0]), np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    )
    assert [item["attempts"] for item in bins] == [1, 1, 1, 2]
    assert bins[-1] == {
        "lower": 0.75,
        "attempts": 2,
        "forecast": 0.875,
        "observed": 0.5,
    }
