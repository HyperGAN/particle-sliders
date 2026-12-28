"""Check the gray correction without the photo cache or the game."""

import numpy as np
import pytest

from . import ramp, ramp_readout, simulate, swatches

pytestmark = pytest.mark.research


def test_ramp_uses_residuals_and_never_extrapolates_beyond_fifteen_percent():
    w = swatches.curve("1256AB", "FEFEFE")
    colors = ramp.gray(w)
    assert colors.shape == (17, 3)
    np.testing.assert_allclose(colors[0], np.array([18, 86, 171]) / 255)
    np.testing.assert_allclose(colors[-1], -1 / 255)
    assert ramp.adjust(w, w) == 1
    assert ramp.adjust(1.1 * w, w) == pytest.approx(1 / 1.1)
    assert ramp.adjust(0.5 * w, w) == 1.15
    assert ramp.adjust(2 * w, w) == 0.85
    assert ramp.adjust(0 * w, w) == 1
    assert ramp.predict(w, w)
    assert not ramp.predict(0.5 * w, w)
    assert not ramp.predict(-w, w)
    with pytest.raises(ValueError, match="no gray"):
        ramp.predict(w, 0 * w)


def test_gray_can_miss_color_error():
    w = swatches.curve("1256AB", "FFFFFF")
    mistake = w.copy()
    mistake[0, 0] += 1
    mistake[1, 0] -= 1
    assert ramp.predict(mistake, w)
    assert (np.array([1.0, 0.0, 0.0, 1.0]) @ (mistake - w))[0] == pytest.approx(1)


def test_all_frozen_training_inputs_match_same_map_before_and_after_scaling():
    plan = ramp.locked(simulate.DATA)
    assert len({row["ink"] for row in plan["rows"]}) == 16
    keys = set(ramp.jobs(plan))
    assert len(keys) == 96
    assert set(ramp.jobs(plan, 0)).isdisjoint(ramp.jobs(plan, 1))
    assert keys == set(ramp.jobs(plan, 0)) | set(ramp.jobs(plan, 1))
    for entry in plan["rows"]:
        w = swatches.curve(entry["ink"], entry["paper"])
        x, y, s = ramp.inputs(entry["palette"], plan["level"])
        np.testing.assert_allclose((s * x) @ w, s * y, atol=1e-12, rtol=0)
        singular = np.linalg.svd(s * y, compute_uv=False)
        np.testing.assert_allclose(singular[:, 0], 9.6, atol=1e-10, rtol=0)
        assert s == entry["scale"]


def test_decision_is_paired_by_palette_including_seed_disagreement():
    raw = np.zeros((16, 3), int)
    qualified = np.ones_like(raw)
    qualified[5:] = 0
    z = ramp_readout.contrast(qualified, raw, qualified, raw)
    assert z["qualified"] and z["within_five_points"]
    assert z["extra_all_seeds"] == 5
    assert z["interval_pp"][0] > 0
    subset = np.zeros_like(raw)
    subset[:, 1] = 1
    result = ramp_readout.contrast(subset, raw, raw, raw)
    assert result["gains"] == 16 and result["losses"] == 0
    assert not result["qualified"] and not result["within_five_points"]
    assert result["interval_pp"] == [33.333, 33.333]
    assert result["extra_all_seeds"] == 0
