import numpy as np
import pytest

from . import geometry as g

pytestmark = pytest.mark.research


def test_same_taps_on_drawings_and_mean_displayed_colors():
    gray, x = g.pixels.drawing(0, 2, 4)
    np.testing.assert_array_equal(x, g.pixels.features(gray.reshape(64, 64)))
    rgb = np.tile(gray, (1, 3)).reshape(64, 64, 3).repeat(8, 0).repeat(8, 1)
    rgb[1::2] += 0.115
    expected = 0.5 * (
        g.palette.display(rgb[0::8, ::8]) + g.palette.display(rgb[1::8, ::8])
    )
    np.testing.assert_allclose(
        g.features(rgb), g.pixels.features(expected @ g.palette.LUMA), atol=1e-12
    )
    with pytest.raises(ValueError):
        g.pixels.features(gray)


def test_direct_pixel_response_matches_three_survival_tests():
    rng = np.random.default_rng(514)
    x = rng.normal(size=(64, 55, 13))
    gram = x.transpose(0, 2, 1) @ x
    for e in g.pixels.EFFECTS:
        target = g.pixels.filters(e)[0]
        goal = x @ target
        for eps in (0.0, 0.011, 0.019, 0.031, 0.038, 0.052):
            w = target + eps * rng.normal(size=target.shape)
            v = x @ w
            energy = (goal**2).sum((1, 2))
            scale = (v * goal).sum((1, 2)) / energy
            spill = np.sqrt(
                ((v - scale[:, None, None] * goal) ** 2).sum((1, 2)) / energy
            )
            expected = [
                g.simulate.works((abs(scale - 1) <= 0.25) & (spill <= t))
                for t in (0.1, 0.15, 0.2)
            ]
            assert g.decisions(gram, w, e)[:3].tolist() == expected
        assert g.decisions(gram, None, e).sum() == 0
        assert g.decisions(gram, g.field_control.wrong_effect(e), e).tolist() == [
            0,
            0,
            0,
            1,
        ]


def test_missing_energy_preserves_groups():
    x = np.tile(np.eye(13), (64, 1, 1))
    shape = g.pixels.filters("prismatic")[0]
    x[:8] = 0
    assert g.decisions(x, shape, "prismatic").tolist() == [1, 1, 1, 0]
    x[8] *= 1e-17
    assert g.decisions(x, shape, "prismatic").sum() == 0
    x[:] = 0
    assert g.decisions(x, shape, "prismatic").sum() == 0


def test_manifest_order_and_grouping():
    panel = {
        "source": "a",
        "rows": [
            {"scene": k, "gram": i * np.eye(13)}
            for i, k in enumerate(g.render.FOLDS["heldout"])
        ],
    }
    grouped = g.bank(panel, "heldout", "a")
    np.testing.assert_array_equal(grouped[:16, 0, 0], np.arange(0, 64, 4))
    with pytest.raises(ValueError, match="different"):
        g.bank(panel, "heldout", "b")
    panel["rows"].reverse()
    with pytest.raises(ValueError, match="order"):
        g.bank(panel, "heldout", "a")
    panel["rows"].reverse()
    panel["rows"][0]["gram"][3, 3] = -1
    with pytest.raises(ValueError, match="feature products"):
        g.bank(panel, "heldout", "a")


def test_clean_floor_and_specificity_cannot_be_offset_by_overall_gain():
    x = np.ones((10, 20, 4), int)
    x[..., 3] = 0

    def check():
        return g.summary({"clean": x, "new": x, "old": np.zeros_like(x)}, "new", "old")

    x[2, 0, 1] = 0
    assert check()["passes"]
    x[2, 1, 1] = 0
    assert not check()["passes"]
    x[2, 1, 1] = 1
    x[4, 16, 3] = 1
    assert not check()["passes"]
