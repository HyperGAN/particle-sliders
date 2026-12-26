"""Known color, drift, clipping, palette independence and framing controls."""

import numpy as np
import pytest

from .. import pixels
from . import color as c
from . import palette

pytestmark = pytest.mark.research


def sample():
    rng = np.random.default_rng(122)
    return rng.uniform(-0.02, 1.02, (16, 4096, 3))


def test_affine_and_luma():
    x = sample()[0]
    w = c.curve([[0.11, 0.01, -0.06], [0.08, 0.01, -0.01]])
    assert c.edit(x, w, 0).tobytes() == x.tobytes()
    y = c.edit(x, w)
    np.testing.assert_allclose(palette.luma(y), palette.luma(x), atol=1e-12)
    np.testing.assert_allclose(c.edit(x, w, 0.5) - x, (y - x) / 2, atol=1e-12)
    exact = c.curve(np.zeros((2, 3)))
    np.testing.assert_allclose(
        c.edit(x, exact), np.repeat(palette.luma(x)[:, None], 3, axis=1), atol=1e-12
    )
    with pytest.raises(ValueError):
        c.edit(x, w[:3])


def test_transport_handles_unmatched_pixels_and_color_free_control():
    x = sample()
    w = c.curve([[-0.12, 0.01, 0.14], [-0.07, 0, 0.08]])
    y = np.roll(c.edit(x, w), 1200, axis=1)
    assert np.array_equal(c.targets(x, x, "palette"), np.zeros_like(x))
    effect = c.targets(x, y, "palette")
    np.testing.assert_allclose(palette.luma(effect), 0, atol=1e-12)
    np.testing.assert_allclose(effect, c.targets(x, y[:, ::-1], "palette"), atol=1e-12)
    np.testing.assert_allclose(effect, c.edit(x, w) - x, atol=4e-6)
    assert np.mean((c.targets(x, y, "direct") - effect) ** 2) > 0.01
    assert np.linalg.norm(c.targets(x, y, "neutral")) < 0.1 * np.linalg.norm(effect)
    np.testing.assert_allclose(
        c.targets(x, y, "rotate"), c.targets(x, np.roll(y, 1, axis=0), "palette")
    )
    np.testing.assert_allclose(c.linear(c.inputs(x), effect), w, atol=1e-5)
    for data, kind in ((x[:15], "direct"), (x * np.nan, "neutral"), (x, "other")):
        with pytest.raises(ValueError):
            c.targets(data, y, kind)


def test_shared_recovers_affine_ink_despite_seven_outliers():
    x = sample()
    y = palette.luma(x)[..., None]
    slope, shift = c.chroma(np.array([[0.2, 0.1, -0.3], [-0.1, 0.05, 0.15]]))
    wanted = y + y * slope + shift
    positives = wanted[::-1, ::-1].copy()
    positives[:7] = x[:7]  # at least eight of the other fifteen remain exact
    change = c.targets(x, positives, "shared")
    np.testing.assert_allclose(x + change, wanted, atol=1e-12, rtol=0)
    np.testing.assert_allclose(palette.luma(change), 0, atol=1e-12)


def test_shared_excludes_own_positive_and_projects_both_medians():
    x = sample()
    y = palette.luma(x)[..., None]
    curves = c.chroma(np.random.default_rng(391).normal(size=(16, 2, 3)) * 0.1)
    positives = y + y * curves[:, :1] + curves[:, 1:]
    change = c.targets(x, positives, "shared")
    other = np.median(curves[1:], axis=0)
    assert (np.abs(palette.luma(other)) > 1e-4).all()
    slope, shift = c.chroma(other)
    np.testing.assert_allclose(
        x[0] + change[0], y[0] + y[0] * slope + shift, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(palette.luma(change), 0, atol=1e-12)
    positives[0] = x[0]
    changed = c.targets(x, positives, "shared")
    np.testing.assert_array_equal(changed[0], change[0])
    assert np.max(np.abs(changed[1:] - change[1:])) > 1e-4


def test_shared_neutral_never_reads_positives():
    x = sample()
    expected = c.targets(x, x, "shared")
    for unused in (None, x[::-1], np.full_like(x, np.nan)):
        np.testing.assert_array_equal(c.targets(x, unused, "shared_neutral"), expected)
    with pytest.raises(ValueError):
        c.targets(x, np.full_like(x, np.nan), "shared")
    with pytest.raises(ValueError):
        c.targets(x[:15], None, "shared_neutral")


def test_display_sums_distinguish_clipped_changes():
    x = sample()[0].reshape(64, 64, 3)
    ref = c.curve([[0.12, 0.01, -0.1], [0.06, 0.02, -0.03]])
    base = c.codes(x)
    truth = c.codes(c.edit(x, ref)) - base
    energy = c.dots(truth, truth)
    wrong = c.curve([[-0.1, 0, 0.12], [-0.04, 0, 0.07]])
    for w, ok in [
        (ref, True),
        (np.zeros_like(ref), False),
        (0.5 * ref, False),
        (ref * 2, False),
        (wrong, False),
    ]:
        passed, gain, spill, strong = c.displayed(
            energy, *c.moments(x, base, truth, w), side=64
        )
        assert strong and bool(passed) == ok
        actual = c.codes(c.edit(x, w)) - base
        z = np.sum(truth * actual) / np.sum(truth**2)
        assert gain == pytest.approx(z)
        assert spill == pytest.approx(
            np.linalg.norm(actual - z * truth) / np.linalg.norm(truth), abs=1e-8
        )
        raw_gain, raw_spill = pixels.readings(c.full_gram(x), w, ref)
        assert bool(pixels.passing(raw_gain, raw_spill)) == ok
        if np.array_equal(w, 2 * ref):
            assert raw_gain == pytest.approx(2.0) and gain < 1.98
    assert not c.displayed(1, 1, 1)[0]
    with pytest.raises(ValueError):
        c.displayed(1, 2, 1)


def test_interleaved_group_floors():
    for n, required in ((24, 20), (64, 52)):
        good = np.arange(n) < required
        assert c.summary(good)["working"]
        assert not c.summary(np.arange(n) < required - 1)["working"]
        sparse = np.ones(n, dtype=bool)
        sparse[::4][: n // 8 + 1] = False
        assert sparse.sum() >= required
        assert not c.summary(sparse)["working"]
        assert c.summary(sparse)["by_group"][0] == n // 8 - 1


def test_knot_medians_use_one_vote_per_scene():
    records = []
    for e in ("sepia", "cyan"):
        for i in range(3):
            for j in range(5 if i == 0 else 1):
                records.append(
                    {
                        "scene": i,
                        "effect": e,
                        "action": j,
                        "bands": [
                            [1.0 if i == 0 else 0.1, 0.0, -0.2],
                            [0.18, 0.0, -0.1],
                        ],
                    }
                )
    refs = c.references(records)
    assert refs["sepia"]["counts"] == [3, 3]
    np.testing.assert_allclose(
        refs["sepia"]["knots"][0], c.chroma(np.array([0.1, 0.0, -0.2]))
    )
    with pytest.raises(ValueError):
        c.references(records[:-1])
    assert c.bands(np.zeros((64, 64, 3))) == [None, None]


def test_budget_needs_all_seeds_and_checks_competing_references():
    from . import render
    from . import standards as st

    rows = [
        {
            "scene": i,
            "gram": (np.eye(4) * 512**2).tolist(),
            "energy": dict.fromkeys(palette.PRINTS, 200000000),
        }
        for i in render.FOLDS["cal"]
    ]
    cal = {"rows": rows}
    goals = {
        name: c.curve([tone, tone])
        for name, tone in zip(
            palette.PRINTS, ([0, 0, 0], [0.2, 0, -0.2], [-0.2, 0, 0.2]), strict=True
        )
    }

    def clean(index):
        return {
            "config": st.CONFIGS[index],
            "fits": [
                {
                    "effect": e,
                    "seed": k,
                    "weight": goals[e].tolist(),
                    "display": [[200000000, 200000000]] * 24,
                }
                for e, k in st.tasks()
            ],
        }

    first = clean(0)
    assert st.budget([first], cal, goals)["qualified"]
    with pytest.raises(ValueError, match="past qualification"):
        st.budget([first, clean(1)], cal, goals)
    first["fits"][0]["weight"] = goals["cyan"].tolist()
    assert not st.budget([first], cal, goals)["qualified"]
    first["fits"][0]["display"] = [[0, 0]] * 24
    second = clean(1)
    both = st.budget([first, second], cal, goals)
    assert both["config"] == st.CONFIGS[1] and both["qualified"]
    assert both["trace"][0]["correct"] == 8 and both["trace"][0]["wrong"] == 1
    second["fits"].pop()
    with pytest.raises(ValueError, match="different pilot"):
        st.budget([first, second], cal, goals)
    with pytest.raises(ValueError, match="measurement"):
        st.visible(cal, "silver", [[0, 0]] * 23)
    with pytest.raises(ValueError):
        st.bank(cal, "test")


def test_identity_does_not_change_quantization_ties():
    values = np.array([0.5078431367874146, 0.0, 1.0], dtype=np.float32).reshape(1, 1, 3)
    base = c.codes(values)
    assert base[0, 0, 0] == 130
    np.testing.assert_array_equal(c.codes(c.edit(values, np.zeros((4, 3)))), base)
    assert c.moments(values, base, np.ones_like(values), np.zeros((4, 3))) == (0, 0)


def test_common_filter_uses_only_selected_difference_products():
    from . import consensus

    x = sample()
    on = x + np.array([-0.06, 0.04, 0.07])
    actual = c.targets(x, on, "consensus")
    expected = consensus.clean(c.inputs(x), on - x, consensus.locked())
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(actual, on - x, rtol=0, atol=2e-6)
    control = c.targets(x, on, "consensus_neutral")
    np.testing.assert_array_equal(
        control, c.targets(x, np.zeros_like(x), "consensus_neutral")
    )
    np.testing.assert_allclose(
        control, c.targets(x, np.roll(x, 1, axis=0), "consensus")
    )
    assert not np.allclose(control, actual)
