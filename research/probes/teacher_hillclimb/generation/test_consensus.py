"""Keep the target constructor independent of truth, selections and the test bank."""

from dataclasses import replace

import numpy as np
import pytest

from .. import pixels, study
from . import agreement, breadth, retry, saving, stock
from . import consensus as z
from . import simulate as s

pytestmark = pytest.mark.research


def test_public_interface_matches_moments_and_raw_mixture():
    rng = np.random.default_rng(937)
    x = rng.normal(size=(16, 250, 7))
    coef = rng.normal(size=(16, 7, 3))
    y = x @ coef
    gram = x.transpose(0, 2, 1) @ x
    for rule in (z.GRID[0], z.GRID[1], z.GRID[37], z.GRID[-1]):
        new, common = z.targets(gram, coef, rule)
        cleaned = z.clean(x, y, rule)
        np.testing.assert_allclose(cleaned, x @ new, atol=1e-10)
        np.testing.assert_allclose(
            cleaned, rule.mix * (x @ common) + (1 - rule.mix) * y
        )
        np.testing.assert_allclose(
            z.clean(x[::-1], y[::-1], rule), cleaned[::-1], atol=1e-10
        )
    # This residual is orthogonal to the feature span. A half mix retains half.
    residual = rng.normal(size=y.shape)
    q = np.linalg.qr(x)[0]
    residual -= q @ (q.transpose(0, 2, 1) @ residual)
    rule = z.GRID[0]
    np.testing.assert_allclose(
        z.clean(x, y + residual, rule) - z.clean(x, y, rule), residual / 2, atol=1e-10
    )
    assert z.targets(gram[:-1], coef[:-1], rule)[1] is None
    with pytest.raises(ValueError):
        z.clean(x[:-1], y[:-1], rule)
    with pytest.raises(ValueError):
        z.clean(x[:, :-1], y, rule)
    with pytest.raises(ValueError):
        z.clean(x, y * np.nan, rule)
    with pytest.raises(ValueError):
        z.clean(x, y, replace(rule, quantile=1.5))


def test_suppresses_unstable_entries_keeps_signed_edit_zero_scale_is_safe():
    x = np.ones((16, 1, 1))
    y = np.ones((16, 1, 3))
    y[:, :, 1] = -1
    y[:8, :, 2] = 0
    rule = z.Rule(2, None, 1)
    cleaned = z.clean(x, y, rule)
    np.testing.assert_allclose(cleaned[:, 0, :2], y[:, 0, :2] / 1.001)
    assert not cleaned[:, 0, 2].any()
    assert not z.clean(x, 0 * y, z.GRID[-1]).any()
    # Opposed estimates yield zero even with a non-zero requested quantile.
    y[:8] = -y[8:]
    assert not z.clean(x, y, z.GRID[-1]).any()


def test_tiny_nonzero_medians_and_invalid_unsigned_differences():
    x = np.ones((16, 1, 1))
    y = np.repeat(
        np.array([-0.1] * 7 + [1e-180] * 2 + [0.1] * 7)[:, None, None], 3, axis=2
    )
    with np.errstate(over="raise", invalid="raise"):
        a = z.clean(x, y, z.Rule(0, None, 1))
        assert (a > 0).all() and np.isfinite(a).all()
        assert not z.clean(x, y, z.Rule(0.25, None, 1)).any()
    with pytest.raises(ValueError, match="signed RGB"):
        z.clean(x, np.zeros_like(y, dtype=np.uint8), z.GRID[0])


@pytest.mark.parametrize("reader", saving.READERS)
def test_all_settings_match_pixel_replay_and_no_extra_selection(reader):
    c, e, seed = next(z.tasks(True))
    t = s.draw(e, c, seed, n=breadth.STREAM)
    scoring, rank = study.locked()[1], agreement.ranks()[1]
    (full, all_paid), (ids, paid) = z.choices(t, reader, scoring, rank)
    pairs = agreement.prepare(t, breadth.locked(), scoring, coarse=reader == "coarse")
    np.testing.assert_array_equal(full, pairs.pick(rank))
    assert not (paid & ~all_paid).any()
    assert paid.ravel()[ids].all()
    order = retry.schedule(32, t.seed)
    assert paid[np.arange(32), order[:, 0]].all()
    scenes, coef = s.teachers(t, ids)
    assert len(scenes) == 16
    x, y = stock.training(t, scenes, coef)
    g, cross = x.transpose(0, 2, 1) @ x, x.transpose(0, 2, 1) @ y
    expected = z.search_scores(t.test, pixels.filters(e)[0], g, cross)
    assert len(expected) == len(set(z.GRID)) == 60
    for row, rule in zip(expected, z.GRID, strict=True):
        cleaned, _ = z.targets(t.gram[scenes], coef, rule)
        np.testing.assert_array_equal(s.evaluate(t, scenes, cleaned, dev=True), row)
    np.testing.assert_allclose(x @ cleaned, z.clean(x, y, rule), atol=1e-9)
    assert not z.search_scores(t.test, pixels.filters(e)[0], g[:-1], cross[:-1]).any()


def test_comparison_counts_all_draws_and_costs():
    a = np.ones((10, 16), dtype=int)
    assert z.compare(a * 64, a)["gain_gate"]
    assert z.compare(a * 64, a * 0)["cost_gate"]
    assert not z.compare(a * 77, a)["cost_gate"]
    d = a.copy()
    d[5] *= -1
    info = z.compare(a * 64, d)
    assert not info["cost_gate"] and not info["gain_gate"]
    with pytest.raises(ValueError):
        z.compare(a * 63, a)
    with pytest.raises(ValueError):
        z.compare(a * 80, a * 2)
