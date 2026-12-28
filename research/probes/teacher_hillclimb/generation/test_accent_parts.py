"""Recover the two strengths in RGB space even for overlapping effects."""

import numpy as np
import pytest

from .. import pixels
from . import accent
from . import accent_parts as parts

pytestmark = pytest.mark.research


@pytest.mark.parametrize("effect", pixels.EFFECTS)
def test_amplitude_matches_two_column_regression(effect):
    x = np.stack([pixels.drawing(0, i % 4, i + 91)[1] for i in range(64)])
    gram = x.transpose(0, 2, 1) @ x
    p = pixels.filters(effect)[0]
    t = accent.tint(effect, 2110000)[0]
    w = 1.1 * p + 0.68 * t + np.random.default_rng(57).normal(0, 0.0001, size=p.shape)
    valid, a, b = parts.strengths(gram, p, t, w)
    assert valid.all()
    for i, g in enumerate(x):
        design = np.column_stack([(g @ v).ravel() for v in (p, t)])
        expected = np.linalg.lstsq(design, (g @ w).ravel(), rcond=None)[0]
        np.testing.assert_allclose([a[i], b[i]], expected, atol=1e-10, rtol=0)
    assert parts.decisions(gram, p, t, p + t) == (1, 1, 0)
    assert parts.decisions(gram, p, t, w)[1] == 0
    assert parts.decisions(gram, p, t, p)[1] == 0
    assert parts.decisions(gram, p, t, t)[1] == 0


def test_joint_success_can_hide_a_missing_tint():
    gram = np.broadcast_to(np.eye(13), (64, 13, 13))
    p = np.zeros((13, 3))
    p[0, 1] = 1
    tint = np.zeros_like(p)
    tint[1, 2] = 1 / 16
    assert parts.decisions(gram, p, tint, p) == (1, 0, 0)
    assert parts.decisions(gram, p, tint, p + 0.75 * tint) == (1, 1, 0)
    assert parts.decisions(gram, p, tint, p + 1.25 * tint) == (1, 1, 0)
    assert parts.decisions(gram, p, p, 2 * p) == (1, 0, 64)
    assert parts.decisions(gram, p, tint * 0, p) == (1, 0, 64)
