"""The matrix guarantee is local to one scene and independent of the trainer."""

import numpy as np
import pytest

from .packed import compress

pytestmark = pytest.mark.research


@pytest.mark.parametrize("p", (4, 13))
def test_moments_even_when_rank_deficient(p):
    rng = np.random.default_rng(93 + p)
    x = rng.normal(size=(7, 4096, p))
    x[0] = 0
    x[1, :, 0] = x[1, :, 1]
    x[2, :, 2] = x[2, :, 0] + 1e-14 * x[2, :, 3]
    x[3, :, 1] *= 1e-10
    y = rng.normal(size=(7, 4096, 3))
    y[4] = 0
    y[5] *= 1e-10
    y[6] = x[6] @ rng.normal(size=(p, 3))
    q, r = compress(x, y)
    assert q.shape == (7, 16, p) and r.shape == (7, 16, 3)
    q0, r0 = compress(x, np.zeros_like(y))
    np.testing.assert_array_equal(q0, q)
    assert not np.any(r0)
    cols = np.concatenate([x, y], axis=-1)
    packed = np.concatenate([q, r], axis=-1)
    scale = np.linalg.norm(cols, axis=1, keepdims=True)

    def gram(data):
        v = data / np.where(scale > 0, scale, 1)
        return v.transpose(0, 2, 1) @ v

    np.testing.assert_allclose(gram(cols), gram(packed), atol=3e-14, rtol=0)
    w, v = rng.normal(size=(2, p, 3))

    def evaluate(a, b):
        residual = a @ w - b
        critic = a @ v
        return (
            np.linalg.norm(residual, axis=(1, 2)),
            (critic * residual).sum((1, 2)),
            a.transpose(0, 2, 1) @ residual,
            a.transpose(0, 2, 1) @ critic,
        )

    for dtype, rtol, atol in [(np.float64, 1e-12, 1e-9), (np.float32, 5e-5, 0.07)]:
        w, v = w.astype(dtype), v.astype(dtype)
        for original, short in zip(
            evaluate(x.astype(dtype), y.astype(dtype)),
            evaluate(q.astype(dtype), r.astype(dtype)),
            strict=True,
        ):
            np.testing.assert_allclose(original, short, rtol=rtol, atol=atol)


def test_compression_requires_finite_paired_fields():
    x, y = np.zeros((2, 16, 13)), np.zeros((2, 16, 3))
    for a, b in (
        (x[0], y),
        (x, y[:, 1:]),
        (x, np.ones_like(y) * np.nan),
        (x[:, :10], y[:, :10]),
    ):
        with pytest.raises(ValueError, match="incompatible"):
            compress(a, b)
