"""Content-preserving edits on spatial feature fields at the current noise level.

Remove a *part* of the smooth spatial field that cannot be represented as a
single scene-wide channel transform. High frequencies and a mean shift are free.
Fit on each observed pair separately without a mask or a learned auxiliary model.
"""

import torch

from research.probes.keep_scene.isolation.geometry import window


def global_fit(src, dst, *, kind, ridge=0.03, radial=0.0):
    """src, dst are [B,N,C] centered. Return centered predicted destination features.

    Flat polar and direction polar use the same output magnitude law. Only the
    token weights in the fit differ. This separates a sphere from whitening
    channels, an arbitrary color transform, and a purely spatial filter.
    """
    assert src.shape == dst.shape and src.is_cuda and src.ndim == 3
    assert 0 <= radial <= 1 and ridge >= 0
    if kind == "dc":
        return src
    x = src.to(torch.float64)
    y = dst.to(torch.float64)
    eye = torch.eye(x.size(-1), device=x.device, dtype=x.dtype)
    if kind == "affine":
        cov = x.mT @ x
        scale = cov.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]
        solve = torch.linalg.solve(
            cov + (ridge * scale + 1.0e-10) * eye, x.mT @ (y - x)
        )
        z = x + x @ solve
    elif kind in ("polar", "angular"):
        rx = x.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
        ry = y.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
        # Orthogonal Procrustes. In the angular fit every nonzero patch is on
        # radius two. The Tikhonov term favors identity in unobserved directions.
        a, b = (2 * x / rx, 2 * y / ry) if kind == "angular" else (x, y)
        scale = a.square().sum((1, 2), keepdim=True) / x.size(-1)
        m = a.mT @ b + (ridge * scale + 1.0e-10) * eye
        u, _, vt = torch.linalg.svd(m, full_matrices=False)
        z = x @ (u @ vt)
        dr = (ry / rx).log()
        z = z * torch.lerp(dr.mean(1, keepdim=True), dr, radial).exp()
    else:
        raise ValueError(kind)
    return (z - z.mean(1, keepdim=True)).to(src.dtype)


def preserve(
    a, b, *, kind="angular", size=3, ridge=0.03, remove=0.5, radial=0.0, gain=1.0
):
    """Keep the whole displacement at fine scales and the channel fit at coarse scales."""
    assert a.shape == b.shape and a.ndim == 4 and a.is_cuda

    def tokens(z):
        m = window(z, size).flatten(2).mT
        return m - m.mean(1, keepdim=True)

    x, y = tokens(a), tokens(b)
    fitted = global_fit(x, y, kind=kind, ridge=ridge, radial=radial)
    residual = (y - fitted).mT.reshape_as(b)
    return a + gain * ((b - a) - remove * residual)


def align_target(x, t, n, p, options):
    assert n.shape == p.shape == x.shape and n.ndim == 4
    t = t.reshape(-1, 1, 1, 1)
    clean = x - t * n
    pos = x - t * p
    return n + (clean - preserve(clean, pos, **options)) / t
