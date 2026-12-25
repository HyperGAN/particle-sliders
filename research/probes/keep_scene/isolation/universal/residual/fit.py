"""Fit two corrections to the output of a contextual block in its native coordinates."""

import torch

from research.probes.keep_scene.isolation.attention_fit import principal
from research.probes.keep_scene.isolation.clock_gate import ridge_solve


def affine(x, y, rank, ridge, generator):
    """Reduced-rank ridge with unpenalized intercept and feature scaling."""
    xm, ym = x.mean(1, keepdim=True), y.mean(1, keepdim=True)
    xx, yy = x - xm, y - ym
    c = xx.mT @ yy
    reg = ridge_solve(xx.mT @ xx, c, ridge, xx)
    basis = principal(c.mT @ reg, rank, generator)
    down = reg @ basis
    scale = (x @ down).square().mean(1, keepdim=True).sqrt().clamp_min(1.0e-7)
    center = ym - (xm @ down) @ basis.mT
    return down / scale, basis.mT * scale.mT, center


@torch.no_grad()
def fit(x, y, early, spec, ridge, generator):
    """The residual y includes damage from any static branches on the same inputs.

    Each occurrence receives a single preferred regime during calibration.
    All tokens of a causal input can instead be supplied as separate samples.
    The same classifier is then applied tokenwise without looking ahead.
    """
    assert x.is_cuda and y.is_cuda and early.is_cuda
    assert x.ndim == y.ndim == 4 and x.shape[:3] == y.shape[:3]
    assert early.shape == x.shape[1:2] and early.dtype == torch.bool
    x = x.float()
    y = y.float()
    u = x.flatten(1, 2)
    cls = early.view(1, -1, 1, 1).expand(*x.shape[:3], 1).flatten(1, 2).float()
    clock = ridge_solve(u.mT @ u, u.mT @ cls, ridge, u)
    a, p, c = affine(
        x[:, ~early].flatten(1, 2),
        y[:, ~early].flatten(1, 2),
        spec.width,
        ridge,
        generator,
    )
    b, q, d = affine(
        x[:, early].flatten(1, 2),
        y[:, early].flatten(1, 2),
        14 - spec.width,
        ridge,
        generator,
    )
    down = torch.cat((a, b, torch.zeros_like(clock), clock), -1)
    up = torch.cat((p, q, d, c), 1)
    assert up.size(1) == down.size(-1) == 16
    assert torch.isfinite(down).all() and torch.isfinite(up).all()
    return down, up


def metric(x, y, early, spec, down, up):
    """Return summed, unnormalized sufficient statistics for the held-out scenes."""
    h = x.flatten(1, 2).float() @ down
    z = (spec.reference(h, True) @ up).reshape(y.shape)
    cls = (h[..., 15].view(*y.shape[:3]) > spec.threshold) == early[:, None]
    power = y.float().square().sum(-1)
    error = (y.float() - z).square().sum(-1)
    dot = (y.float() * z).sum(-1)
    numbers = torch.stack((power, error, dot, cls.float()), -1)
    return torch.stack([numbers[:, sel].mean((1, 2)) for sel in (early, ~early)], dim=1)


def summarize(stats):
    rows = stats.mean(0)
    power, err, dot, correct = rows.T
    ratio = err / power.clamp_min(1.0e-12)
    return {
        "held_token_accuracy": correct.tolist(),
        "mse_relative_to_no_correction": ratio.tolist(),
        "projection_on_required_correction": (dot / power.clamp_min(1.0e-12)).tolist(),
        "better_blocks": (stats[..., 1] < stats[..., 0]).sum(0).tolist(),
    }
