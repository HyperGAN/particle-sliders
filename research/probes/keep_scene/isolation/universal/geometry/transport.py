"""Preserve scene directions while retaining the observed teacher displacement.

All slider tensors and calls remain ordinary. This operation acts on the
output rows of one trained up factor, independently for each branch. It
operates on matched, frozen neutral and positive activations at the same
underlying state. It never runs a backbone.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from research.probes.keep_scene.isolation.universal.geometry.tangent import (
    require_shapes,
)


@dataclass(frozen=True)
class Transport:
    kind: str = "sphere"
    ridge: float = 0.8
    trust: float = 1.0
    blend: float = 1.0
    retain_mean: float = 0.0
    restore: float = 1.0

    def __post_init__(self):
        if self.kind not in ("flat", "sphere", "chord"):
            raise ValueError(self.kind)
        if not 0.005 <= self.ridge <= 100 or not 0 <= self.trust <= 100:
            raise ValueError("Solve coefficient out of range")
        if not 0 <= self.blend <= 1.5:
            raise ValueError("Blend out of range")
        if not 0 <= self.retain_mean <= 1 or not 0 <= self.restore <= 1:
            raise ValueError("Strength controls must be between zero and one")


def dot(a, b):
    return (a * b).sum(-1, keepdim=True)


def perpendicular(x, p):
    return x - dot(x, p) * p


def log_at(p, q):
    """Tangent log at p on the unit sphere. Skip ambiguous antipodes."""
    cosine = dot(p, q).clamp(-1, 1)
    v = perpendicular(q - p, p)
    sn = v.norm(dim=-1, keepdim=True)
    dist = torch.atan2(sn, cosine)
    scale = dist / sn.clamp_min(1e-12)
    return torch.where(cosine > -0.9999, scale * v, 0.0)


def transport(v, p, q):
    """Transport a tangent at p along the shortest geodesic to q."""
    denom = 1 + dot(p, q)
    shift = (p + q) * (dot(v, q) / denom.clamp_min(1e-6))
    return torch.where(denom > 1e-4, v - shift, 0.0)


def where_usable(x, mask):
    n = x.flatten(1, 3)
    return torch.where(
        mask[:, :, None].expand(*x.shape[:2], x.shape[2] * 2).flatten(1).unsqueeze(-1),
        n,
        0,
    )


def balance(x):
    scale = x.square().sum(-1).mean(1, keepdim=True).sqrt().unsqueeze(-1)
    return x / scale.clamp_min(1e-8)


def frames(y, goal, aligned, kind):
    """Return N, desired T in a common frame, matched for total squared norm."""
    assert goal.shape == y.shape and aligned.shape == y.shape[:2]
    assert y.is_cuda and goal.is_cuda and aligned.is_cuda
    a, b = (x.flatten(1, 3) for x in (y, goal))
    if kind == "flat":
        n = a - a.mean(1, keepdim=True)
        target = b - a
    else:
        p, q = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
        # One empirical pole per layer. A degenerate mean falls back to the
        # first observed nonzero direction. The zero input carries no tangent.
        mean = p.mean(1, keepdim=True)
        idx = p.square().sum(-1).argmax(1)
        base = p[torch.arange(len(p), device=y.device), idx][:, None]
        pole = torch.where(
            mean.norm(dim=-1, keepdim=True) > 1e-5, F.normalize(mean, dim=-1), base
        )
        if kind == "chord":
            n = perpendicular(p - pole, pole)
            target = perpendicular(q - p, pole)
        elif kind == "sphere":
            n = log_at(pole, p)
            target = transport(log_at(p, q), p, pole)
        else:
            raise ValueError(kind)
        usable = dot(p, p) > 0.5
        n = torch.where(usable, n, 0)
        target = torch.where(usable & (dot(q, q) > 0.5), target, 0)
    # Misaligned teacher activations cannot define target directions.
    target = where_usable(target.reshape_as(y), aligned)
    return balance(n), balance(target)


def remove(n, target, u, rule):
    """Minimum ||N(U-D)||² + trust ||T D||² + ridge ||D||².

    Both N and T are [branch, sampled positions, channels]. The small
    normal equations act on whichever axis is narrower. Epsilon is not
    added on top of the specified ridge.
    """
    w = rule.trust**0.5
    a = torch.cat((n, w * target), 1) if w else n
    if a.size(1) >= a.size(2):
        gram = a.mT @ a
        rhs = n.mT @ (n @ u)
        primal = True
    else:
        gram = a @ a.mT
        rhs = n @ u
        if w:
            rhs = torch.cat((rhs, torch.zeros_like(rhs)), 1)
        primal = False
    gram.diagonal(dim1=-2, dim2=-1).add_(rule.ridge)
    factor, bad = torch.linalg.cholesky_ex(gram)
    if bad.any():
        if u.dtype == torch.float64:
            raise ArithmeticError("Invalid normal equation")
        return remove(n.double(), target.double(), u.double(), rule).to(u.dtype)
    v = torch.cholesky_solve(rhs, factor)
    return v if primal else a.mT @ v


def balance_edit(u, d, f, rule):
    z = f.flatten(1, 3)
    if rule.retain_mean:
        mu = F.normalize(z.mean(1, keepdim=True), dim=-1)
        d = d - rule.retain_mean * ((d @ mu.mT) @ mu)
    result = u - rule.blend * d
    if rule.restore:
        cov = z.mT @ z

        def power(x):
            return ((x @ cov) * x).sum((-2, -1), keepdim=True).clamp_min(1e-20)

        ratio = (power(u) / power(result)).sqrt().clamp(0.8, 1.5)
        result = result * ratio.pow(rule.restore)
    return result


@torch.no_grad()
def fit(y, goal, f, u, aligned, rule):
    require_shapes(y, f, u)
    dtype = torch.float64 if u.dtype == torch.float64 else torch.float32
    y, goal, f, orig = (x.to(dtype) for x in (y, goal, f, u))
    n, target = frames(y, goal, aligned, rule.kind)
    delta = remove(n, target, orig, rule)
    v = balance_edit(orig, delta, f, rule)
    if not torch.isfinite(v).all():
        raise ArithmeticError("Nonfinite transported projection")
    return v.to(u.dtype)
