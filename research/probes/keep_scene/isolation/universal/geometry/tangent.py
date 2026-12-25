"""Project internal branch edits onto distance-preserving directions.

Inputs have shape [branch, scene, pair, endpoint, channel]. Y holds pre-hook
frozen layer outputs. F holds the unscaled features entering that branch's up
matrix. All solves are independent across branches. No spatial axes, token
labels, model architecture, or time indices are assumed by the projection.
"""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Rule:
    kind: str = "angle"
    centered: bool = True
    ridge: float = 0.03
    whitening: float = 0.03
    blend: float = 1.0
    restore: float = 0.0

    def __post_init__(self):
        if self.kind not in ("angle", "length", "gram"):
            raise ValueError(self.kind)
        if not isinstance(self.centered, bool):
            raise TypeError("centered must be boolean")
        pars = self.ridge, self.whitening, self.blend, self.restore
        if not all(math.isfinite(x) for x in pars):
            raise ValueError("nonfinite parameter")
        if self.ridge < 0.0001 or self.whitening < 0.0001:
            raise ValueError("positive conditioning required")
        if not (0 <= self.blend <= 1.5 and 0 <= self.restore <= 1):
            raise ValueError("blend or restore out of range")


def coordinates(y, centered):
    if centered:
        y = y - y.mean((2, 3), keepdim=True)
    return y.flatten(1, 2)


def normal(y, kind):
    """Return a pair of output gradients for each scalar relation g(y0,y1).

    The angle arm differentiates cosine, which has the same level sets as
    angular distance. The length arm differentiates half squared distance.
    Row normalization in the solver removes the arbitrary units. Coincident
    endpoints give no constraint on their relative distance to first order.
    """
    a, b = y.unbind(2)
    if kind == "length":
        d = a - b
        return torch.stack((d, -d), 2)
    if kind == "gram":
        return torch.stack((b, a), 2)
    if kind != "angle":
        raise ValueError(kind)
    ra = a.norm(dim=-1, keepdim=True)
    rb = b.norm(dim=-1, keepdim=True)
    threshold = (ra + rb).mean(1, keepdim=True).clamp_min(1e-12) * 1e-5
    valid = (ra > threshold) & (rb > threshold)
    ra, rb = ra.clamp_min(1e-15), rb.clamp_min(1e-15)
    p, q = a / ra, b / rb
    cos = (p * q).sum(-1, keepdim=True).clamp(-1, 1)
    valid = valid & (cos.abs() < 1 - 1e-6)
    left = torch.where(valid, (q - p * cos) / ra, 0.0)
    right = torch.where(valid, (p - q * cos) / rb, 0.0)
    return torch.stack((left, right), 2)


def relation(y, kind):
    a, b = y.unbind(2)
    if kind == "length":
        return 0.5 * (a - b).square().sum(-1)
    if kind == "gram":
        return (a * b).sum(-1)
    if kind != "angle":
        raise ValueError(kind)
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)


def metric(f, amount):
    """Expected branch output error plus a trace-scaled weight-space term."""
    d = f.size(-1)
    x = f.flatten(1, 3)
    m = (x.mT @ x) / x.size(1)
    eps = m.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-14) * amount
    return m + eps[:, None, None] * torch.eye(d, device=x.device, dtype=x.dtype)


def evaluate(f, up):
    """F @ U.T, with the branch dimension leading and other axes arbitrary."""
    return (f.flatten(1, -2) @ up.mT).reshape(*f.shape[:-1], up.size(-2))


def differential(y, f, kind, centered, up):
    g = normal(coordinates(y, centered), kind)
    return (g * evaluate(coordinates(f, centered), up)).sum((-1, -2))


def kernel(g, fw):
    """A A.T via pairwise inner products. Never materialize [pairs,C*rank]."""
    batch, n = g.shape[:2]
    p, q = g.flatten(1, 2), fw.flatten(1, 2)
    full = (p @ p.mT) * (q @ q.mT)
    k = full.view(batch, n, 2, n, 2).sum((2, 4))
    return 0.5 * (k + k.mT)


def require_shapes(y, f, u):
    if not (y.is_cuda and f.is_cuda and u.is_cuda):
        raise RuntimeError("All calibration and evaluation tensors must be on CUDA")
    assert y.device == f.device == u.device
    assert y.ndim == f.ndim == 5 and y.size(3) == 2
    assert y.shape[:-1] == f.shape[:-1] and all(v > 0 for v in y.shape)
    assert u.shape == (y.size(0), y.size(-1), f.size(-1)) and f.size(-1) > 0


class Problem:
    """A small dual solve in the tangent space of the chosen hidden geometry."""

    def __init__(self, y, f, u, rule):
        require_shapes(y, f, u)
        dtype = torch.float64 if u.dtype == torch.float64 else torch.float32
        y, f, u = (z.to(dtype) for z in (y, f, u))
        self.f, self.u = f, u
        self.g = normal(coordinates(y, rule.centered), rule.kind)
        # M = L L.T. Write V = U L, so the fitting norm is Euclidean in V.
        # For row vectors f, U f.T = V (f L^-T).T.
        m = metric(f, rule.whitening)
        self.l = torch.linalg.cholesky(m)
        q = coordinates(f, rule.centered)
        self.fw = torch.linalg.solve_triangular(
            self.l, q.flatten(1, 2).mT, upper=False
        ).mT.reshape_as(q)
        k = kernel(self.g, self.fw)
        d = k.diagonal(dim1=-2, dim2=-1)
        floor = d.amax(-1, keepdim=True).clamp_min(1e-20) * 1e-6
        # Include a continuous floor for rare near-empty relations. Small negative
        # diagonal residuals arise from FP32 cancellation at repeated text tokens.
        self.scale = torch.maximum(d, floor).rsqrt()
        self.k = (self.scale.unsqueeze(-1) * k) * self.scale.unsqueeze(1)
        self.b = (self.g * evaluate(q, u)).sum((-1, -2)) * self.scale

    def correction(self, ridge):
        """Return U - projected_U at a given ridge, without gain restoration."""
        k = self.k.clone()
        k.diagonal(dim1=-2, dim2=-1).add_(ridge)
        factor, info = torch.linalg.cholesky_ex(k)
        if not info.any():
            z = torch.cholesky_solve(self.b.unsqueeze(-1), factor).squeeze(-1)
        else:
            # Rare near-degenerate FP32 Gram rows. Recompute in double with
            # exactly the same row scaling and ridge before solving.
            s = self.scale.double()
            kd = kernel(self.g.double(), self.fw.double())
            kd = (s.unsqueeze(-1) * kd) * s.unsqueeze(1)
            kd.diagonal(dim1=-2, dim2=-1).add_(ridge)
            z = (
                torch.cholesky_solve(
                    self.b.double().unsqueeze(-1), torch.linalg.cholesky(kd)
                )
                .squeeze(-1)
                .to(k.dtype)
            )
        weighted = self.fw * (z * self.scale)[:, :, None, None]
        step = self.g.flatten(1, 2).mT @ weighted.flatten(1, 2)
        # Convert the correction back to the original weight coordinates.
        return torch.linalg.solve_triangular(self.l, step, upper=False, left=False)

    def finish(self, correction, rule):
        out = self.u - rule.blend * correction
        if rule.restore:
            x = self.f.flatten(1, 3)
            gram = x.mT @ x

            def power(z):
                return ((z @ gram) * z).sum((-1, -2)).clamp_min(1e-20)

            ratio = (power(self.u) / power(out)).sqrt().clamp(0.8, 1.5)
            out = out * ratio[:, None, None].pow(rule.restore)
        return out


@torch.no_grad()
def project(y, f, up, rule):
    problem = Problem(y, f, up, rule)
    out = problem.finish(problem.correction(rule.ridge), rule)
    if not torch.isfinite(out).all():
        raise ArithmeticError("non-finite tangent projection")
    return out.to(up.dtype)
