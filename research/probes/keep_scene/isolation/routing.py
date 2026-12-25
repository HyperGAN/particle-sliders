"""Test the sphere map on Joint2's own categorical variable, the particle routes.

There are two distinct interventions. L1 normalization of square roots equals
softmax at half the original logits, so this version has an exact static fold.
The sphere and its tangent chart retain the varying L2 scale instead. They
are additional forward math, except for the training-only gradient variant.
"""

import math
from contextlib import contextmanager
from types import MethodType

import torch
import torch.nn.functional as F


def project(logits, bank, method):
    """Map routes to the four mixer inputs. All lifts agree at uniform to first order."""
    if method == "original":
        return logits.softmax(-1) @ bank
    n = bank.shape[0]
    center = bank.mean(0)
    if method == "tempered":
        return center + 2.0 * ((0.5 * logits).softmax(-1) @ (bank - center))
    if method not in ("chord", "sphere"):
        raise ValueError(method)
    # The lifted vector is 2*u. The uniform base point has all entries 2/sqrt(n).
    u = (0.5 * logits.log_softmax(-1)).exp()
    tangent = u - u.mean(-1, keepdim=True)
    if method == "sphere":
        # Log at the uniform point. Use the continuous limit for aligned vectors.
        cosine = u.mean(-1, keepdim=True) * math.sqrt(n)
        sine = tangent.norm(dim=-1, keepdim=True)
        angle = torch.atan2(sine, cosine)
        factor = torch.where(
            sine < 1e-5, 1 + sine.square() / 6, angle / sine.clamp_min(1e-6)
        )
        tangent = tangent * factor
    return center + (2 / math.sqrt(n)) * (tangent @ (bank - center))


@torch.no_grad()
def fold(net, params):
    """Rewrite the same shared bank and the final affine in each router.

    Scaling all particles about their mean by a and queries by t/a gives
    softmax(t * logits). Constant shifts across particles cancel. The weighted
    mixture becomes its original center plus a times the centered mixture.
    """
    kind = params["kind"]
    p = net.particles
    assert p.is_cuda
    if kind == "zero":
        p.zero_()
    elif kind == "power":
        t = float(params["temperature_inverse"])
        a = float(params.get("gain", 1.0))
        assert math.isfinite(t) and math.isfinite(a) and a > 0
        mean = p.mean(0)
        p.sub_(mean).mul_(a).add_(mean)
        for branch in net.branches:
            last = branch.router[-1]
            assert isinstance(last, torch.nn.Linear) and last.out_features == p.size(1)
            last.weight.mul_(t / a)
            last.bias.mul_(t / a)
    elif kind in ("unit", "soft_unit"):
        mean = p.mean(0)
        u = p - mean
        # Preserve the original RMS radius, remove between-particle length variation.
        r = u.square().sum(1).mean().sqrt()
        p.lerp_(mean + F.normalize(u, dim=1) * r, 1.0 if kind == "unit" else 0.5)
    else:
        raise ValueError(kind)
    assert torch.isfinite(p).all()


@contextmanager
def routing(net, method, *, gradient_only=False):
    """Scope to this copy of the adapter. Never change the installed implementation."""
    if method not in ("tempered", "sphere", "chord", "original"):
        raise ValueError(method)

    def routed(branch, h, particles):
        logits = branch.router(h) @ particles.T / math.sqrt(particles.shape[1])
        z = project(logits, particles, method)
        if gradient_only:
            native = logits.softmax(-1) @ particles
            # The forward pass remains identical to ordinary routing. During
            # training only, differentiate the corresponding chart surrogate.
            z = native.detach() + (z - z.detach())
        return branch.net(h, z)

    live = []
    try:
        for b in net.branches:
            assert "routed" not in b.__dict__
            b.routed = MethodType(routed, b)
            live.append(b)
        yield
    finally:
        for b in live:
            del b.routed


@torch.no_grad()
def retract(bank, mode, prior):
    """A projected optimizer step. No extra data or deployment step."""
    if mode == "initial":
        bank.copy_(F.normalize(bank, dim=-1) * prior)
    elif mode == "radius2":
        bank.copy_(2 * F.normalize(bank, dim=-1))
    elif mode == "global":
        bank.mul_(2 * math.sqrt(len(bank)) / bank.norm().clamp_min(1e-8))
    else:
        raise ValueError(mode)
