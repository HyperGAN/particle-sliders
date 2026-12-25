"""Recover context contrast that a training cue accidentally washed out.

The rows are *counterfactuals*. The frozen generation state is identical for
all four calls. Only the training example's conditioning is different. A row
may be one vector [R,C] or a sequence of vectors [R,T,C]. For image/video
fields flatten space and time to T, keeping native channels last. For language
keep the generated prefix fixed when swapping the instruction.
"""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Rule:
    amount: float = 1.0
    radial: float = 0.0
    interaction: float = 0.0
    local: float = 0.25
    guard: float = 0.5
    cap: float = 0.75

    def __post_init__(self):
        for k in ("amount", "radial", "interaction", "local", "guard", "cap"):
            x = getattr(self, k)
            if not math.isfinite(x) or not 0.0 <= x <= (
                2.0 if k in ("amount", "cap") else 1.0
            ):
                raise ValueError(f"Invalid {k}")


DEFAULT = Rule()


def _dot(x, y):
    return (x * y).sum(-1, keepdim=True)


def _correct(d, a, b, r):
    """d is the original effect, a and b are half-differences across contexts."""
    eps = 1e-12

    def pool(v):
        return torch.lerp(v.mean(-2, keepdim=True), v, r.local)

    aa, bb, ab = [pool(x) for x in (_dot(a, a), _dot(b, b), _dot(a, b))]
    # Restore the component lost along the original contrast. If the requested
    # transformation rotated the contrast, restoring its length is less invasive.
    # Neither method undoes increases in context sensitivity.
    along_a = ((aa - ab).relu() / (aa + eps)) * a
    along_b = (((aa + eps) / (bb + eps)).sqrt() - 1.0).relu() * b
    loss = torch.lerp(along_a, along_b, r.radial)
    # Removing every interaction between concept and context is a control.
    # Averaging both effects is equivalent to adding a-b.
    loss = torch.lerp(loss, a - b, r.interaction)
    # Strong erasure or reversal can be the goal (e.g. replacement). Trust
    # evidence of dilution only when the paired contexts are still distinguishable.
    if r.guard > 0.0:
        slope = ab.relu() / (aa + eps)
        trust = slope.pow(4) / (slope.pow(4) + r.guard**4)
        loss = loss * trust
    loss = r.amount * loss
    # A null requested edit must remain null. Limit how much an unrelated
    # counterfactual prompt can move a particular row relative to its own edit.
    size = _dot(d, d).sum(-2, keepdim=True)
    change = _dot(loss, loss).sum(-2, keepdim=True)
    ratio = (r.cap * (size / (change + eps)).sqrt()).clamp_max(1.0)
    return ratio * loss


def correction(n, p, other_n, other_p, rule=DEFAULT):
    """Return the training correction alone, in float32 and the input geometry."""
    if n.ndim not in (2, 3) or n.numel() == 0:
        raise ValueError("Need [rows,width] or [rows,positions,width]")
    for x in (n, p, other_n, other_p):
        if (
            not x.is_cuda
            or x.device != n.device
            or x.shape != n.shape
            or not x.is_floating_point()
        ):
            raise ValueError("Four aligned, floating-point CUDA responses required")
    a = (n.float() - other_n.float()) * 0.5
    b = (p.float() - other_p.float()) * 0.5
    d = p.float() - n.float()
    columns = n.shape[-1]
    return _correct(
        *(v.reshape(n.shape[0], -1, columns) for v in (d, a, b)), rule
    ).reshape_as(n)


def adjust(n, p, other_n, other_p, rule=DEFAULT):
    """Return the teacher's revised positive response. The neutral stays fixed."""
    return (p.float() + correction(n, p, other_n, other_p, rule)).to(p.dtype)
