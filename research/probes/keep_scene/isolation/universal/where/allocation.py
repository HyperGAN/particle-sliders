"""Redistribute a fixed slider's response across positions by changing U alone.

For location j, f_j is the rank-dimensional input to the last linear map U.
T_j and S_j are channel powers of the teacher and ordinary slider changes
from the very same neutral state. Compare their shares within a single row.
Prompt-level, timestep-level and absolute teacher gains are removed.

The caller supplies only corresponding positions. For text these may be
matched-prefix token positions and for audio, aligned frame indices. Pool or
drop unmatched and padding positions before calling. No sequence operations
or labels are needed by the exported weights.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Rule:
    contrast: str
    ridge: float
    amount: float

    def __post_init__(self):
        if self.contrast not in ("allocation", "teacher"):
            raise ValueError(self.contrast)
        if not (0 < self.ridge <= 10 and 0 <= self.amount <= 4):
            raise ValueError("Invalid fit coefficients")


def signal(goal, response, contrast):
    """Two [..., position, channel] changes give one signed value per position."""
    assert goal.is_cuda and goal.shape == response.shape and response.is_cuda
    t = goal.float().square().mean(-1)
    s = response.float().square().mean(-1)
    t0, s0 = (x.mean(-1, keepdim=True) for x in (t, s))
    t = t / t0.clamp_min(1e-20)
    if contrast == "allocation":
        s = s / s0.clamp_min(1e-20)
    elif contrast == "teacher":
        s = torch.ones_like(t)
    else:
        raise ValueError(contrast)
    # Bounded symmetric difference with a floor for two quiet positions.
    d = 2 * (t - s) / (t + s + 0.5)
    return torch.where((t0 > 0) & (s0 > 0), d, 0.0)


def product(a, b):
    return (a * b).sum((-2, -1), keepdim=True)


def ratio(a, b):
    return torch.where(b > 1e-25, a / b.clamp_min(1e-25), 0.0)


def moments(f, d, k):
    """K = UᵀU. Center separately for each branch AND each row.

    At capture time, f has shape [branch, position, rank] and d has shape
    [position]. Batch dimensions and per-branch d are supported. The result
    has shape [..., branch, 2, rank, rank]. Sum it within one prompt.
    """
    assert f.is_cuda and d.is_cuda and k.is_cuda and f.ndim >= 3
    assert f.size(-2) == d.size(-1) > 0 and f.size(-1) == k.size(-1)
    x = f.float()
    c = x.mT @ x / x.size(-2)
    b = (x.mT * d.unsqueeze(-2)) @ x / x.size(-2)
    # Subtract the mean weighted by the actual power ||U f_j||².
    b = b - c * ratio(product(k, b), product(k, c))
    return torch.stack((c, b), -3)


def direction(c, b, k, ridge):
    """Constrained ridge regression for U M f ≈ centered(d) U f.

    Require the correction to have zero inner product with the old output
    on the training inputs. Removing this one global component prevents
    the solve from gaining or losing by changing a branch's overall scale.
    """
    eye = torch.eye(c.size(-1), dtype=c.dtype, device=c.device)
    scale = c.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-18)
    system = c + (ridge * scale)[..., None, None] * eye
    raw, basis = torch.linalg.solve(system, torch.cat((b, c), -2), left=False).chunk(
        2, -2
    )
    a = ratio(product(k @ raw, c), product(k @ basis, c))
    return raw - a * basis


@torch.no_grad()
def solve(stats, up, rule):
    """One fit per aligned branch and a leave-one-prompt-out reliability factor.

    stats: [independent prompt, branch, 2, rank, rank]
    up:    [branch, output width, rank]. Bucket by shape on mixed-width hosts.
    """
    assert stats.ndim == 5 and stats.is_cuda and up.is_cuda and up.ndim == 3
    assert stats.shape[1:] == (len(up), 2, up.size(-1), up.size(-1))
    assert len(stats) >= 2
    k = (up.float().mT @ up.float()).double()
    c, b = stats.double().unbind(2)
    total_c, total_b = c.sum(0), b.sum(0)
    # Is a perturbation learned on the other prompts predictive on this one?
    loo = direction(total_c - c, total_b - b, k, rule.ridge)
    cross = product(k @ loo, b)
    power = product(loo.mT @ k @ loo, c)
    reliability = ratio(cross.sum(0), power.sum(0)).clamp(0, 1)
    m = direction(total_c, total_b, k, rule.ridge)
    delta = rule.amount * reliability * m
    updated = up + (up.float() @ delta.float()).to(up.dtype)
    base = product(k, total_c)
    summary = torch.cat(
        (
            reliability,
            ratio(product(k @ delta, total_c), base),
            ratio(product(delta.mT @ k @ delta, total_c), base).clamp_min(0).sqrt(),
        ),
        dim=-1,
    ).squeeze(-2)
    return updated, summary


def field_metrics(edit, goal):
    """Descriptors of the actual response, never a semantic or identity score."""
    assert edit.shape == goal.shape and edit.is_cuda and goal.is_cuda
    t = goal.square().sum(-1)
    power = t.sum(-1).clamp_min(1e-20)
    gain = product(edit, goal).squeeze(-1).squeeze(-1) / power
    residual = edit - gain[..., None, None] * goal
    # Continuous quietness. A location with average teacher power contributes
    # zero, an untouched one contributes its entire squared response.
    quiet = (1 - t / t.mean(-1, keepdim=True).clamp_min(1e-20)).relu()
    spill = ((edit.square().sum(-1) * quiet).sum(-1) / power).sqrt()
    orthogonal = (residual.square().sum((-2, -1)) / power).sqrt()
    return torch.stack((gain, orthogonal, spill), -1)
