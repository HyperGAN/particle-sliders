"""Move measured block errors into two existing output columns per attention.

Assume a component of a residual error survives through nearby blocks. Solve a
regularized least-squares problem across the entire sequence, per hidden channel.
Use measured native residual multipliers and measured mean pulse responses.
No model gradients, transformed sampler or runtime metadata are required.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Fit:
    carry: float = 0.65
    ridge: float = 0.25
    clip: float = 2.0
    gain: float = 1.0

    def __post_init__(self):
        if not (
            0 <= self.carry <= 1 and self.ridge > 0 and self.clip > 0 and self.gain >= 0
        ):
            raise ValueError("Invalid propagation fit")


def differences(x):
    return torch.cat((x[:, :1], x[:, 1:] - x[:, :-1]), 1)


def response(gates, activity, delta):
    """Independent propagated DC changes, [sample, block, hidden]."""
    bias = torch.einsum("nlar,larc->nlac", activity, delta)
    return (gates * bias).sum(2)


@torch.no_grad()
def solve(error, gates, activity, spec, *, chunk=32):
    """Fit the two homogeneous output columns in one joint solve.

    error: desired minus measured hidden mean, [sample,block,channel]
    gates: native pre-residual gates at each attention, [sample,block,site,channel]
    activity: current mean score of homogeneous units, [sample,block,site,mode].
    A mode may be a regular late switch, its complement, or both.
    """
    if not all(x.is_cuda for x in (error, gates, activity)):
        raise ValueError("Expected CUDA residual traces")
    n, l, a, c = gates.shape
    if error.shape != (n, l, c) or activity.shape[:3] != (n, l, a):
        raise ValueError("Inconsistent traces")
    r = activity.size(-1)
    device = error.device
    local = differences(error.double())
    amp = (
        local.square().mean((0, 2))[:, None]
        / gates.double().square().mean((0, 3)).clamp_min(1.0e-20)
    ).sqrt()
    act = activity.double()
    ids = torch.arange(l, device=device)
    lag = ids[:, None] - ids[None]
    op = (spec.carry ** lag.clamp_min(0).double()) * (lag >= 0)
    target = op @ local
    output = torch.empty(l, a, r, c, device=device, dtype=torch.float64)
    for i in range(0, c, chunk):
        ind = slice(i, i + chunk)
        g = gates[..., ind].double()
        # [n,source,site,mode,channel]. A common response direction with
        # stronger residual gain needs a smaller correction.
        h = g[:, :, :, None, :] * act[..., None] * amp[None, :, :, None, None]
        d = g.size(-1)
        design = (
            (op[None, :, :, None, None, None] * h[:, None])
            .reshape(n * l, l * a * r, d)
            .permute(2, 0, 1)
            .contiguous()
        )
        rhs = target[..., ind].reshape(n * l, d).T.contiguous().unsqueeze(-1)
        mat = design.mT @ design
        y = design.mT @ rhs
        diag = mat.diagonal(dim1=-2, dim2=-1)
        prior = diag.mean(-1, keepdim=True).clamp_min(1.0e-20)
        diag.add_(spec.ridge * (0.5 * diag + 0.5 * prior))
        coeff = torch.linalg.solve(mat, y).squeeze(-1)
        output[..., ind] = coeff.T.reshape(l, a, r, d) * amp[:, :, None, None]
    rms = output.square().mean(-1).sqrt()
    upper = spec.clip * amp[:, :, None]
    output.mul_((upper / rms.clamp_min(1.0e-20)).clamp_max(1)[..., None] * spec.gain)
    if not torch.isfinite(output).all():
        raise ValueError("Nonfinite transport coefficient")
    return output.to(error.dtype)
