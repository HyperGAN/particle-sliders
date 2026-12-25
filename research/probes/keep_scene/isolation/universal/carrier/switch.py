"""A nonlinear, two-offset switch inside the stock 20→384→384→384→16 mixer.

Use 15 down coordinates for content and one discriminant input. The particle
coordinates keep their original meaning. Reserve 2, 1 and 58 hidden neurons
in the successive stages. The remaining neurons can keep nonlinear content.
"""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Layout:
    width: int = 384
    content: int = 14

    @property
    def atoms(self):
        return self.width - 4 * self.content - 2


SPEC = Layout()
LEAK = 0.2


def linear(x, w, b):
    return x @ w.mT + b


def leaky(x):
    return torch.nn.functional.leaky_relu(x, negative_slope=LEAK)


def pulse(score, slope):
    return (0.5 + slope * (score - 0.5)).clamp(0, 1)


def _validate(seq):
    dims = [20, SPEC.width, SPEC.width, SPEC.width, 16]
    if len(seq) != 7 or not all(
        isinstance(seq[k], nn.LeakyReLU) and seq[k].negative_slope == LEAK
        for k in (1, 3, 5)
    ):
        raise ValueError("Expected the original three hidden LeakyReLU stages")
    for i in range(4):
        if seq[2 * i].weight.shape != (dims[i + 1], dims[i]):
            raise ValueError("Unexpected shared mixer shape")
    if not all(p.is_cuda and p.dtype == torch.float32 for p in seq.parameters()):
        raise ValueError("The mixer must be on CUDA in float32")


@torch.no_grad()
def install(seq, *, first, second, last, out, envelope, slope):
    """Keep the learned hidden map while closing it outside its operating region.

    Let a be the final hidden preactivation, C the output matrix, b its
    intercept. When a large negative shift closes every positive hinge,
    leaky ReLU leaves the affine continuation q = leak * C a + b. Four
    signed rectifiers per channel cancel this continuation only when closed.
    Two unused output coordinates then expose 1-g and g to up.weight.
    """
    _validate(seq)
    n = SPEC.content
    k = SPEC.atoms
    d, m = envelope
    a = LEAK
    w1, b1 = first
    w2, b2 = second
    w3, b3 = last
    c, b = out
    if not (
        w1.shape == (382, 20)
        and w2.shape == (383, 382)
        and w3.shape == (k, 383)
        and c.shape == (n, k)
        and d.shape == (k,)
        and m.shape == (n,)
        and slope > 0
    ):
        raise ValueError("Incompatible compressed content map")
    for p in seq.parameters():
        p.zero_()
    s1, s2, s3, s4 = (seq[i] for i in (0, 2, 4, 6))
    s1.weight[:-2].copy_(w1)
    s1.bias[:-2].copy_(b1)
    # L(u)-L(u-1) = leak + (1-leak)*clip(u,0,1).
    s1.weight[-2:, 15] = slope
    s1.bias[-2] = 0.5 - slope * 0.5
    s1.bias[-1] = -0.5 - slope * 0.5
    s2.weight[:-1, :-2].copy_(w2)
    s2.bias[:-1].copy_(b2)
    s2.weight[-1, -2] = 1 / (1 - a)
    s2.weight[-1, -1] = -1 / (1 - a)
    s2.bias[-1] = -a / (1 - a)
    s3.weight[:k, :-1].copy_(w3)
    s3.weight[:k, -1].copy_(-d)
    s3.bias[:k].copy_(b3)
    # Signed copies of q around the symmetric offset m*(1-2g).
    qw = a * (c @ w3)
    qb = a * (c @ b3) + b
    eye = torch.eye(n, device=c.device)
    for j, (sign, coeff) in enumerate(
        ((1, 0.5), (-1, -0.5), (1, -1 / (1 + a)), (-1, 1 / (1 + a)))
    ):
        ids = slice(k + j * n, k + (j + 1) * n)
        s3.weight[ids, :-1].copy_(sign * qw)
        s3.bias[ids].copy_(sign * qb)
        if j < 2:
            s3.weight[ids, -1].copy_(-2 * m)
            s3.bias[ids].add_(m)
        s4.weight[:n, ids].copy_(eye * (coeff / (1 - a)))
    s3.weight[-2, -1] = -1
    s3.bias[-2] = 1
    s3.weight[-1, -1] = 1
    s4.weight[:n, :k].copy_(c)
    s4.bias[:n].copy_(b)
    s4.weight[:n, -1].copy_(a * (c @ d))
    s4.weight[-2, -2] = 1
    s4.weight[-1, -1] = 1


def range_for(pre, out, multiplier=2.5):
    q = LEAK * (pre @ out[0].mT) + out[1]
    return (
        multiplier * pre.abs().amax(0).clamp_min(1e-4),
        multiplier * q.abs().amax(0).clamp_min(1e-4),
    )


def reference(x, *, first, second, last, out, envelope, slope):
    """Independent direct evaluation of the intended piecewise function."""
    g = pulse(x[:, 15:16], slope)
    a = linear(leaky(linear(leaky(linear(x, *first)), *second)), *last)
    d, m = envelope
    q = LEAK * (a @ out[0].mT) + out[1]
    center = m * (1 - 2 * g)
    tail = 0.5 * ((center + q).relu() - (center - q).relu())
    return torch.cat(
        [tail + (1 - LEAK) * ((a - g * d).relu() @ out[0].mT), 1 - g, g], 1
    )


@torch.no_grad()
def validate(seq):
    """Check leaky cancellation, the transition, and both homogeneous columns."""
    _validate(seq)
    device = seq[0].weight.device
    gen = torch.Generator(device=device).manual_seed(632)

    def r(*shape):
        return torch.randn(*shape, generator=gen, device=device)

    def block(a, b):
        return r(b, a) / a**0.5, r(b) * 0.2

    x = r(2048, 20)
    x[:768, 15] = 0.0
    x[768:1536, 15] = 1.0
    x[1536:, 15] = torch.linspace(0.493, 0.507, 512, device=device)
    first = block(20, 382)
    first[0][:, 15] = 0.0
    second = block(382, 383)
    last = block(383, SPEC.atoms)
    out = block(SPEC.atoms, SPEC.content)
    pre = linear(leaky(linear(leaky(linear(x, *first)), *second)), *last)
    kwargs = {
        "first": first,
        "second": second,
        "last": last,
        "out": out,
        "envelope": range_for(pre, out),
        "slope": 128.0,
    }
    install(seq, **kwargs)
    got = seq(x)
    expected = reference(x, **kwargs)
    err = (got - expected).abs().max()
    on = (got[:768, :14] - linear(leaky(pre[:768]), *out)).abs().max()
    off = got[768:1536, :14].abs().max()
    if max(err, on, off) > 3.0e-4:
        raise RuntimeError(f"Switch algebra mismatch {err} {on} {off}")
    return {
        "maximum_error": float(err),
        "open_error": float(on),
        "closed_error": float(off),
    }
