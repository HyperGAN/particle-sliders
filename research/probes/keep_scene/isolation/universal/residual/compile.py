"""A pair of state-dependent affine maps inside the standard Joint2 generator.

Down supplies 14 content coordinates, one spare and a discriminant. The bank
encodes a smooth copy of the discriminant with either sign, plus a constant
branch type. Use one of two complementary sets of features in a dual branch.
Other branches retain 15 content dimensions and one late intercept.
"""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Split:
    width: int = 7
    threshold: float = 0.5
    slope: float = 28.0
    cap: float = 14.0

    def __post_init__(self):
        if not 0 < self.width < 14 or min(self.slope, self.cap) <= 0:
            raise ValueError("Expected two nonempty projections and a positive slope")

    def signed(self, h):
        return (self.threshold - h[..., 15:16]) * self.slope

    def reference(self, h, dual):
        """Independent reference, including the transition band."""
        s = self.signed(h)
        one = torch.ones_like(s)
        tail = self.cap * torch.tanh(s / self.cap) * (-1 if dual else 1)
        val = torch.cat((h[..., :14], h[..., 14:15] + (one if dual else 0.0), one), -1)
        shift = torch.cat(
            (
                s.expand(*s.shape[:-1], self.width),
                tail.expand(*s.shape[:-1], 15 - self.width),
                s,
            ),
            -1,
        )
        return ((shift + val).relu() - (shift - val).relu()) * 0.5


def validate(net, inputs, outputs):
    if not (
        len(net) == 7
        and net[0].in_features == inputs
        and net[-1].out_features == outputs
        and all(
            isinstance(net[i], nn.LeakyReLU) and net[i].negative_slope == 0.2
            for i in (1, 3, 5)
        )
    ):
        raise ValueError("Expected the existing Joint2 MLP geometry")
    for p in net.parameters():
        assert p.is_cuda and p.dtype == torch.float32
        p.zero_()


@torch.no_grad()
def bank(particles):
    # Repeated square corners give independent two-way softmaxes in the
    # first two coordinates. The other coordinates are unused.
    assert particles.shape == (256, 4) and particles.is_cuda
    p = torch.tensor(
        [[1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]], device=particles.device
    )
    particles.zero_()
    particles[:, :2].copy_(p.repeat(64, 1))


@torch.no_grad()
def router(seq, split, dual):
    """Encode z0=tanh(sign*s/cap), z1=1 or -1 using ordinary routing."""
    validate(seq, 16, 4)
    sign = -1 if dual else 1
    seq[0].weight[0, 15] = 1
    seq[0].weight[1, 15] = -1
    for idx in (2, 4):
        seq[idx].weight[0, 0] = seq[idx].weight[1, 1] = 1 / 1.2
        seq[idx].weight[0, 1] = seq[idx].weight[1, 0] = -1 / 1.2
    # The native routing scores include a division by sqrt(4).
    factor = sign * 2 * split.slope / split.cap
    seq[6].weight[0, 0] = -factor / 1.2
    seq[6].weight[0, 1] = factor / 1.2
    seq[6].bias[0] = factor * split.threshold
    seq[6].bias[1] = sign * 32.0


@torch.no_grad()
def shared(seq, split):
    """Represent half the difference of two rectifiers with the leaky net.

    Column 14 receives the early intercept in dual mode. Column 15 is always
    the late intercept. In a dual projection the input column 14 is zero.
    """
    validate(seq, 20, 16)
    a = 0.2
    for k in range(16):
        for u, v in enumerate((1.0, -1.0, 1.0, -1.0)):
            j = k + u * 16
            if k < 15:
                seq[0].weight[j, k] = v
            else:
                seq[0].bias[j] = v
            if k == 14:
                seq[0].weight[j, 17] = -v / 2
                seq[0].bias[j] = v / 2
            if u < 2:
                if split.width <= k < 15:
                    seq[0].weight[j, 16] = split.cap
                else:
                    seq[0].weight[j, 15] = -split.slope
                    seq[0].bias[j] += split.threshold * split.slope
            q = v * (1 if u < 2 else -2 * a / (1 + a)) / (2 * (1 - a))
            seq[2].weight[k, j] = q
            seq[2].weight[k + 16, j] = -q
        for idx in (4, 6):
            seq[idx].weight[k, k] = 1 / (1 + a)
            seq[idx].weight[k, k + 16] = -1 / (1 + a)
        seq[4].weight[k + 16, k] = -1 / (1 + a)
        seq[4].weight[k + 16, k + 16] = 1 / (1 + a)


@torch.no_grad()
def configure(net, branches, spec, dual):
    shared(net.net.net, spec)
    bank(net.particles)
    mode = set(dual)
    assert mode <= set(range(len(branches)))
    for j, b in enumerate(branches):
        router(b.router, spec, j in mode)


@torch.no_grad()
def check(net, branches, spec, dual):
    """Use the host's own routed() implementation, including its softmax."""
    gen = torch.Generator(device=net.particles.device).manual_seed(5941)
    x = torch.randn(4096, 16, device=net.particles.device, generator=gen)
    x[:100, 15] = torch.linspace(0.45, 0.55, 100, device=x.device)
    x[100:200, 15] = 0.5
    err = []
    for j in (0, next(iter(dual))):
        got = branches[j].routed(x, net.particles)
        want = spec.reference(x, j in dual)
        e = (got - want).abs().max()
        err.append(float(e))
        assert e < 1.0e-4, (e, j)
    return err
