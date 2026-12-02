from contextlib import contextmanager
from types import SimpleNamespace

import torch
from torch import nn

from particle_slider_merging.projections import install_routed_union


class Branch(nn.Module):
    def __init__(self, host, bank):
        super().__init__()
        self.scale = 0.75
        self.multiplier = 1.
        object.__setattr__(self, "_particles", bank)
        self.up = nn.Linear(3, 3)
        self.org_forward = host.forward
        host.forward = self.forward

    def forward(self, x):
        base = self.org_forward(x)
        if not self.multiplier:
            return base
        z = torch.softmax(x @ self._particles.T, -1) @ self._particles
        return base + self.up(z) * (self.scale * self.multiplier)


class Slider(nn.Module):
    def __init__(self, host):
        super().__init__()
        self.particles = nn.Parameter(torch.randn(5, 3))
        self.branches = nn.ModuleList([Branch(host, self.particles)])

    @contextmanager
    def scaled(self, scale):
        branch = self.branches[0]
        before = branch.multiplier
        branch.multiplier = scale
        try:
            yield
        finally:
            branch.multiplier = before


def test_same_input_signed_union_and_scoped_zero_restore():
    torch.manual_seed(73)
    host = nn.Linear(3, 3)
    base = host.forward
    first, second = Slider(host), Slider(nn.Linear(3, 3))
    network = SimpleNamespace(weights=list(first.parameters()), particles=first.particles,
                              _scale_context=first.scaled)
    session = SimpleNamespace(binding=SimpleNamespace(network=network))
    packets = [{"network": {f"weights.{i}": p.clone() for i, p in enumerate(s.parameters())}}
               for s in (first, second)]
    x = torch.randn(7, 3)
    before, original = host(x), first.branches[0].org_forward
    second_delta = second.branches[0](x) - second.branches[0].org_forward(x)
    summed = -1.5 * (before - base(x)) + .75 * second_delta
    undo = install_routed_union(session, packets, [-1.5, .75])
    try:
        for scale in (1., .25, 0., -2.):
            with first.scaled(scale):
                torch.testing.assert_close(host(x), base(x) + scale * summed)
                if scale == 0.:
                    assert torch.equal(host(x), base(x))
    finally:
        undo()
    assert first.branches[0].org_forward == original
    assert torch.equal(host(x), before)
