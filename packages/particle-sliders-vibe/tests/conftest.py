"""Tiny CPU projection bank with a measurable, systematic collateral component."""

from types import SimpleNamespace

import pytest


@pytest.fixture
def projection_game():
    torch = pytest.importorskip("torch")
    with torch.random.fork_rng(devices=[]):
        net = torch.nn.Module()
        net.down = torch.nn.Linear(2, 2, bias=False)
        net.up = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        net.down.weight.copy_(torch.eye(2))
        net.up.weight.copy_(torch.tensor([[1., 0.], [.5, .5]]))
    rows = []
    for i in range(12):
        x = torch.tensor([[1. + i / 12, .25 + i / 16]])
        rows.append(SimpleNamespace(x=x, neutral=torch.zeros_like(x), target=x * torch.tensor([[1., 0.]])))
    backend = SimpleNamespace(generated=lambda row: net.up(net.down(row.x)))
    return SimpleNamespace(network=net, rows=rows, backend=backend)


@pytest.fixture
def v2_proof(projection_game):
    from particle_sliders.export_v2 import export_weights

    with export_weights(projection_game) as proof:
        return proof
