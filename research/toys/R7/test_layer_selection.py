"""R7-221: paired displacement extent picks the useful adapter layer in a two-channel host."""

import pytest
import torch
from torch import nn

from particle_sliders.native_lora import LoRANetwork

pytestmark = pytest.mark.research
SEEDS = range(5)
TARGET_GAIN = 0.9
BEST_FRACTION = 0.9
MEAN_MARGIN = 0.3
REQUIRED_SEEDS = 4


class TwoChannelHost(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(1, 1, bias=False) for _ in range(2)])

    def forward(self, x):
        return sum(layer(x[:, i:i+1]) for i, layer in enumerate(self.layers))


def selectors(off, on):
    # In one dimension the total Euclidean minimum-spanning-tree length is the range.
    delta = on - off
    extent = (delta.amax(0) - delta.amin(0)) / torch.cat([on, off]).std(0)
    separability = delta.mean(0).abs() / (off.std(0) + on.std(0))
    return int(extent.argmax()), int(separability.argmax())


@torch.no_grad()
def gains_by_layer(train, held, signal):
    gains = []
    for index in range(2):
        host = TwoChannelHost()
        target = host.layers[index]
        network = LoRANetwork(host, target_plan=[("candidate", target)], rank=1, alpha=1)
        branch = network.unet_loras[0]
        # The teacher asks for the designated signal channel as an increment to the frozen host.
        # Solve the up factor against actual down features, keeping initialization fixed.
        branch.multiplier = 0
        features = branch.lora_down(train[:, index:index+1])
        solution = torch.linalg.lstsq(features, train[:, signal:signal+1], driver="gels").solution
        branch.lora_up.weight.copy_(solution.T)
        off = host(held)
        network.set_lora_slider(1)
        with network:
            effect = host(held) - off
        ideal = held[:, signal:signal+1]
        gains.append(float(1 - (effect - ideal).square().mean() / ideal.square().mean()))
    return gains


def test_extent_predicts_held_out_gain(report):
    rows = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        off, noise, train, held = (torch.randn(256, 2) for _ in range(4))
        # A consistent nuisance separates the states well but cannot predict the teacher.
        on = off + torch.tensor([0.4, 2.5]) + noise * torch.tensor([1.2, 0.02])
        order = torch.randperm(2)
        signal = int((order == 0).nonzero().item())
        extent, sep = selectors(off[:, order], on[:, order])
        # With a small nuisance and uniformly low variation, both selectors favor signal.
        low = off + torch.tensor([0.4, 0.05]) + noise * torch.tensor([0.03, 0.01])
        low_extent, low_sep = selectors(off[:, order], low[:, order])
        gains = gains_by_layer(train[:, order], held[:, order], signal)
        rows.append(dict(seed=seed, signal=signal, gains=gains, extent=extent, separability=sep,
                         best=max(gains), extent_gain=gains[extent], sep_gain=gains[sep],
                         low_extent=low_extent, low_separability=low_sep))
    report("R7-221", rows)
    assert all(r["gains"][r["signal"]] >= TARGET_GAIN for r in rows)
    assert sum(r["extent_gain"] >= BEST_FRACTION * r["best"] for r in rows) >= REQUIRED_SEEDS
    assert sum(r["extent_gain"] - r["sep_gain"] for r in rows) / len(rows) >= MEAN_MARGIN
    assert sum(r["low_extent"] == r["low_separability"] for r in rows) >= REQUIRED_SEEDS
