"""A1-387. A lower teacher matte floor improves foreground recovery primarily at low student capacity.

The Anima target is defined on a spatial velocity field. This synthetic field
has a known foreground vector and the same per-example weighting and norm
refund as the historical experiment. Its student is an ordinary MLP.
"""

import json
import os
from pathlib import Path
from statistics import fmean

import pytest
import torch

pytestmark = pytest.mark.research

SEEDS = (0, 1, 2, 3, 4)
FLOORS = (0.45, 0.65, 0.80)
WIDTHS = (10, 80)  # Width 80 is the first near-ceiling width in the measured #383 ladder.
UPDATES = 250
NARROW_ENDPOINT = 0.086
ENDPOINT_TOLERANCE = 0.02
MIN_ADJACENT_GAIN = 0.010
MIN_PAIRED_WINS = 4
MAX_WIDE_ABS_GAIN = 0.02
MAX_SHUFFLED_GAIN = 0.02


def field(seed):
    rng = torch.Generator().manual_seed(1000 + seed)
    foreground = torch.randn(8, generator=rng)
    foreground /= foreground.norm()
    background = torch.randn(8, generator=rng)
    background -= (background @ foreground) * foreground
    background /= background.norm()
    centers = torch.randn(6, 4, generator=rng) * 1.2
    coefficients = torch.randn(6, generator=rng)
    spatial = torch.randn(4, generator=rng)

    def components(x):
        gate = torch.sigmoid(2.5 * x[:, 0])
        squared = ((x[:, None, 1:5] - centers[None]) ** 2).sum(-1)
        fg = gate * (torch.exp(-squared / 2) @ coefficients)
        bg = (1 - 0.7 * gate) * (torch.sin(0.7 * x[:, 5:9]) @ spatial + 0.5 * x[:, 9])
        return gate, fg, bg

    data_rng = torch.Generator().manual_seed(2000 + seed)
    train = torch.randn(1024, 10, generator=data_rng)
    test = torch.randn(512, 10, generator=data_rng)
    gate, train_fg, train_bg = components(train)
    test_gate, test_fg, _ = components(test)
    target = train_fg[:, None] * foreground + train_bg[:, None] * background * 1.7
    return train, test, gate, train_fg, test_gate, test_fg, target, foreground


def fit(data, seed, width, floor, *, shuffled=False):
    train, test, gate, train_fg, test_gate, test_fg, target, fg_vector = data
    if floor < 1:
        matte = floor + (1 - floor) * gate
        if shuffled:
            rng = torch.Generator().manual_seed(3000 + seed)
            matte = matte[torch.randperm(len(train), generator=rng)]
        weighted = target * matte[:, None]
        target = weighted * (target.norm() / weighted.norm())
    torch.manual_seed(7000 + seed)
    net = torch.nn.Sequential(torch.nn.Linear(10, width), torch.nn.ReLU(),
                              torch.nn.Linear(width, width), torch.nn.ReLU(), torch.nn.Linear(width, 8))
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    for _ in range(UPDATES):
        loss = ((net(train) - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        predicted = (net(train) @ fg_vector)[gate > 0.8]
        scale = (predicted * train_fg[gate > 0.8]).sum() / predicted.square().sum()
        actual = test_fg[test_gate > 0.8]
        estimate = (net(test) @ fg_vector)[test_gate > 0.8]
        return 1 - ((scale * estimate - actual).square().mean() / actual.square().mean()).item()


def test_floor_by_capacity():
    prior_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        values = {f"w{w}-floor{f}": [] for w in WIDTHS for f in FLOORS}
        values["w10-shuffled045"] = []
        with torch.random.fork_rng(devices=[]):
            for seed in SEEDS:
                data = field(seed)
                for width in WIDTHS:
                    plain = fit(data, seed, width, 1.0)
                    for floor in FLOORS:
                        values[f"w{width}-floor{floor}"].append(fit(data, seed, width, floor) - plain)
                    if width == 10:
                        shuffled = fit(data, seed, width, FLOORS[0], shuffled=True)
                        values["w10-shuffled045"].append(shuffled - plain)
    finally:
        torch.set_num_threads(prior_threads)

    encoded = json.dumps(values, sort_keys=True)
    print("A1_METRICS", encoded)
    if directory := os.environ.get("RESEARCH_METRICS_DIR"):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / "A1-387.json").write_text(encoded + "\n")
    low, mid, high = [values[f"w10-floor{f}"] for f in FLOORS]
    assert abs(fmean(low) - NARROW_ENDPOINT) <= ENDPOINT_TOLERANCE
    assert sum(a > b for a, b in zip(low, high, strict=True)) >= MIN_PAIRED_WINS
    assert fmean(low) - fmean(mid) >= MIN_ADJACENT_GAIN
    assert fmean(mid) - fmean(high) >= MIN_ADJACENT_GAIN
    assert max(abs(fmean(values[f"w80-floor{f}"])) for f in FLOORS) <= MAX_WIDE_ABS_GAIN
    assert fmean(values["w10-shuffled045"]) <= MAX_SHUFFLED_GAIN
