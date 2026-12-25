"""Synthetic recovery, false-positive and indistinguishable-intent tests on CUDA.

Use variable output widths, nonlinear branch routing and a nonlinear final
readout. The paired teacher contains the clean change in one problem and both
the clean and learned nuisance in a second. Score the second twice to expose
the impossibility of inferring user intent from identical observations.
"""

import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from torch import nn

from research.probes.keep_scene.isolation.universal.surgery.response import (
    Surgery,
    components,
)

DEV = "cuda:0"


class Branch(nn.Module):
    def __init__(self, width, rank, hidden, output):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False, device=DEV)
        self.up = nn.Linear(rank, hidden, bias=False, device=DEV)
        self.read = nn.Linear(hidden, output, bias=False, device=DEV)

    def forward(self, x, axes=None):
        h = self.down(x).tanh()
        if axes is not None:
            h = h * axes
        return self.read(self.up(h))


class Host(nn.Module):
    def __init__(self, rank, split):
        super().__init__()
        self.branches = nn.ModuleList(
            [Branch(16, rank, 24 + (i % 3) * 8, 16) for i in range(8)]
        )
        self.register_buffer("axes", (torch.arange(rank, device=DEV) % 2).float())
        self.split = split
        self.requires_grad_(False)

    def forward(self, x, clean=False):
        # The clean response needs either whole branches or directions inside
        # every branch. The solver has no access to the planted masks.
        size = 4 if self.split and clean else 8
        mask = self.axes if clean and not self.split else None
        parts = [b(x, mask) for b in self.branches[:size]]
        return x * 0.4 + torch.tanh(torch.stack(parts).sum(0))


def assess(y, x, target):
    desired = target - x
    gain, orth = components(y - x, desired) / desired.norm().clamp_min(1.0e-12)
    return torch.stack((gain, orth, orth / gain.abs().clamp_min(1.0e-4)))


@torch.no_grad()
def test(seed, split, rank, teacher):
    torch.manual_seed(seed)
    net = Host(rank, split)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    x = torch.randn((40, 23, 16), device=DEV)
    n = x * 0.4
    clean = net(x, clean=True)
    both = net(x)
    # Use a fresh forward at the actual row shape to avoid misleading
    # numerical residuals caused by different GEMM tilings on exact controls.
    session = Surgery(net)
    for i in range(12):
        positive = net(x[i], clean=(teacher == "clean"))
        session.probe(
            lambda i=i: net(x[i]), n[i], positive, group=i, position=i % 3 / 3
        )
    assert not any(v.requires_grad for v in net.parameters())
    assert all(v.grad is None for v in net.parameters())
    solved = session.solve(diagnostic=True)
    assert not any(v.requires_grad for v in solved.values())
    session.apply(solved["paired"])
    expected = net(x)
    session.apply(solved["paired-push"])
    session.apply(solved["paired"])
    assert torch.equal(expected, net(x))
    session.restore()
    assert all(torch.equal(before[k], v) for k, v in net.state_dict().items())
    assert torch.equal(both, net(x))
    scores = {}
    for name in ("raw", "paired-half", "paired", "paired-push"):
        if name != "raw":
            session.apply(solved[name])
        z = net(x)
        t = slice(12, None)
        scores[name] = torch.stack(
            [assess(z[t], n[t], clean[t]), assess(z[t], n[t], both[t])]
        )
        assert torch.isfinite(scores[name]).all()
    if teacher == "both":
        # A solver preserving a teacher that already agrees with the old file
        # must not suppress the requested shape change.
        assert (scores["paired"][1] - scores["raw"][1]).abs().max() < 5e-4
    return scores, session.report


def run(seeds):
    assert (
        torch.cuda.device_count() == 1 and torch.are_deterministic_algorithms_enabled()
    )
    start = monotonic()
    report = {
        "seed": seeds,
        "axes": ["clean_goal", "full_goal"],
        "columns": [
            "signed_gain",
            "orthogonal_rms_relative_to_goal",
            "orthogonal_after_matching_gain",
        ],
        "rows": [],
        "summaries": {},
    }
    for split, rank in [(True, 16), (False, 8)]:
        for teacher in ["clean", "both"]:
            values = []
            label = f"{'branch' if split else 'mixed'}-{teacher}"
            for seed in seeds:
                scores, solve = test(seed, split, rank, teacher)
                report["rows"].append(
                    {
                        "problem": label,
                        "seed": seed,
                        "scores": {k: v.tolist() for k, v in scores.items()},
                        "solve": solve,
                    }
                )
                values.append(torch.stack(list(scores.values())))
            avg = torch.stack(values).mean(0)
            report["summaries"][label] = dict(zip(scores, avg.tolist(), strict=True))
            print("toy", label, report["summaries"][label])
    torch.cuda.synchronize()
    report["seconds"] = monotonic() - start
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=6)
    args = parser.parse_args()
    assert args.seeds > 0
    args.out.parent.mkdir(exist_ok=True, parents=True)
    torch.use_deterministic_algorithms(True)
    data = run(list(range(1291, 1291 + args.seeds)))
    args.out.write_text(json.dumps(data, indent=1, allow_nan=False))
