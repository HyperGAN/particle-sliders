"""R6-311: averaging preserves more specialist gain than full summation on this receiver."""
from statistics import mean

import pytest
import torch
from particle_slider_merging.lora import merge

from merge_fixture import Receiver, SEEDS, dense_factors, merge_factors, record

pytestmark = pytest.mark.research
EXACT_ERROR = 1e-6
MIN_WINS = 4
CONTROL_MARGIN = 0.02
NULL_LIMIT = 0.1


def average(merge, root, receiver):
    return merge_factors(merge, root, receiver.factors, 1.0)


def arbitration(deltas):
    trimmed = torch.zeros_like(deltas)
    for dst, src in zip(trimmed, deltas, strict=True):
        indices = src.abs().flatten().topk(round(src.numel() * 0.2)).indices
        dst.flatten()[indices] = src.flatten()[indices]
    elected = trimmed.sum(0).sign()
    aligned = torch.where(trimmed * elected > 0, trimmed, 0)
    # Contribute the disjoint mean using per-source factors at strength 1/k.
    return len(deltas) * aligned / (aligned != 0).sum(0).clamp_min(1)


def test_retained_gain(tmp_path):
    rows = []
    for seed in SEEDS:
        host = Receiver(seed)
        rng = torch.Generator().manual_seed(3200 + seed)
        deltas = torch.stack([up @ down for up, down in host.factors])
        up, down = average(merge, tmp_path, host)
        exact_error = (up @ down - deltas.mean(0)).abs().max().item()
        nulls = []
        for up_src, down_src in host.factors:
            a = torch.randn(down_src.shape, generator=rng)
            b = torch.randn(up_src.shape, generator=rng)
            nulls.append((b * ((up_src @ down_src).norm() / (b @ a).norm()), a))
        dare = deltas * (torch.rand(deltas.shape, generator=rng) >= 0.5) * 2
        arms = {"sum": (host.factors, len(deltas)), "ties": (dense_factors(arbitration(deltas)), 1),
                "dare": (dense_factors(dare), 1), "random": (nulls, 1)}
        row = {"seed": seed, "average": host.retention(up @ down), "exact_error": exact_error}
        for name, (factors, gamma) in arms.items():
            up, down = merge_factors(merge, tmp_path, factors, gamma)
            row[name] = host.retention(up @ down)
        rows.append(row)
    record("R6-311", rows)
    means = {arm: mean(mean(r[arm]) for r in rows) for arm in ("average", "sum", "ties", "dare")}
    assert max(r["exact_error"] for r in rows) <= EXACT_ERROR
    assert sum(mean(r["average"]) > mean(r["sum"]) for r in rows) >= MIN_WINS
    assert means["average"] > means["sum"]
    assert max(means["ties"], means["dare"]) <= means["average"] + CONTROL_MARGIN
    assert max(max(r["random"]) for r in rows) < NULL_LIMIT

