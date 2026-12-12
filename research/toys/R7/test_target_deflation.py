"""R7-254: four fit-only nuisance estimates reduce held-out adapter leakage when removed from frozen targets."""

import pytest
import torch
from torch import nn

from particle_sliders.native_lora import LoRAModule
from particle_sliders.teachers import lm_pair_odd_sub_e

pytestmark = pytest.mark.research
SEEDS = range(5)
MAX_LEAK_FRACTION = 0.5
MIN_GAIN_FRACTION = 0.9
NULL_TOLERANCE = 1e-6
RANDOM_LEAK_TOLERANCE = 0.1
REQUIRED_SEEDS = 4
METHODS = ("diagnosed", "common_mean", "sharp", "contrast_covariance")


def estimates(task, nuisance):
    width = len(task)
    noise = lambda: 0.10 * torch.randn(256, width, dtype=task.dtype)
    # Independent calibration probes: matched nuisance-on/off differences, a
    # shared mean across balanced poles, and the dominant protected-response curvature.
    diagnosed = (nuisance + noise() - noise()).mean(0)
    common = torch.cat([nuisance + task + noise(), nuisance - task + noise()]).mean(0)
    protected = torch.randn(256, 1, dtype=task.dtype) * nuisance + noise()
    sharp = torch.linalg.eigh(protected.T @ protected).eigenvectors[:, -1]
    # CCS keeps high target-vs-background variance. Here a single *discarded*
    # direction has large background-only variance; remove it from frozen targets.
    concept = torch.randn(256, 1, dtype=task.dtype) * task + noise()
    difference = concept.T @ concept - protected.T @ protected
    discarded = torch.linalg.eigh(difference).eigenvectors[:, 0]
    return dict(diagnosed=diagnosed, common_mean=common, sharp=sharp,
                contrast_covariance=discarded, random=torch.randn_like(task))


@torch.no_grad()
def experiment(seed):
    torch.manual_seed(seed)
    width = 96
    basis = torch.linalg.qr(torch.randn(width, 2, dtype=torch.float64)).Q
    task, nuisance = basis.T
    axes = estimates(task, nuisance)
    train, held = (torch.randn(128, 1, dtype=task.dtype) for _ in range(2))
    host = nn.Linear(1, width, bias=False).double()
    adapter = LoRAModule("response", host, lora_dim=1, alpha=1).double()
    off = host(held)
    adapter.apply_to()
    features = adapter.lora_down(train)

    def fit(targets):
        weight = torch.linalg.lstsq(features, targets, driver="gels").solution.T
        adapter.lora_up.weight.copy_(weight)
        # Held-out slope of the realized ON-OFF effect per unit signed input.
        slope = (held.T @ (host(held) - off)).squeeze() / held.square().sum()
        return weight.clone(), float(slope @ task), abs(float(slope @ nuisance))

    def clean_pairs(axis, targets):
        center = torch.zeros_like(task)
        return torch.stack([lm_pair_odd_sub_e(y, -y, center, axis, slider_dir=task)[0]
                            for y in targets])

    clean = train * task
    dirty = clean + 0.75 * train * nuisance
    _, gain, leak = fit(dirty)
    true_clean, _, _ = fit(clean)
    row = dict(seed=seed, plain_gain=gain, plain_leak=leak)
    for method, axis in axes.items():
        weights, _, _ = fit(clean_pairs(axis, clean))
        _, gain, leak = fit(clean_pairs(axis, dirty))
        row[method] = dict(gain=gain, leak=leak, null_max_error=float((weights - true_clean).abs().max()))
    return row


def test_teacher_only_deflation(report):
    rows = [experiment(s) for s in SEEDS]
    report("R7-254", rows)
    assert all(abs(r["plain_gain"] - 1.0) <= NULL_TOLERANCE
               and abs(r["plain_leak"] - 0.75) <= NULL_TOLERANCE for r in rows)
    for method in METHODS:
        assert all(r[method]["null_max_error"] <= NULL_TOLERANCE for r in rows)
        assert sum(r[method]["leak"] <= MAX_LEAK_FRACTION * r["plain_leak"]
                   and r[method]["gain"] >= MIN_GAIN_FRACTION * r["plain_gain"]
                   for r in rows) >= REQUIRED_SEEDS
    assert all(abs(r["random"]["leak"] - r["plain_leak"]) <= RANDOM_LEAK_TOLERANCE for r in rows)
