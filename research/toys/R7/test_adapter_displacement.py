"""R7-242: a first-order readout of fitted LoRA deltas predicts small changes through a saturating host."""

import pytest
import torch
from torch import nn
from torch.nn.functional import cosine_similarity

from particle_sliders.native_lora import LoRAModule, apply_continuous_lora_scale

pytestmark = pytest.mark.research
SEEDS = range(5)
SCALES = (0.125, 0.25, 1.0, 2.0)
MAX_SMALL_ERROR = 0.10
MAX_SUM_ERROR = 0.15
MAX_WRONG_COSINE = 0.20
REQUIRED_GROWTH = 4


class ScaleAwareAdapter(LoRAModule):
    # The continuous helper recognizes PEFT's lora_A attribute. Expose the actual
    # native down factor via that name so it sets LoRAModule's existing multiplier.
    @property
    def lora_A(self):
        return self.lora_down


def relative(prediction, realization):
    return float((prediction - realization).norm() / realization.norm())


@torch.no_grad()
def experiment(seed):
    torch.manual_seed(seed)
    width = 256
    train = torch.rand(256, 1) + 0.5
    held = torch.rand(256, 1) + 0.5
    host = nn.Linear(1, width)
    host.weight.mul_(0.1)
    host.bias.fill_(0.1)
    baseline = host(held)
    adapters = []
    effects = []
    for name in ("first", "second"):
        # Attach in series so the linear host accumulates both deltas before tanh.
        adapter = ScaleAwareAdapter(name, host, lora_dim=1, alpha=1)
        adapter.apply_to()
        teacher = train * (0.28 * torch.randn(width))
        down = adapter.lora_down(train)
        adapter.lora_up.weight.copy_(torch.linalg.lstsq(down, teacher, driver="gels").solution.T)
        effects.append(adapter.lora_up(adapter.lora_down(held)))
        adapters.append(adapter)

    def realized(a, b):
        for adapter, scale in zip(adapters, (a, b)):
            assert apply_continuous_lora_scale(adapter, scale) == 1
        return (host(held).tanh() - baseline.tanh()).mean(0)

    derivative = 1 - baseline.tanh().square()
    predictions = [(derivative * delta).mean(0) for delta in effects]
    errors = [relative(s * predictions[0], realized(s, 0.)) for s in SCALES]
    combined = relative(0.25 * sum(predictions), realized(0.25, 0.25))
    wrong = float(cosine_similarity(predictions[1], realized(0.25, 0.), dim=0))
    return dict(seed=seed, scales=SCALES, error=errors, sum_error=combined,
                wrong_cosine=wrong, zero_norm=float(realized(0., 0.).norm()))


def test_scale_and_composition(report):
    rows = [experiment(s) for s in SEEDS]
    report("R7-242", rows)
    assert all(r["zero_norm"] == 0 for r in rows)
    assert all(max(r["error"][:2]) <= MAX_SMALL_ERROR for r in rows)
    assert sum(all(a < b for a, b in zip(r["error"], r["error"][1:])) for r in rows) >= REQUIRED_GROWTH
    assert all(r["sum_error"] <= MAX_SUM_ERROR for r in rows)
    assert all(abs(r["wrong_cosine"]) <= MAX_WRONG_COSINE for r in rows)
