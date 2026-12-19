"""R7-224: a capability-budgeted strength increases held-out behavior gain yet misses a second capability."""

import pytest
import torch
from torch import nn
from torch.nn.functional import normalize

from particle_sliders.alpha_search import AlphaObservation, search_alpha
from particle_sliders.candidate_failure import FileRecord
from particle_sliders.native_lora import LoRANetwork

pytestmark = pytest.mark.research
SEEDS = range(5)
GRID = (0., 0.25, 0.5, 0.75, 1., 1.25, 1.5, 2.)
DEFAULT = 0.5
BUDGET = 0.10
GAIN_MARGIN = 0.10
MAX_RANDOM_GAIN = 0.20
REQUIRED_SEEDS = 4


@torch.no_grad()
def experiment(seed, checkpoint_path):
    torch.manual_seed(seed)
    width = 256
    host = nn.Linear(1, width)
    network = LoRANetwork(host, rank=1, alpha=1, target_plan=[("response", host)])
    branch = network.unet_loras[0]
    basis = torch.linalg.qr(torch.randn(width, 3)).Q
    behavior, protected, unseen = basis.T
    teacher = behavior + 0.25 * protected + 0.70 * unseen
    train = torch.rand(128, 1) + 0.5
    features = branch.lora_down(train)
    branch.lora_up.weight.copy_(torch.linalg.lstsq(features, train * teacher, driver="gels").solution.T)
    torch.save(network.state_dict(), checkpoint_path)
    checkpoint = FileRecord.from_path(checkpoint_path)
    calibration, held = (torch.rand(64, 1) + 0.5 for _ in range(2))
    branch.multiplier = 0
    off_cal, off_held = host(calibration), host(held)

    def displacement(x, off, alpha):
        network.set_lora_slider(alpha)
        with network:
            return host(x) - off

    def protected_loss(delta):
        return float((delta @ protected).square().mean())

    # Budget is an eligibility criterion for this experiment. The shipped search
    # ranks eligible points by intended effect only. Integrity is a separate flag.
    eligible = [a for a in GRID if protected_loss(displacement(calibration, off_cal, a)) <= BUDGET]
    case_ids = [str(i) for i in range(len(calibration))]

    def evaluate(alpha):
        gains = displacement(calibration, off_cal, alpha) @ behavior
        return {case: AlphaObservation(0., float(gain), "pass") for case, gain in zip(case_ids, gains)}

    result = search_alpha(checkpoint=checkpoint, case_ids=case_ids, alphas=eligible,
                          evaluate=evaluate, refinement_rounds=0)
    pick = result.best[0].alpha
    effect = displacement(held, off_held, pick)
    fixed = displacement(held, off_held, DEFAULT)
    zero = displacement(held, off_held, 0.)
    # Realize the matched-norm random adapter only after evaluating the frozen trained RAW.
    norm = branch.lora_up.weight.norm()
    branch.lora_up.weight.copy_(normalize(torch.randn_like(branch.lora_up.weight), dim=0) * norm)
    random_gain = float((displacement(held, off_held, pick) @ behavior).mean())
    return dict(seed=seed, pick=pick, gain=float((effect @ behavior).mean()),
                fixed_gain=float((fixed @ behavior).mean()), protected_loss=protected_loss(effect),
                unseen_loss=float((effect @ unseen).square().mean()), random_gain=random_gain,
                off_exact=bool((zero == 0).all()))


def test_frontier_and_held_out_capability(tmp_path, report):
    rows = [experiment(seed, tmp_path / f"adapter-{seed}.pt") for seed in SEEDS]
    report("R7-224", rows)
    assert all(r["off_exact"] for r in rows)
    assert sum(r["gain"] - r["fixed_gain"] >= GAIN_MARGIN and r["protected_loss"] <= BUDGET
               for r in rows) >= REQUIRED_SEEDS
    assert sum(r["unseen_loss"] > BUDGET for r in rows) >= REQUIRED_SEEDS
    assert all(abs(r["random_gain"]) <= MAX_RANDOM_GAIN for r in rows)
