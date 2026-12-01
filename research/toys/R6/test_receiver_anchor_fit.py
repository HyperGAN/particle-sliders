"""R6-282: downstream compact fits retain more of the ensemble on receiver activations."""
import pytest
import torch
from particle_slider_merging import Budget, fit_branch, retention
from particle_sliders.routed_mixer import Branch

from merge_fixture import SEEDS, record

pytestmark = pytest.mark.research
NO_DEPTH_TOLERANCE = 1e-6
MIN_IMPROVEMENT = 0.02
MIN_WINS = 4
UNTOUCHED_TOLERANCE = 0.005


@torch.no_grad()
def compare(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6400 + seed)
        sources = [Branch(16, 16) for _ in range(2)]
        for branch in sources:
            branch.up.weight.normal_(std=0.3)
        clouds = [torch.randn(16, 4) for _ in sources]
        book = torch.cat(clouds)[::8].contiguous()
        train, held = torch.randn(256, 16), torch.randn(128, 16)
        # The host's lower projection transmits a directed input domain. One
        # installed lower rank-one adapter reflects its dominant direction.
        axis = torch.randn(16)
        axis /= axis.norm()
        train += 14 * axis
        held += 14 * axis
        lower = torch.eye(16) + 0.05 * torch.randn(16, 16)
        edit = -2 * torch.outer(lower @ axis, axis)

        def project(x):
            return [src.down(x) for src in sources]

        def score(train_x, held_x):
            _, moments, _ = fit_branch(sources, clouds, [1., -0.6], book, project(train_x),
                                        project(held_x), Budget.for_count(2))
            return retention(moments, 1.).item()

        def pair(has_lower, lower_delta):
            if has_lower:
                base = train @ lower.T
                receiver = train @ (lower + lower_delta).T
                evaluation = held @ (lower + lower_delta).T
            else:
                base, receiver, evaluation = train, train, held
            return score(base, evaluation), score(receiver, evaluation)

        base, receiver = pair(True, edit)
        no_depth = pair(False, edit)
        untouched = pair(True, torch.zeros_like(edit))
        return dict(seed=seed, base=base, receiver=receiver,
                    no_depth_difference=abs(no_depth[1] - no_depth[0]),
                    untouched_difference=abs(untouched[1] - untouched[0]))


def test_receiver_fit():
    rows = [compare(seed) for seed in SEEDS]
    record("R6-282", rows)
    assert max(r["no_depth_difference"] for r in rows) <= NO_DEPTH_TOLERANCE
    assert sum(r["receiver"] - r["base"] >= MIN_IMPROVEMENT for r in rows) >= MIN_WINS
    assert max(r["untouched_difference"] for r in rows) <= UNTOUCHED_TOLERANCE

