import pytest
import torch
from torch import nn

from particle_slider_merging.image_projections import install_branches


class Routed(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Linear(3, 2)
        self.up = nn.Linear(2, 2)

    def forward(self, x, particles):
        return self.up(torch.tanh(self.down(x) + particles))


@pytest.mark.parametrize("routed", (False, True))
def test_signed_native_projections_replay_the_independent_rack_and_restore(routed):
    torch.manual_seed(12)
    branches = [Routed() if routed else nn.Linear(3,2) for _ in range(3)]
    clouds = [torch.randn(2) for _ in branches]
    states = [{f"branches.0.{key}": value for key,value in branch.state_dict().items()} for branch in branches]
    if routed:
        for state, cloud in zip(states, clouds):
            state["particles"] = cloud
    x = torch.randn(2, 5, 3)
    def run(i):
        return branches[i](x, clouds[i]) if routed else branches[i](x)
    weights = (.7, -.3, 1.2)
    original = run(0)
    expected = sum(run(i) * weight for i,weight in enumerate(weights))
    close = install_branches({"branches.0":branches[0]}, states, weights, particles_key="particles" if routed else None)
    try:
        torch.testing.assert_close(run(0), expected, rtol=0, atol=0)
    finally:
        close()
    torch.testing.assert_close(run(0), original, rtol=0, atol=0)
