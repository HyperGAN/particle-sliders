import torch
from torch import nn
from particle_slider_merging import Budget, fit_branch, retention, weighted_centers


class Routing(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = nn.Linear(8, 4)
        layers = []
        for width in (12, 48, 48):
            layers.extend((nn.Linear(width, 48), nn.LeakyReLU(0.2)))
        self.net = nn.Sequential(*layers, nn.Linear(48, 8))

    def forward(self, x, cloud):
        z = (self.router(x) @ cloud.T / 2).softmax(-1) @ cloud
        return self.net(torch.cat([x, z], -1))


def test_signed_union_with_rank_deficient_activation_probes():
    torch.manual_seed(19)
    branches = []
    for _ in range(2):
        branch = nn.Module()
        branch.down = nn.Linear(24, 8, bias=False)
        branch.routed = Routing()
        branch.up = nn.Linear(8, 32, bias=False)
        branches.append(branch)
    cloud = torch.rand(32, 4)
    book = weighted_centers(cloud, torch.ones(32), 32)
    train = torch.randn(16, 24).repeat(4, 1)
    held = torch.randn(48, 24)
    native = lambda x: [branch.down(x) for branch in branches]
    weights = [-0.75, 1.25]
    result, total, parts = fit_branch(branches, [cloud, cloud], weights, book,
                                      native(train), native(held), Budget.for_count(2, "gentle"))
    expected = sum(w * branch.up(branch.routed(branch.down(held), cloud))
                   for w, branch in zip(weights, branches))
    torch.testing.assert_close(result(held, book), expected, atol=1e-5, rtol=1e-4)
    assert retention(total, 1.) > 0.99999
    assert min(retention(part, 1.) for part in parts) > 0.99999
