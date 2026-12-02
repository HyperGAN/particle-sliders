import torch
from torch import nn

from particle_slider_merging import routed_union as union


class Native(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Linear(6, 8, bias=False)
        self.up = nn.Linear(8, 5, bias=False)
        self.bank = nn.Parameter(torch.randn(128, 4))
        self.router = self.mlp((8, 16, 16, 16, 4))
        self.net = self.mlp((12, 48, 48, 48, 8))

    @staticmethod
    def mlp(widths):
        layers = []
        for i, o in zip(widths, widths[1:]):
            layers.extend([nn.Linear(i, o), nn.LeakyReLU(.2)])
        return nn.Sequential(*layers[:-1])

    def data(self):
        values = [self.down.weight, self.up.weight, *self.router.parameters(), *self.net.parameters()]
        return union.RoutedSource(self.bank.detach(), [tuple(v.detach() for v in values)])

    def forward(self, x):
        u = self.down(x)
        route = (self.router(u) @ self.bank.T / 2).softmax(-1) @ self.bank
        return self.up(self.net(torch.cat((u, route), dim=-1)))


def test_exact_signed_sources_reload_one_channel(tmp_path):
    torch.manual_seed(627)
    sources = [Native().eval(), Native().eval()]
    path = tmp_path / "blend.safetensors"
    request = dict(model="test", sources=[dict(path=str(tmp_path / str(i)), weight=w)
                                          for i,w in enumerate((.75,-1.25))], output=str(path))
    spec = dict(identity={"revision": "test"}, targets=["proj"])
    receipt = union.write(request, read_native=lambda p: sources[int(p.name)].data(), **spec)
    assert receipt["scores"]["block_retention"] == [1.,1.]
    host = nn.Module()
    host.proj = nn.Linear(6,5)
    x = torch.randn(2, 280, 6)  # forward spans two chunks
    baseline = host.proj(x)
    expected = .75*sources[0](x) - 1.25*sources[1](x)
    with union.attach(host, path, model="test", **spec) as blend:
        assert torch.equal(host.proj(x), baseline)
        with blend.scaled(-.5):
            torch.testing.assert_close(host.proj(x), baseline - .5*expected)
    assert torch.equal(host.proj(x), baseline)
