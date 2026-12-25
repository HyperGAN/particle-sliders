"""Post-training changes of basis in Joint2. A fixed change is folded into the up matrix."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file


@dataclass(frozen=True)
class Edit:
    name: str
    gain: float = 1.0
    # 8 attention roles, or 4 roles shared across self and cross attention
    roles: tuple = ()
    depth: tuple = ()
    # Desired strengths at the 10 cached times
    time: tuple = ()
    mean: float = 0.0
    ridge: float = 0.01
    mode: str = "ordinary"
    parent: str = "raw"

    def asdict(self):
        return asdict(self)


def verify_names(names):
    assert len(names) == 28 * 8
    assert names == [
        f"transformer_blocks.{i}.attn{a}.to_{k}"
        for i in range(28)
        for a in [1, 2]
        for k in ("q", "k", "v", "out.0")
    ]


def gates(e, device):
    roles = e.roles or (1.0,) * 8
    if len(roles) == 4:
        roles = roles * 2
    assert len(roles) == 8
    z = torch.tensor(roles, device=device, dtype=torch.float64)
    depth = torch.tensor(e.depth or (1.0,), device=device, dtype=z.dtype)
    idx = (torch.arange(28, device=device) * len(depth)) // 28
    return (depth[idx, None] * z[None, :] * e.gain).flatten()


def identity(x):
    return torch.eye(x.size(-1), dtype=x.dtype, device=x.device)


def ridge_system(c, ridge):
    assert ridge > 0
    return (
        c.diagonal(dim1=-1, dim2=-2).mean(-1).clamp_min(1e-20)[..., None, None]
        * ridge
        * identity(c)
    )


def basis(c, m, e):
    """E[u f f^T] E[f f^T]^-1, T x branch x rank x rank. Ridge favors the original."""
    assert c.shape == m.shape and c.size(0) == 10 and c.is_cuda
    c = c.to(torch.float64)
    m = m.to(torch.float64)
    w = torch.tensor(e.time or (1.0,) * 10, device=c.device, dtype=c.dtype)
    assert w.shape == (10,)
    lhs = c.mean(0)
    rhs = ((c - e.mean * m) * w[:, None, None, None]).mean(0)
    r = ridge_system(lhs, e.ridge)
    return torch.linalg.solve(lhs + r, rhs + r, left=False)


class Bake:
    def __init__(self, net, folder):
        self.net = net
        verify_names(net.names)
        self.device = net.particles.device
        self.original = torch.stack([b.up.weight.detach() for b in net.branches])
        self.c = self.m = None
        if folder is not None:
            stats = load_file(Path(folder) / "stats.safetensors", device="cuda:0")
            self.c = stats["cov"].double().mean(0)
            u = stats["mean"].double()
            self.m = (u[..., None] * u[..., None, :]).mean(0)

    @torch.no_grad()
    def transform(self, e, custom=None):
        factors = gates(e, self.device).float()
        u = self.original
        if e.time or e.mean:
            u = u @ basis(self.c, self.m, e).float()
        if custom is not None:
            u = u @ custom.float()
        out = u * factors[:, None, None]
        assert out.is_cuda and torch.isfinite(out).all()
        for b, v in zip(self.net.branches, out):
            b.up.weight.copy_(v)
        return out


def read_edits(path):
    items = [Edit(**r) for r in json.loads(path.read_text())]
    assert len({e.name for e in items}) == len(items)
    return items


RAMP = (0.1, 0.35, 0.65, 0.9, 1.2, 1.5, 1.6, 1.65, 1.65, 1.65)
DELAY = (0.0, 0.0) + (1.4,) * 8
FADE = (1.15, 1.15, 1.15, 1.15, 1.1, 1.0, 0.9, 0.65, 0.4, 0.2)


def first():
    yield Edit("noqk", 1.25, roles=(0.0, 0.0, 1.0, 1.0))
    yield Edit("lowqk", 1.12, roles=(0.3, 0.3, 1.0, 1.0))
    yield Edit("no_self", 1.35, roles=(0.0,) * 4 + (1.0,) * 4)
    yield Edit("no_cross", 1.35, roles=(1.0,) * 4 + (0.0,) * 4)
    yield Edit("value", 1.6, roles=(0.0, 0.0, 1.0, 0.0))
    yield Edit("out", 1.6, roles=(0.0, 0.0, 0.0, 1.0))
    yield Edit("front", 1.2, depth=(1.3, 1.1, 0.8, 0.4))
    yield Edit("back", 1.2, depth=(0.4, 0.8, 1.1, 1.3))
    yield Edit("mid", 1.2, depth=(0.4, 1.25, 1.25, 0.4))
    yield Edit("ends", 1.2, depth=(1.25, 0.4, 0.4, 1.25))
    yield Edit("rampfit", time=RAMP)
    yield Edit("delayfit", time=DELAY)
    yield Edit("delayhard", time=DELAY, ridge=0.0001)
    yield Edit("delaybig", gain=1.25, time=DELAY, ridge=0.001)
    yield Edit("fadefit", time=FADE)
    yield Edit("demean", 1.35, mean=0.5)
    yield Edit("boostmean", 0.85, mean=-0.5)
