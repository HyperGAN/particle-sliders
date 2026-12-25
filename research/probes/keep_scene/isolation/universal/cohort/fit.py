"""Compare nonlinear branch outputs in common host coordinates using small Grams.

X is [sites, files, probes, rank] and contains actual inputs to the up matrices.
U is [sites, files, output, rank]. The residual D_i equals X_i U_i^T. A stored
coefficient A changes D_i to X_i A U_i^T, so the file needs U_i A^T only.
"""

from dataclasses import dataclass

import torch

EPS = 1.0e-24


@dataclass(frozen=True)
class Rule:
    ridge: float = 0.01
    confidence: float = 0.5
    limit: float = 1.0
    strength: float = 0.7

    def __post_init__(self):
        assert 0.0002 <= self.ridge <= 0.4 and 0 <= self.confidence <= 3.0
        assert 0.1 <= self.limit <= 4.0 and 0 <= self.strength <= 2.0


def grams(x):
    assert x.is_cuda and x.ndim == 4
    b, f, n, r = x.shape
    z = x.transpose(1, 2).reshape(b, n, f * r).double()
    return (z.mT @ z).view(b, f, r, f, r).transpose(2, 3)


def inverse(a, ridge):
    identity = torch.eye(a.shape[-1], dtype=a.dtype, device=a.device)
    scale = a.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(EPS)
    v = a + identity * (scale * ridge)[:, None, None]
    return torch.linalg.solve(v, identity.expand_as(v))


@dataclass
class Pool:
    input: torch.Tensor
    output: torch.Tensor

    def __post_init__(self):
        assert self.input.is_cuda and self.input.shape == self.output.shape
        assert self.input.ndim == 5 and self.input.shape[1] == self.input.shape[2]
        self.scale = (self.input * self.output).sum((-2, -1)).diagonal(dim1=1, dim2=2)
        self.eye = torch.eye(
            self.input.size(-1), dtype=self.input.dtype, device=self.input.device
        ).expand(self.input.shape[0], -1, -1)

    def norm(self, i):
        return self.scale[:, i].clamp_min(EPS).sqrt()

    def cross(self, i, j):
        # <X_i A U_i^T, X_j U_j^T> = <A, X_i^T X_j U_j^T U_i>.
        return self.input[:, i, j] @ self.output[:, j, i]

    def metric(self, i, a, b):
        return ((self.input[:, i, i] @ a @ self.output[:, i, i]) * b).sum((-2, -1))

    def cosine(self, i, j, a):
        num = (self.cross(i, j) * a).sum((-2, -1))
        den = self.metric(i, a, a).clamp_min(EPS).sqrt() * self.norm(j)
        return num / den

    def projection(self, i, peers, ridge):
        """Return the two-sided regularized fit of every selected donor.

        Normalize energy using the actual nonlinear responses. No direction is
        assumed comparable inside the rank space of two different sliders.
        """
        assert i not in peers and len(peers) >= 2 and len(set(peers)) == len(peers)
        l = inverse(self.input[:, i, i], ridge)
        r = inverse(self.output[:, i, i], ridge)
        return torch.stack(
            [
                (l @ self.cross(i, j) @ r)
                * (self.norm(i) / self.norm(j))[:, None, None]
                for j in peers
            ]
        )


@dataclass
class Direction:
    tangent: torch.Tensor
    size: torch.Tensor
    alignment: torch.Tensor
    power: torch.Tensor
    agreement: torch.Tensor
    eye: torch.Tensor

    def turn(self, law):
        # Ordinary positive overlap can include useful shared content. The
        # synthetic search decides how much to trust or suppress it.
        authority = self.agreement.pow(law.confidence)
        ratio = (self.alignment / self.power.clamp_min(EPS)).clamp(0.0, law.limit)
        return (authority * ratio * self.size * law.strength).clamp_max(0.6)

    def apply(self, law, sign=-1):
        assert sign in (-1, 1)
        return rotate(self.eye, self.tangent, self.turn(law), sign)


def unit(pool, i, v):
    size = pool.scale[:, i].clamp_min(EPS)
    dot = pool.metric(i, v, pool.eye) / size
    rem = v - pool.eye * dot[:, None, None]
    length = (pool.metric(i, rem, rem) / size).clamp_min(0.0).sqrt()
    return rem / length.clamp_min(1e-18)[:, None, None], length, dot


def direction(pool, i, maps):
    """Estimate reliability only from donor-to-donor overlap.

    The mean pairwise cross-product excludes self-products. Under independent
    zero-mean donor noise it estimates the expected common signal power. The
    clipped fraction of the donor mean that this explains is a heuristic.
    """
    n = len(maps)
    assert n >= 2
    energy = pool.scale[:, i].clamp_min(EPS)
    peer = maps.mean(0)
    power = (pool.metric(i, peer, peer) / energy).clamp_min(0.0)
    second = (pool.metric(i, maps, maps) / energy).clamp_min(0.0).mean(0)
    cross = (n * power - second) / (n - 1)
    agreement = (cross / power.clamp_min(EPS)).clamp(0.0, 1.0)
    tangent, length, cos = unit(pool, i, peer)
    return Direction(tangent, length, cos, power, agreement, pool.eye)


def rotate(eye, tangent, amount, sign):
    """Match the original response's energy at each site in the fit probes."""
    ratio = amount[:, None, None]
    return (eye + sign * ratio * tangent) / (1.0 + ratio.square()).sqrt()


def arms(pool, i, donors, law, rng):
    fit = direction(pool, i, pool.projection(i, donors, law.ridge))
    random = torch.randn(
        fit.eye.shape, dtype=fit.eye.dtype, device=fit.eye.device, generator=rng
    )
    noise, _, _ = unit(pool, i, random)
    amount = fit.turn(law)
    modes = {
        "raw": pool.eye,
        "cohort": fit.apply(law),
        "cohort-reverse": fit.apply(law, 1),
        "cohort-null": rotate(pool.eye, noise, amount, 1),
    }
    if law.strength == 0:
        modes["cohort-preset"] = fit.apply(Rule(law.ridge))
    return modes, fit
