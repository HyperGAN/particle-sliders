"""Fit independent routed blocks to a signed ensemble on deployment activations."""
from copy import deepcopy
from dataclasses import dataclass
import math

import torch
from torch import nn


@dataclass(frozen=True)
class Budget:
    particles: int
    hidden: int
    down: int
    up: int

    @classmethod
    def for_count(cls, count, profile="compact"):
        if not 2 <= count <= 16:
            raise ValueError("A merge needs 2–16 active blocks")
        if profile == "gentle":
            return cls(32, 48, 8, count * 8)
        if profile != "compact":
            raise ValueError("Unknown merge budget")
        return cls(4, 8, 4, count * 2) if count <= 4 else cls(32, 24, 6, count * 2)


def weighted_centers(points, mass, count):
    """Deterministic weighted Lloyd iterations with farthest-first seeds."""
    centers = [points[mass.argmax()]]
    distances = torch.full_like(mass, torch.inf)
    for _ in range(1, count):
        distances = torch.minimum(distances, (points - centers[-1]).square().sum(-1))
        centers.append(points[(distances * mass).argmax()])
    centers = torch.stack(centers)
    for _ in range(32):
        closest = torch.cdist(points, centers).argmin(1)
        votes = torch.nn.functional.one_hot(closest, count).to(points) * mass[:, None]
        totals = votes.sum(0)[:, None]
        updated = torch.where(totals > 0, votes.T @ points / totals.clamp_min(1e-30), centers)
        if torch.equal(updated, centers):
            break
        centers = updated
    return centers


class CompactBlock(nn.Module):
    """Independent particle softmax, rank-factored down and a pruned feature net."""
    def __init__(self, inputs, rank, latent, router, budget):
        super().__init__()
        self.down = nn.Linear(inputs, budget.down, bias=False)
        self.expand = nn.Linear(budget.down, rank, bias=False)
        self.router = router
        layers = []
        for width in (rank + latent, budget.hidden, budget.hidden):
            layers.extend((nn.Linear(width, budget.hidden), nn.LeakyReLU(0.2)))
        self.net = nn.Sequential(*layers, nn.Linear(budget.hidden, rank))

    def features(self, u, particles):
        logits = self.router(u) @ particles.T / math.sqrt(particles.shape[-1])
        return self.net(torch.cat((u, logits.softmax(-1) @ particles), dim=-1))

    def forward(self, x, particles):
        return self.features(self.expand(self.down(x.float())), particles)


class CompactBranch(nn.Module):
    def __init__(self, blocks, outputs, rank, up_rank):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.reduce = nn.Linear(rank * len(blocks), up_rank, bias=False)
        self.up = nn.Linear(up_rank, outputs, bias=False)

    def forward(self, x, particles):
        features = torch.cat([block(x, particles) for block in self.blocks], dim=-1)
        return self.up(self.reduce(features))


def attention_mass(branch, u, particles):
    logits = branch.routed.router(u) @ particles.T / math.sqrt(particles.shape[-1])
    return logits.softmax(-1).mean(0)


@torch.enable_grad()
def important_units(branch, u, particles, hidden):
    """First-order Taylor importance at each of the three hidden activations."""
    if branch.routed.net[0].out_features == hidden:
        indices = torch.arange(hidden, device=u.device)
        return [indices] * 3
    u = u.detach().requires_grad_(True)
    routed = branch.routed
    query = routed.router(u)
    z = (query @ particles.T / math.sqrt(particles.shape[-1])).softmax(-1) @ particles
    value = torch.cat((u, z), -1)
    activations = []
    for layer in routed.net:
        value = layer(value)
        if isinstance(layer, nn.LeakyReLU):
            activations.append(value)
    # ||Wu h||² in rank space; every output coordinate contributes.
    gram = branch.up.weight.T @ branch.up.weight
    objective = ((value @ gram) * value).sum()
    grads = torch.autograd.grad(objective, activations)
    return [(a * g).abs().mean(0).topk(hidden).indices.sort().values
            for a, g in zip(activations, grads, strict=True)]


def _features(branch, xs, clouds, bases):
    return torch.cat([block.features((x @ basis) @ basis.T, clouds)
                      for block, x, basis in zip(branch.blocks, xs, bases, strict=True)], dim=-1)


@torch.no_grad()
def fit_branch(sources, clouds, weights, codebook, train, held, budget):
    """train/held contain aligned native down projections for every source.

    QR preserves Euclidean errors while keeping the ensemble target in its
    exact output subspace. One rank-revealing ordinary LS fits all blocks.
    """
    blocks, bases = [], []
    for source, cloud, x in zip(sources, clouds, train, strict=True):
        rank, width = source.down.weight.shape
        block = CompactBlock(width, rank, cloud.shape[1], deepcopy(source.routed.router), budget).to(x)
        if budget.down == rank:
            basis = torch.eye(rank, device=x.device)
            block.down.weight.copy_(source.down.weight)
        else:
            u, s, vh = torch.linalg.svd(source.down.weight, full_matrices=False)
            basis = u[:, :budget.down].contiguous()
            block.down.weight.copy_(s[:budget.down, None] * vh[:budget.down])
        block.expand.weight.copy_(basis)
        keep = important_units(source, x[:1024], cloud, budget.hidden)
        previous = torch.arange(rank + cloud.shape[1], device=x.device)
        for layer, selected in zip((0, 2, 4, 6), keep + [torch.arange(rank, device=x.device)]):
            old, new = source.routed.net[layer], block.net[layer]
            new.weight.copy_(old.weight[selected][:, previous])
            new.bias.copy_(old.bias[selected])
            previous = selected
        blocks.append(block)
        bases.append(basis)
    up = torch.cat([src.up.weight * w for src, w in zip(sources, weights, strict=True)], dim=1)
    q, r = torch.linalg.qr(up, mode="reduced")
    rank = sources[0].down.out_features
    k = min(budget.up, *r.shape)
    branch = CompactBranch(blocks, up.shape[0], rank, k).to(up)
    def targets(xs):
        return [src.routed(x, cloud) @ part.T for src, x, cloud, part in
                zip(sources, xs, clouds, r.split(rank, dim=1), strict=True)]
    design = _features(branch, train, codebook, bases)
    target = torch.stack(targets(train)).sum(0)
    # SVD handles rank-deficient probes (especially repeated text embeddings).
    # Solve for the correction to the exact union. Unobservable directions
    # retain their original source contribution. Use the numerical rank of
    # the FP32 activations even though the small solve accumulates in FP64.
    prior = r.T.double()
    design = design.double()
    inverse = torch.linalg.pinv(design, rtol=max(design.shape) * torch.finfo(torch.float32).eps)
    fit = prior + inverse @ (target.double() - design @ prior)
    u, s, vh = torch.linalg.svd(fit.T, full_matrices=False)
    branch.reduce.weight.copy_(vh[:k])
    left = (u[:, :k] * s[:k]).float()
    branch.up.weight.copy_(q @ left)
    refit = left @ branch.reduce.weight
    held_features = _features(branch, held, codebook, bases)
    actual = [f @ w.T for f, w in zip(held_features.split(rank, 1), refit.split(rank, 1))]
    expected = targets(held)
    def moments(pred, truth):
        return torch.stack([pred.double().square().sum(), (pred.double() * truth).sum(),
                            truth.double().square().sum()]).cpu()
    return branch, moments(sum(actual), sum(expected)), [moments(a,b) for a,b in zip(actual,expected)]


def retention(moments, alpha):
    predicted, cross, energy = moments.unbind(-1)
    if (energy <= 0).any() or not torch.isfinite(moments).all():
        raise ValueError("Held-out branch deltas must have finite nonzero energy")
    return 1 - (alpha**2 * predicted - 2 * alpha * cross + energy) / energy
