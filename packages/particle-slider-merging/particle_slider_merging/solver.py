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
        if profile == "medium":
            return cls(32, 24, 6, count * 6)
        if profile == "high":
            return cls(96, 48, 8, count * 8)
        if profile != "compact":
            raise ValueError("Unknown merge budget")
        return cls(4, 8, 4, count * 2) if count <= 4 else cls(32, 24, 6, count * 2)


def weighted_centers(points, mass, count):
    """Deterministic weighted Lloyd iterations with farthest-first seeds."""
    if count < 1:
        raise ValueError("weighted_centers requires count >= 1")
    count = min(int(count), int(points.shape[0]))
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
    def __init__(self, inputs, rank, latent, router, budget, *, hidden_layers=3, own_particles=None):
        super().__init__()
        if hidden_layers < 1:
            raise ValueError("CompactBlock requires at least 1 hidden layer")
        self.down = nn.Linear(inputs, budget.down, bias=False)
        self.expand = nn.Linear(budget.down, rank, bias=False)
        self.router = router
        widths = [rank + latent] + [budget.hidden] * (hidden_layers - 1)
        layers = []
        for width in widths:
            layers.extend((nn.Linear(width, budget.hidden), nn.LeakyReLU(0.2)))
        self.net = nn.Sequential(*layers, nn.Linear(budget.hidden, rank))
        if own_particles is not None:
            self.register_buffer("own_particles", own_particles.detach().clone().float())
        else:
            self.own_particles = None

    def features(self, u, particles):
        cloud = self.own_particles if self.own_particles is not None else particles
        if cloud is None:
            raise ValueError("CompactBlock requires particles")
        cloud = cloud.to(device=u.device, dtype=u.dtype)
        logits = self.router(u) @ cloud.T / math.sqrt(cloud.shape[-1])
        return self.net(torch.cat((u, logits.softmax(-1) @ cloud), dim=-1))

    def forward(self, x, particles):
        return self.features(self.expand(self.down(x.float())), particles)


class CompactBranch(nn.Module):
    def __init__(self, blocks, outputs, rank, up_rank, *, particles=None):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.reduce = nn.Linear(rank * len(blocks), up_rank, bias=False)
        self.up = nn.Linear(up_rank, outputs, bias=False)
        self.rank = int(rank)
        self.register_buffer(
            "_codebook",
            None if particles is None else particles.detach().clone().float(),
            persistent=False,
        )

    def set_particles(self, particles):
        self._codebook = None if particles is None else particles.detach().clone().float()
        return self

    def _resolve_particles(self, particles, device, dtype):
        cloud = self._codebook if particles is None else particles
        if cloud is None:
            if all(getattr(b, "own_particles", None) is not None for b in self.blocks):
                return None
            raise ValueError("CompactBranch requires a particles codebook (passed or attached)")
        return cloud.to(device=device, dtype=dtype)

    def _validate_strengths(self, strengths):
        if strengths is None:
            return None
        values = [float(s) for s in strengths]
        if len(values) != len(self.blocks):
            raise ValueError(
                f"strengths length ({len(values)}) must match block count ({len(self.blocks)})"
            )
        if any(not math.isfinite(s) for s in values):
            raise ValueError("strengths must be finite numbers")
        return values

    def block_outputs(self, x, particles=None, strengths=None):
        """Return per-block output contributions [N, (..., outputs)] with optional strength scaling."""
        x_f = x.float()
        cloud = self._resolve_particles(particles, x_f.device, x_f.dtype)
        scales = self._validate_strengths(strengths)
        r = self.rank
        w_reduce = self.reduce.weight
        outputs = []
        for j, block in enumerate(self.blocks):
            feat = block(x_f, cloud)
            if scales is not None and scales[j] != 1.0:
                feat = feat * scales[j]
            part_reduce = w_reduce[:, j * r : (j + 1) * r]
            outputs.append(self.up(feat @ part_reduce.T))
        return outputs

    def forward(self, x, particles=None, strengths=None):
        x_f = x.float()
        cloud = self._resolve_particles(particles, x_f.device, x_f.dtype)
        scales = self._validate_strengths(strengths)
        feats = []
        for j, block in enumerate(self.blocks):
            feat = block(x_f, cloud)
            if scales is not None and scales[j] != 1.0:
                feat = feat * scales[j]
            feats.append(feat)
        features = torch.cat(feats, dim=-1)
        return self.up(self.reduce(features))


def attention_mass(branch, u, particles):
    cloud = particles.to(device=u.device, dtype=u.dtype)
    logits = branch.routed.router(u) @ cloud.T / math.sqrt(cloud.shape[-1])
    return logits.softmax(-1).mean(0)


@torch.enable_grad()
def important_units(branch, u, particles, hidden, *, probe_cap=1024):
    """First-order Taylor importance at each hidden activation of routed.net."""
    routed = branch.routed
    if probe_cap is not None and u.shape[0] > probe_cap:
        u = u[:probe_cap]
    hidden_linears = [layer for layer in list(routed.net)[:-1] if isinstance(layer, nn.Linear)]
    if all(layer.out_features <= hidden for layer in hidden_linears):
        return [torch.arange(layer.out_features, device=u.device) for layer in hidden_linears]
    u = u.detach().float().requires_grad_(True)
    cloud = particles.detach().to(device=u.device, dtype=u.dtype)
    query = routed.router(u)
    z = (query @ cloud.T / math.sqrt(cloud.shape[-1])).softmax(-1) @ cloud
    value = torch.cat((u, z), -1)
    activations = []
    for layer in routed.net:
        value = layer(value)
        if isinstance(layer, (nn.LeakyReLU, nn.ReLU, nn.GELU, nn.SiLU)):
            activations.append(value)
    # ||Wu h||² in rank space; every output coordinate contributes.
    gram = branch.up.weight.detach().float().T @ branch.up.weight.detach().float()
    objective = ((value @ gram) * value).sum()
    grads = torch.autograd.grad(objective, activations)
    return [
        (a * g).abs().mean(0).topk(min(hidden, a.shape[-1])).indices.sort().values
        for a, g in zip(activations, grads, strict=True)
    ]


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
