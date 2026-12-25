"""Can input-dependent projections take over effects from invariant projections?

The invariant branch reads an identical vector at all ten calls. The other
branch reads the current noisy state, part of the text vector and a continuous
correlate of time. It is carried into inference only through a fixed classifier
of these features. All model fits, searches and scoring use CUDA.
"""

import json
from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import torch

DEVICE = "cuda:0"
WORLDS = ("visible", "noisy", "partial", "unseen", "collision", "early-request")
SPLITS = {
    "search": (1126, 1127, 1128, 1129, 1130, 1131),
    "test": tuple(range(8100, 8116)),
}


@dataclass
class World:
    wanted: torch.Tensor
    persistent: torch.Tensor
    variable: torch.Tensor
    context: torch.Tensor
    early: torch.Tensor
    train: torch.Tensor
    score: torch.Tensor


def example(world, seed):
    g = torch.Generator(device=DEVICE).manual_seed(seed)

    def sample(*shape):
        return torch.randn(*shape, device=DEVICE, dtype=torch.float64, generator=g)

    # Read three independent sets of contextual information. One matters
    # only in the text branch. Another set is already present in the image.
    n, p, d = 32, 10, 12
    order = torch.arange(n * p, device=DEVICE)
    sub = order // p
    early = order % p < 3
    train = sub < 7
    c = sample(n, 6)[sub]
    latent = sample(n, p, 6).flatten(0, 1)
    visible = (
        6
        if world in ("visible", "noisy", "early-request")
        else (3 if world == "partial" else 0)
    )
    once = sample(n, 6)[sub]
    image = torch.cat((c[:, :visible], once[:, visible:]), -1)
    noise = {"visible": 0.1, "noisy": 0.35}.get(world, 0.16)
    feature = image + noise * sample(n * p, 6)
    tw = sample(6, d) / 6**0.5
    iw = sample(6, d) / 6**0.5
    persistent = c @ tw
    variable = latent @ iw * 0.55
    # Keep the desired response fixed across calibration and unseen prompts.
    original = persistent + variable
    desired = 1.7 * original
    if world != "early-request":
        desired = desired * (~early)[:, None]
    x = torch.cat((feature, latent), -1)
    cue = early.double() + noise * sample(n * p)
    if world == "collision":
        cue = sample(n)[sub]
        x = x.unflatten(0, (n, p))[:, 0][sub]
        variable = variable.unflatten(0, (n, p))[:, 0][sub]
        desired = 1.7 * (persistent + variable) * (~early)[:, None]
    # The classifier sees only actual input coordinates. Estimate coefficients
    # on the training prompts. Targets at deployment are never supplied.
    a = torch.stack((cue, torch.ones_like(cue)), 1)
    coef = torch.linalg.solve(
        a[train].T @ a[train] + torch.eye(2, device=DEVICE) * 0.01,
        a[train].T @ early[train].double(),
    )
    return World(desired, persistent, variable, x, early, train, a @ coef)


def student(w, cases):
    """Residual regression after reducing the time-invariant component."""
    keep, weight, penalty = cases.T
    permanent = keep[:, None, None] * w.persistent
    gate = ((0.5 - w.score) * 8 + 0.5).clamp(0, 1)
    design = w.context * gate[:, None]
    base = permanent + 1.7 * gate[:, None] * w.variable
    target = w.wanted - base
    fit_weight = torch.where(w.early, weight[:, None], 1.0) * w.train
    lhs = design.T @ (design * fit_weight[..., None])
    rhs = design.T @ (target * fit_weight[..., None])
    lhs.diagonal(dim1=-1, dim2=-2).add_(
        penalty[:, None]
        * lhs.diagonal(dim1=-1, dim2=-2).mean(1, keepdim=True).clamp_min(1.0)
    )
    solution = torch.linalg.solve(lhs, rhs)
    return base + design @ solution


def assess(w, y):
    # Denominators are the same requested edit, before any correction.
    pos = (~w.early) & (~w.train)
    pre = w.early & (~w.train)
    den = w.wanted[pos].square().mean().clamp_min(1e-16)
    x = y[:, pos]
    a = w.wanted[pos]
    gain = (x * a).mean((1, 2)) / den
    diff = (x - a).square().mean((1, 2)) / den
    e = (y[:, pre] - w.wanted[pre]).square().mean((1, 2)) / den
    return torch.stack((diff + e, e, diff, gain), -1)


def search(cases, seeds, worlds):
    # Reverse the controlled perturbation out of sample. No held-out world
    # selects a setting. Return one row per generated world, seed and method.
    results = []
    for key in worlds:
        batch = []
        for seed in seeds:
            w = example(key, seed)
            orig = w.persistent + w.variable
            guessed = ((0.5 - w.score) * 8 + 0.5).clamp(0, 1)
            controls = torch.stack(
                (
                    orig,
                    w.persistent + 1.7 * guessed[:, None] * w.variable,
                    1.7 * guessed[:, None] * w.variable,
                    1.7 * guessed[:, None] * orig,
                )
            )
            batch.append(assess(w, torch.cat((controls, student(w, cases)), 0)))
        results.append(torch.stack(batch))
    return torch.stack(results)


def main():
    p = ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    assert __debug__ and torch.cuda.device_count() == 1
    torch.use_deterministic_algorithms(True)
    grid = list(
        product(
            (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.7),
            (0.0, 1.0, 3.0, 10.0),
            (0.03, 0.2, 1.0),
        )
    )
    choices = torch.tensor(grid, device=DEVICE, dtype=torch.float64)

    def evaluate(table):
        values = search(table, SPLITS["search"], WORLDS[:3])[:, :, 4:, 0]
        return values.mean((0, 1))

    score = evaluate(choices)
    pick = int(score.argmin())
    best = choices[pick]
    trace = []
    for _ in range(3):
        span = torch.tensor([0.125, 0.5, 0.05], device=DEVICE) / (2.0**_)
        d = torch.arange(-1, 2, device=DEVICE, dtype=best.dtype)
        directions = torch.cartesian_prod(d, d, d)
        trial = (best + span * directions).clamp_min(0)
        trial[:, 2].clamp_min_(0.001)
        v = evaluate(trial)
        best = trial[v.argmin()]
        trace.append([*best.tolist(), float(v.min())])
    assert trace[0][-1] <= float(score[pick]) + 1e-8
    held = search(
        torch.stack((best, best.new_tensor([0.0, 1.0, 0.03]))), SPLITS["test"], WORLDS
    )
    assert torch.isfinite(held).all()
    names = [
        "ordinary",
        "local-gate",
        "remove-only",
        "loader",
        "static-fit",
        "static-zero",
    ]
    metrics = ["loss", "early-error", "late-error", "late-projection"]
    table = {
        k: {
            name: dict(zip(metrics, row, strict=True))
            for name, row in zip(names, values, strict=True)
        }
        for k, values in zip(WORLDS, held.mean(1).tolist(), strict=True)
    }
    out = {
        "setup": SPLITS,
        "selection": WORLDS[:3],
        "grid": grid,
        "losses": score.tolist(),
        "search": trace,
        "winner": best.tolist(),
        "table": table,
        "methods": names,
        "metrics": metrics,
        "worlds": WORLDS,
        "held": held.tolist(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, allow_nan=False))
    print("selected", trace)
    for k, data in table.items():
        print(k, {n: round(i["loss"], 4) for n, i in data.items()})


if __name__ == "__main__":
    main()
