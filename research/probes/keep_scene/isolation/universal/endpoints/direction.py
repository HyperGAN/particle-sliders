"""Increase the cost of losing strength along the intended final displacement.

The label is the search winner's final state, never a CLIP or image-model score.
An extra cost lambda * (signed_projection - 1)^2 can be implemented by shifting
the target of the existing reverse pass, evaluated at the current iterate.
"""

import argparse
import json
from pathlib import Path

import torch

from research.probes.keep_scene.isolation.universal.endpoints.core import (
    loss,
    reverse,
    states,
)
from research.probes.keep_scene.isolation.universal.endpoints.toy import problem

CASES = ("fixed", "weak", "variable", "nuisance", "early", "full", "collision")


def directional(steps, history, target, marks, neutral, amount):
    assert amount >= 0 and neutral.is_cuda
    d = target[-1].float() - neutral.float()
    denom = d.square().sum()
    assert denom > 0
    error = history[-1].float() - target[-1].float()
    missing = (error * d).sum() / denom
    pseudo = [*target[:-1], target[-1].float() - amount * missing * d]
    reverse(steps, history, pseudo, marks)
    return (
        loss(history, target, marks)
        + marks[len(steps)] * denom / history[-1].numel() * amount * missing.square()
    )


def check():
    g = torch.Generator(device="cuda").manual_seed(420)

    def sample():
        return torch.randn(7, 7, device="cuda", generator=g)

    source = sample()
    active = (sample() / 4).requires_grad_()

    def step(x):
        return x + 0.2 * (x @ active).tanh()

    seq = [step] * 7
    history = states(seq, source)
    wanted = [sample() for _ in history]
    neutral = sample()
    marks = {3: 0.15, 7: 2.0}
    w = 4.0
    replay = directional(seq, history, wanted, marks, neutral, w)
    x = [source]
    for fn in seq:
        x.append(fn(x[-1]))
    d = wanted[-1] - neutral
    diff = x[-1] - wanted[-1]
    extra = (d * diff).sum().square() / d.square().sum() / d.numel()
    direct = loss(x, wanted, marks) + marks[7] * w * extra
    (dv,) = torch.autograd.grad(direct, active)
    torch.testing.assert_close(replay, direct, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(active.grad, dv, rtol=1e-5, atol=1e-6)
    return float((active.grad - dv).abs().max())


def fields(seed, case):
    g = torch.Generator(device="cuda").manual_seed(seed)
    _, _, u, v = problem(g, "variable" if case == "nuisance" else case)
    # A branch with mean response but varying incidental effects introduces
    # an extra position-specific disturbance that a plain MSE fit can shrink.
    if case == "nuisance":
        ec = torch.randn(u.shape, device=u.device, dtype=u.dtype, generator=g)
        ec = ec - v[..., None] * (
            (v[..., None] * ec).sum(1, keepdim=True)
            / v.square().sum(1)[:, None, None].clamp_min(1e-12)
        )
        u = u + ec * u.square().mean().sqrt() * 1.35
    norm = v.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return u / norm[..., None], v / norm


@torch.no_grad()
def scores(seed, case, amounts):
    a, b = fields(seed, case)
    x, y = a[:8], b[:8]
    h = x.flatten(0, 1)
    z = y.flatten(0, 1)
    d = (x * y[:, :, None]).sum(1)
    eye = torch.eye(a.size(-1), device=a.device, dtype=a.dtype)
    cost = amounts[:, None, None]
    # The same small prior applies to every arm for a unique solution when
    # responses have zero columns. The real nonlinear fit has no added ridge.
    lhs = h.T @ h + cost * (d.T @ d) + 0.03 * eye
    rhs = (h.T @ z)[:, None] + cost * d.sum(0)[:, None] + 0.03
    w = torch.linalg.solve(lhs, rhs).squeeze(-1)
    w = torch.cat((torch.ones_like(w[:1]), w))
    y = b[8:]
    prediction = torch.einsum("rdk,mk->mrd", a[8:], w)
    proj = (prediction * y).sum(2)
    complement = prediction - proj[..., None] * y
    rms2 = complement.square().sum(-1)
    return torch.stack(
        [
            proj.mean(1),
            (proj - 1).square().mean(1),
            rms2.mean(1),
            ((proj - 1).square() + rms2).mean(1),
        ],
        1,
    )


def choose(s):
    # Rank by smallest squared projection error among fits that did not
    # increase the orthogonal error after restoring the mean strength.
    gain, err, side, _ = s.T
    normalized = side / gain.clamp_min(1e-6).square()
    feasible = (normalized <= normalized[1]) & (gain > 0)
    feasible[0] = False
    assert feasible[1]
    return int(err.masked_fill(~feasible, torch.inf).argmin())


def preserve(s):
    """Restore stock strength fidelity and minimize remaining spill.

    This is a separate tradeoff from the strict minimum-spill selection.
    The setting must recover both the ordinary projection and the quality
    of its per-example projection, without accepting larger residuals.
    """
    gain, err, side, _ = s.T
    stable = (gain >= gain[0]) & (err <= err[0]) & (side <= side[0])
    stable[0] = False
    if not stable.any():
        raise RuntimeError("No stronger option with lower spill on this simulation")
    return int(side.masked_fill(~stable, torch.inf).argmin())


def run(out, policy):
    assert torch.cuda.device_count() == 1 and __debug__
    maximum = check()
    candidates = [0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    rounds = []

    def sample(settings, sets):
        amounts = torch.tensor(settings, device="cuda", dtype=torch.float64)
        return torch.stack(
            [torch.stack([scores(i, c, amounts) for c in CASES]) for i in sets]
        ).mean(0)

    for i in range(4):
        table = sample(
            candidates, range(170, 178) if policy == "strict" else range(10507, 10515)
        )
        assert torch.isfinite(table).all()
        # Fixed and full are exact algebra controls, collision is unidentifiable.
        mean = table[1:5].mean(0)
        j = (choose if policy == "strict" else preserve)(mean)
        chosen = candidates[j - 1]
        rounds.append(
            {
                "settings": ["ordinary", *candidates],
                "amount": chosen,
                "index": j,
                "scores": mean.tolist(),
            }
        )
        if i != 3:
            others = [chosen * 2 ** (s / (2 ** (i + 1))) for s in (-1, 1)]
            candidates = sorted({*candidates, *others})
    evaluated = sample(
        candidates, range(4017, 4041) if policy == "strict" else range(19017, 19041)
    )
    assert torch.isfinite(evaluated).all()
    evidence = {
        "policy": policy,
        "extra": chosen,
        "index": j,
        "rounds": rounds,
        "gradient_error": maximum,
        "cols": ["aligned", "projection_error", "residual", "total"],
        "test": dict(zip(CASES, evaluated.tolist(), strict=True)),
    }
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("x") as f:
        json.dump(evidence, f, allow_nan=False, indent=1)
    print(
        "coefficient",
        chosen,
        "gradient",
        maximum,
        "test",
        evaluated[1:5].mean(0)[[0, 1, j]].tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--policy", choices=("strict", "preserve"), default="strict")
    args = p.parse_args()
    run(args.out, args.policy)
