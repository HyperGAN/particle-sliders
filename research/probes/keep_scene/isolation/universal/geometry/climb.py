"""CUDA-only planted hidden-token problems and adaptive geometry search.

Fit an ordinary rank-16 up projection from contaminated observations. Apply the
same projector used in native replay. Scoring sees the desired edit on fresh
states. Calibration sees only the input, frozen projection, and fitted weights.
"""

import argparse
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import torch

from research.probes.keep_scene.isolation.universal.geometry.tangent import (
    Problem,
    Rule,
    coordinates,
    differential,
    evaluate,
    metric,
    normal,
    project,
    relation,
)

DEV = "cuda:0"
TASKS = (
    "rotation-and-tone",
    "texture-on-parts",
    "whole-light",
    "markings",
    "radial-change",
    "clean-rotation",
    "wanted-warp",
    "clean-local",
)
# The last three controls are never used for proposal selection.
SEARCH = 5
STAT = ("signed_strength", "matched_error", "raw_error", "edit_rms")


def dot(x, y):
    return (x * y).flatten(1).mean(-1)


def broadcast(x):
    return x[:, None, None]


def unit(u, f):
    delta = evaluate(f, u)
    return u / broadcast(dot(delta, delta).sqrt().clamp_min(1e-12))


def toy(seed, n_fit=8, n_hold=8, pairs=12, d=64, r=16):
    rng = torch.Generator(device=DEV).manual_seed(seed)

    def draw(*shape):
        return torch.randn(*shape, device=DEV, generator=rng)

    # Base projection rows combine a random orthogonal frame with scene-specific
    # shifts, uneven axis strengths, and independent low-amplitude texture.
    n = n_fit + n_hold
    frame = torch.linalg.qr(draw(d, r), mode="reduced").Q
    z = draw(n, pairs, 2, 8) + 0.45 * draw(n, 1, 1, 8)
    z *= torch.linspace(1.5, 0.45, 8, device=DEV)
    part = (1.75 * z[..., :1]).sigmoid()
    detail = draw(n, pairs, 2, 3)
    context = 0.7 * z[..., 3:6] + 0.45 * draw(n, pairs, 2, 3)
    feats = torch.cat((torch.ones_like(part), z, part, part * detail, context), -1)
    assert feats.shape[-1] == r
    y = z @ frame[:, :8].T + 0.035 * draw(n, pairs, 2, d)
    src = y.expand(len(TASKS), -1, -1, -1, -1)
    f = feats.expand(len(TASKS), -1, -1, -1, -1)

    def zero():
        return torch.zeros(d, r, device=DEV)

    # Requested changes include exact finite rotations (not infinitesimal
    # tangents), independent style shifts, local effects and a radial resize.
    rotate = zero()
    theta = 0.24
    rot = torch.tensor(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
        device=DEV,
    )
    rotate[:, 1:3] = frame[:, :2] @ (rot - torch.eye(2, device=DEV))
    rotate[:, 0] = 0.08 * frame[:, 10]
    texture = zero()
    texture[:, 10:13] = frame[:, 8:11]
    light = zero()
    light[:, 0] = frame[:, 1] + frame[:, 11]
    markings = zero()
    markings[:, 9] = frame[:, 12] + 0.35 * frame[:, 2]
    radial = zero()
    radial[:, 1:9] = frame[:, :8]
    core = [rotate, texture, light, markings, radial]
    intended = torch.stack([*core, rotate, rotate, markings])
    # Contaminants alter content by shear, context, correlated color and
    # anisotropic scaling. Contamination also has components that leave
    # geometry intact, so even an exact tangent solve cannot identify it all.
    shear = zero()
    m = draw(8, 8)
    shear[:, 1:9] = frame[:, :8] @ (m + m.T)
    extra = zero()
    extra[:, 13:16] = frame[:, :8] @ draw(8, 3)
    extra[:, 0] = 0.25 * frame[:, 9]
    color = zero()
    color[:, 9] = frame[:, 1]
    color[:, 3] = frame[:, 0]
    scale = zero()
    scale[:, 1:9] = frame[:, :8] * torch.linspace(-1, 1, 8, device=DEV)
    corrupt = torch.stack([shear, extra, scale, color, shear, zero(), shear, zero()])
    goal = unit(intended, f[:, :n_fit]) * 0.33
    nuisance = unit(corrupt, f[:, :n_fit]) * 0.25
    # A contradiction test. The first and seventh observations are identical.
    # In the latter case the entire warp is wanted.
    observed = goal + nuisance
    assert torch.equal(observed[0], observed[6])
    goal = goal.clone()
    goal[6].copy_(observed[0])
    x = f[:, :n_fit].flatten(1, 3)
    teacher = evaluate(x, observed)
    base = torch.linalg.lstsq(x, teacher, driver="gels").solution.mT.contiguous()
    # Explicitly share the same slider in the contradiction control even if
    # the batch solver differs by one ULP across nominally identical inputs.
    base[6].copy_(base[0])
    return src[:, :n_fit], f[:, :n_fit], base, f[:, n_fit:], goal


def judge(f_hold, edit, goal):
    z = evaluate(f_hold, edit)
    d = evaluate(f_hold, goal)
    power = dot(d, d)
    strength = dot(z, d) / power
    match = z / strength.clamp_min(0.05)[:, None, None, None, None]
    return torch.stack(
        (
            strength,
            dot(match - d, match - d) / power,
            dot(z - d, z - d) / power,
            (dot(z, z) / power).sqrt(),
        ),
        -1,
    ).reshape(-1, len(TASKS), len(STAT))


def dataset(seeds):
    return tuple(torch.cat(rows) for rows in zip(*[toy(s) for s in seeds], strict=True))


def score(result):
    """Continuous loss includes raw error to disfavor a pure dial-down."""
    active = result[:, :SEARCH]
    utility = (active[:, :, 1] + active[:, :, 2]) * 0.5
    return 0.8 * utility.mean() + 0.2 * utility.mean(0).amax()


def trial(case, recipe):
    y, f, u, hold, goal = case
    pred = u if recipe is None else project(y, f, u, recipe)
    return judge(hold, pred, goal)


def climb(case, kind):
    y, f, u, hold, goal = case
    history, systems, directions = {}, {}, {}

    def propose(recipe):
        if recipe in history:
            return
        key = recipe.centered, recipe.whitening
        if key not in systems:
            systems[key] = Problem(y, f, u, recipe)
        p = systems[key]
        pair = key, recipe.ridge
        if pair not in directions:
            directions[pair] = p.correction(recipe.ridge)
        vals = judge(hold, p.finish(directions[pair], recipe), goal)
        history[recipe] = {
            "rule": asdict(recipe),
            "loss": float(score(vals)),
            "train": vals.mean(0).tolist(),
        }

    for centered in (True, False):
        for ridge in (0.003, 0.1, 1.0):
            propose(Rule(kind=kind, centered=centered, ridge=ridge))
    propose(Rule(kind=kind, blend=0.0))
    walk = []

    def leader():
        return min(history, key=lambda r: history[r]["loss"])

    for step in (1.0, 1.0, 0.5, 0.25):
        c = leader()
        walk.append(asdict(c))
        propose(replace(c, centered=not c.centered))
        for k in ("blend", "restore"):
            for sign in (-1, 1):
                d = getattr(c, k) + 0.5 * step * sign
                if 0 <= d <= (1.5 if k == "blend" else 1):
                    propose(replace(c, **{k: d}))
        for k in ("ridge", "whitening"):
            for sign in (-1, 1):
                val = round(getattr(c, k) * 10 ** (sign * step), 7)
                if 0.0005 <= val <= 500:
                    propose(replace(c, **{k: val}))
    best = leader()
    return best, {"trials": list(history.values()), "walk": walk + [asdict(best)]}


def numerical_checks():
    """Independent finite differences and the directly materialized primal."""
    rng = torch.Generator(device=DEV).manual_seed(60218)

    def draw(*shape):
        return torch.randn(*shape, device=DEV, dtype=torch.float64, generator=rng)

    y, f, u = draw(2, 3, 4, 2, 9), draw(2, 3, 4, 2, 4), draw(2, 9, 4)
    eps = 1e-6
    result = {}
    for kind in ("angle", "gram", "length"):
        for center in (True, False):
            r = Rule(kind=kind, centered=center)
            x = coordinates(f, center)
            a = coordinates(y, center)
            d = evaluate(x, u)
            grad = differential(y, f, kind, center, u)
            fd = (relation(a + eps * d, kind) - relation(a - eps * d, kind)) / (2 * eps)
            fd_err = (grad - fd).abs().max().item()
            assert fd_err < 1e-7, (kind, center, fd_err)
            # Direct normal equations for original, unwhitened up weights.
            g = normal(a, kind)
            rows = (g.unsqueeze(-1) * x.unsqueeze(-2)).sum(2).flatten(2)
            mat = metric(f, r.whitening)
            q = torch.stack(
                [torch.kron(torch.eye(9, dtype=m.dtype, device=DEV), m) for m in mat]
            )
            diag = ((rows @ torch.linalg.inv(q)) * rows).sum(-1)
            assert (diag > 1e-6 * diag.amax(-1, keepdim=True)).all()
            rows = rows / diag.sqrt().unsqueeze(-1)
            original = u.flatten(1).unsqueeze(-1)
            exact = torch.linalg.solve(
                q + rows.mT @ rows / r.ridge, q @ original
            ).reshape_as(u)
            fit = project(y, f, u, r)
            err = (fit - exact).abs().max().item()
            assert err < 1e-8, (kind, center, err)
            zero = project(y, f, u * 0, r)
            frozen = project(y, f, u, replace(r, blend=0.0))
            degenerate = project(y * 0, f * 0, u, r)
            assert torch.equal(zero, u * 0)
            assert torch.equal(frozen, u) and torch.equal(degenerate, u)
            result[f"{kind}-{center}"] = {"fd_abs": fd_err, "dual_abs": err}
    return result


@torch.no_grad()
def run(folder):
    assert torch.cuda.device_count() == 1
    folder.mkdir(parents=True, exist_ok=True)
    checks = numerical_checks()
    train = dataset(range(1234, 1238))
    recipes = {"raw": None}
    trace = {}
    for kind in ("length", "angle", "gram"):
        selected, trace[kind] = climb(train, kind)
        recipes["pair-" + kind] = selected
    # Reuse each selected rule under the other geometry to isolate curvature.
    recipes["pair-angle-match"] = replace(recipes["pair-length"], kind="angle")
    recipes["pair-length-match"] = replace(recipes["pair-angle"], kind="length")
    hold = dataset(range(5310, 5326))
    stats = {}
    for key, recipe in recipes.items():
        value = trial(hold, recipe)
        assert torch.isfinite(value).all()
        stats[key] = {
            "loss": float(score(value)),
            "mean": value.mean(0).tolist(),
            "per_seed": value.tolist(),
        }
        print(key, round(stats[key]["loss"], 4), recipe)
    info = {
        "tasks": TASKS,
        "search_tasks": SEARCH,
        "statistics": STAT,
        "fit_seeds": [1234, 1237],
        "held_seeds": [5310, 5325],
        "checks": checks,
        "trace": trace,
        "hold": stats,
    }
    rules = {k: asdict(v) for k, v in recipes.items() if v}
    (folder / "rules.json").write_text(json.dumps(rules, indent=2, allow_nan=False))
    (folder / "climb.json").write_text(json.dumps(info, indent=1, allow_nan=False))
    return recipes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(args.out)
