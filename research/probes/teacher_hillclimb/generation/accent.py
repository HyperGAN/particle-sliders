"""Protect a weak coefficient that changes many pixels consistently."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import pixels, study
from ..archive import require
from . import (
    breadth,
    collect,
    few_pairs,
    few_search,
    mode_game,
    simulate,
    sparse,
    stock,
    stream,
    teaching,
)

RULE = sparse.rule(8)
DEV = "accent-dev.json"
BOUNDS = (0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30)
LEVELS = (0.08, 0.085, 0.09, 0.095, 0.10, 0.105, 0.11, 0.115, 0.12)
SPREADS = (0.10, 0.15, 0.20, 0.25, 0.30)


def length(gram, w):
    """RGB norm over subjects, averaged inside the square root."""
    return np.sqrt(np.maximum(0, (w * (gram @ w)).sum(axis=(-1, -2))))


def evidence(groups, positions):
    """Relative variation after removing the strength of each example."""
    require(0 < len(positions) <= 6 and len(groups.ids) == 8, "incomplete group")
    gram = groups.gram.mean(0)
    coefs = np.linalg.solve(
        groups.gram[positions] + 0.001 * np.eye(13), groups.products[positions]
    )
    normalized = coefs / np.maximum(length(gram, coefs)[:, None, None], 1e-10)
    center = np.median(normalized, axis=0)
    dev = np.median(np.abs(normalized - center), axis=0)
    return np.linalg.norm(dev, axis=1) / np.maximum(
        1e-9, np.linalg.norm(center, axis=1)
    )


def contributions(gram, w):
    norm = np.linalg.norm(w, axis=1)
    response = np.sqrt(np.maximum(0, gram.diagonal())) * norm
    return norm >= 0.5 * norm.max(), response, length(gram, w)


def protect(gram, w, variation):
    """Keep large coefficients, broad responses and repeatable smaller ones."""
    big, response, size = contributions(gram, w)
    keep = (
        big
        | (response >= 0.20 * size)
        | ((response >= 0.10 * size) & (variation <= 0.25))
    )
    return sparse.restore(gram, w, keep)


def refine(groups, pos):
    def apply(gram, w):
        return protect(gram, w, evidence(groups, pos))

    return apply


def run(start, edit, ask, *, seed, actions=None):
    """The same Eight collector with a different decision after grading."""
    inputs = collect.Purchases(start, edit)
    paid = stream.buy(
        collect.prompts(seed, actions), inputs.open, inputs.acquire, floor=8, required=8
    )
    groups, pos, answers = few_pairs.decide(
        inputs.table, paid, inputs.gram(), inputs.cross, 8, ask, source=simulate.DATA
    )
    return few_pairs.assemble(
        inputs, paid, RULE, groups, pos, answers, refine=refine(groups, pos)
    )


def tint(effect, seed):
    """Simulator only. One specified color per request."""
    require(effect in pixels.EFFECTS, "unknown primary effect")
    rng = np.random.default_rng(9900000 + seed)
    rgb = rng.uniform(0.05, 1, 3)
    rgb /= np.linalg.norm(rgb)
    extra = np.zeros((13, 3))
    if effect == "prismatic":
        extra[0] = rgb * rng.uniform(0.035, 0.095)
    else:
        extra[1] = -rgb * rng.uniform(0.025, 0.085)
    return extra, rng


def compound(t):
    """Change the requested response. Keep the questions about the primary edit."""
    extra, rng = tint(t.effect, t.seed)
    goal = pixels.filters(t.effect)[0]
    # This coordinate of the primary map occurs in neither substitute nor leak.
    row, col = (7, 2) if t.effect == "prismatic" else (2, 0)
    dose = t.coef[:, :, row, col] / goal[row, col]
    relative = np.clip(1 + rng.normal(0, 0.15, dose.shape), 0.5, 1.5)
    return replace(
        t, coef=t.coef + (dose * relative)[:, :, None, None] * extra
    ), goal + extra


def predictions(boards, weights, goal, errors):
    """Same two training errors as before, tested against the complete answer."""
    trials = (
        weights[:, None] + np.concatenate([np.zeros((1, 13, 3)), errors])
    ).reshape(-1, 13, 3)
    hit = np.ones(len(trials), bool)
    for gram in boards:
        ok = pixels.passing(*few_search.batch_readings(gram, trials, goal, (1,)))
        counts = ok.reshape(len(trials), 4, 16).sum(2)
        hit &= (counts.min(1) >= 8) & (counts.sum(1) >= 52)
    clean, x, y = hit.reshape(-1, 3).astype(int).T
    return np.stack([clean, x + y], axis=-1)


def variants(groups, pos, w):
    """Last development sweeps. The fixed rule above uses no sweep scores."""
    gram = groups.gram.mean(0)
    original = sparse.prune(gram, w)
    variation = evidence(groups, pos)
    big, response, size = contributions(gram, w)
    delta = length(gram, original - w) / max(size, 1e-10)
    options = {"plain": w, "eight": original, "protected": protect(gram, w, variation)}
    for x in BOUNDS:
        options[f"gate-{x}"] = original if delta <= x else w
        options[f"limit-{x}"] = w + min(1, x / max(1e-9, delta)) * (original - w)
        options[f"broader-{x}"] = sparse.restore(gram, w, big | (response >= x * size))
        options[f"response-{x}"] = sparse.restore(gram, w, response >= x * size)
    for x in LEVELS:
        for s in SPREADS:
            keep = (
                big
                | (response >= 0.2 * size)
                | ((response >= x * size) & (variation <= s))
            )
            options[f"repeat-{x}-{s}"] = sparse.restore(gram, w, keep)
    require(
        np.array_equal(options["protected"], options["repeat-0.1-0.25"]),
        "different decision",
    )
    return options


def develop(source):
    design = teaching.locked(source)
    photos = mode_game.first(source)
    totals = {}
    for j, (c, e) in enumerate(stock.CELLS):
        errors = design.errors(e, False) * RULE.multiplier
        for i in range(128):
            base = simulate.draw(e, c, 2010000 + 1000 * j + i, n=breadth.STREAM)
            for k, (t, goal) in enumerate(
                ((base, pixels.filters(e)[0]), compound(base))
            ):
                _, g, pos, _ = few_pairs.draw(t, 8, source=source)
                w = few_pairs.estimate(g, pos, RULE)[1]
                if w is None:
                    continue
                methods = variants(g, pos, w)
                result = predictions(
                    (t.test, photos), np.stack(list(methods.values())), goal, errors
                )
                for name, z in zip(methods, result, strict=True):
                    if name not in totals:
                        totals[name] = np.zeros((2, 2, 2), int)
                    totals[name][k, pixels.EFFECTS.index(e)] += z
    return {
        "panels": ["ordinary", "tint"],
        "effects": list(pixels.EFFECTS),
        "metrics": ["direct", "two_errors"],
        "requests_per_effect": 640,
        "methods": {name: (a / [1, 2]).tolist() for name, a in totals.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    study.dump(args.out / DEV, develop(args.source))
