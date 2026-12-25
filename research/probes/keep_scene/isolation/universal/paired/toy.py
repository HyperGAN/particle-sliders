"""CUDA search for a shared intervention on paired, same-state teacher fields.

The search sees only the four observations during each intervention. Labelled
synthetic effects are used to compare rules. The ambiguous pair is scored in
both ways and held out of selection for its second reading.
"""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import torch

from research.probes.keep_scene.isolation.universal.paired.cross import (
    Rule,
    adjust,
    correction,
)

DEVICE = "cuda:0"
TASKS = (
    "local-attribute",
    "style",
    "mixed-interference",
    "already-clean",
    "intended-rotation",
    "intended-replacement",
    "context-dependent",
    "same-input-interference-intended",
    "common-drift",
    "unseen-contrast",
)
IN_SEARCH = 7
FIELDS = ("effect", "squared_error", "squared_error_at_equal_effect", "correction_rms")


def synthetic(seeds, n_tokens, width, controls):
    """A conditional response includes shared evidence and prompt-specific content."""
    assert width % 2 == 0 and controls > 0
    width2 = width // 2
    samples = []
    for seed in seeds:
        rng = torch.Generator(device=DEVICE).manual_seed(seed)

        def draw(contexts=1, tokens=n_tokens, c=width, rng=rng):
            return torch.randn(10, contexts, tokens, c, generator=rng, device=DEVICE)

        z = draw()
        scale = torch.sigmoid(draw(1, 1, 1)) + 0.5
        features = draw(1 + controls) * 0.7 + 0.3 * draw(1 + controls, 1)
        ctx = scale * features
        n = z + ctx
        # Duplicated contexts have different source content at identical z.
        strength = 0.35 + 0.4 * torch.sigmoid(draw(1, 1, 1))
        condition = torch.sigmoid(4.0 * (z[..., :1] - 0.75))
        # A desired response can be sparse or dynamic, even under one concept.
        local = strength * (0.12 + 1.9 * condition) * z.sin()
        style = strength * (0.8 * z.tanh() + draw(1, 1))
        # Apply the same rotation to every prompt's original context.
        a = 0.5 + 0.95 * torch.sigmoid(draw(1, 1, 1))
        u, v = ctx.split(width2, -1)
        rot = a.cos() * ctx + a.sin() * torch.cat((v, -u), -1) - ctx
        fade = torch.sigmoid(draw(1, 1, 1)) * 0.55 + 0.10
        nearby = (0.1 + 0.35 * torch.sigmoid(draw(c=1))) * ctx
        perturbed = 0.05 * draw(1 + controls)
        # Cases provide a desired change and an unknown nuisance for each row.
        scenarios = [
            (local, -fade * ctx),
            (style + 0.2 * rot, -nearby),
            (local + 0.35 * style, -0.22 * ctx + perturbed + 0.10 * rot),
            (style, torch.zeros_like(n)),
            (rot, torch.zeros_like(n)),
            (draw(1, 1) - ctx, torch.zeros_like(n)),
            (strength * (ctx + z).tanh(), torch.zeros_like(n)),
            (local - fade * ctx, torch.zeros_like(n)),
            (style, 0.25 * z),
            (
                local + 0.20 * style,
                -torch.sigmoid(2.5 * draw(1 + controls, 1, 1)) * ctx,
            ),
        ]
        y = torch.stack([intent.expand_as(n) for intent, _ in scenarios])
        p = n + torch.stack(
            [(intent + nuisance).expand_as(n) for intent, nuisance in scenarios]
        )
        assert torch.allclose(p[0], p[7], atol=2e-6, rtol=1e-6)
        samples.append((n.expand_as(p), p, y))
    # [seed, problem, example, context, token, feature]
    return tuple(torch.stack(fields) for fields in zip(*samples, strict=True))


def intervene(data, rule):
    n, p, _truth = data
    dn = n[..., 0, :, :]
    dp = p[..., 0, :, :]
    value = dp - dn
    k = n.shape[-3] - 1
    updates = []
    for i in range(1, k + 1):

        def pack(t):
            return t.flatten(0, -3)

        updates.append(
            correction(
                pack(dn),
                pack(dp),
                pack(n[..., i, :, :]),
                pack(p[..., i, :, :]),
                rule,
            ).view_as(dn)
        )
    delta = torch.stack(updates).mean(0)
    return value + delta, delta


def evaluate(data, rule):
    y, update = intervene(data, rule)
    goal = data[2][..., 0, :, :]
    # Equal weight per scene. The off response has squared error one.
    norm = goal.square().mean((-1, -2), keepdim=True).clamp_min(1e-8).sqrt()
    y, goal, update = y / norm, goal / norm, update / norm
    # [seed, problem] results, aggregating examples within one seed only.
    dims = (-1, -2, -3)
    scale = (y * goal).mean(dims, keepdim=True)
    full = (y - goal).square().mean(dims)
    equal = (y / scale.clamp_min(0.01) - goal).square().mean(dims)
    correction_rms = update.square().mean(dims).sqrt()
    return torch.stack((scale.flatten(2)[:, :, 0], full, equal, correction_rms), -1)


def objective(dev, rule):
    # Only full effect error. Reducing every delta also incurs error.
    raw = torch.stack([evaluate(d, rule)[:, :IN_SEARCH, 1].mean() for d in dev])
    return raw.mean()


def neighbors(rule, step):
    for k in ("amount", "radial", "interaction", "local", "guard", "cap"):
        for sign in (-1, 1):
            v = max(
                0.0,
                min(
                    2.0 if k in ("amount", "cap") else 1.0,
                    getattr(rule, k) + sign * step,
                ),
            )
            yield replace(rule, **{k: round(v, 6)})


def search(dev):
    scores = {}

    def score(rule):
        if rule not in scores:
            scores[rule] = float(objective(dev, rule))

    def best():
        return min(scores, key=scores.get)

    for angle in (0.0, 0.5, 1.0):
        for guard in (0.0, 0.30, 0.6):
            score(Rule(radial=angle, guard=guard))
    score(Rule(amount=0.0))
    score(Rule(interaction=1.0))
    for s in (0.5, 0.25, 0.125, 0.0625):
        for _ in range(3):
            previous = best()
            for v in neighbors(previous, s):
                score(v)
            if previous == best():
                break
    return best(), [
        {"rule": asdict(k), "objective": score} for k, score in scores.items()
    ]


def gpu_tests():
    gen = torch.Generator(device=DEVICE).manual_seed(1401)

    def dist(*shape):
        return torch.randn(*shape, device=DEVICE, generator=gen)

    opts = Rule(radial=0.0, guard=0.0, cap=2.0)
    for shape in ((12, 2048), (7, 24, 16)):
        n, p, mean = (dist(*shape) for _ in range(3))
        assert torch.equal(adjust(n, p, n, p), p)
        assert torch.equal(adjust(n, n, mean, p), n)
        q = n + (p - n) * 0.65
        other_p = mean + (p - n) * 0.65
        assert torch.allclose(adjust(n, q, mean, other_p), q, atol=2e-6, rtol=2e-6)
        # Controlled attenuation with zero average context, exact restoration.
        cue = 2.0 * p
        tilted = 0.6 * n + cue
        recovered = adjust(n, tilted, -n, -0.6 * n + cue, opts)
        assert torch.allclose(recovered, n + cue, atol=3e-6, rtol=3e-6)
        shift = adjust(n, p, mean, p)
        assert torch.equal(shift, p)
    return {
        "same_pair": True,
        "null": True,
        "pure_translation": True,
        "exact_recovery": True,
        "erased_guard": True,
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    if not __debug__ or torch.cuda.device_count() != 1:
        raise RuntimeError("Use a leased CUDA device and unoptimized Python")
    args.out.mkdir(parents=True, exist_ok=False)
    t0 = monotonic()
    tests = gpu_tests()
    fit = list(range(4110, 4116))
    held = list(range(8600, 8616))
    dev = [synthetic(fit, nt, cw, 1) for nt, cw in ((16, 16), (1, 128))]
    chosen, trail = search(dev)
    print("Training search", len(trail), asdict(chosen), round(monotonic() - t0, 3))
    recipes = {
        "stock": Rule(amount=0.0),
        "pair-average-capped": Rule(guard=0.0, interaction=1.0, cap=2.0),
        "axis": Rule(),
        "radial": Rule(radial=1.0),
        "selected": chosen,
    }
    selection = {name: asdict(rule) for name, rule in recipes.items()}
    (args.out / "rules.json").write_text(
        json.dumps(selection, indent=2, allow_nan=False)
    )
    runs = {}
    for form, nt, cw, k in (
        ("field", 16, 16, 1),
        ("vector", 1, 128, 1),
        ("field-3", 16, 16, 3),
        ("vector-3", 1, 128, 3),
    ):
        dataset = synthetic(held, nt, cw, k)
        runs[form] = {}
        for name, recipe in recipes.items():
            metrics = evaluate(dataset, recipe)
            assert torch.isfinite(metrics).all()
            runs[form][name] = {
                "by_seed": metrics.tolist(),
                "mean": metrics.mean(0).tolist(),
                "squared_error": float(metrics[:, :IN_SEARCH, 1].mean()),
            }
        print(form, {m: round(v["squared_error"], 4) for m, v in runs[form].items()})
    result = {
        "device": torch.cuda.get_device_name(),
        "tests": tests,
        "tasks": TASKS,
        "search_tasks": TASKS[:IN_SEARCH],
        "fields": FIELDS,
        "development": fit,
        "held": held,
        "hillclimb": trail,
        "recipes": selection,
        "test": runs,
        "seconds": monotonic() - t0,
        "peak_bytes": torch.cuda.max_memory_allocated(),
    }
    (args.out / "results.json").write_text(
        json.dumps(result, indent=1, allow_nan=False)
    )


if __name__ == "__main__":
    main()
