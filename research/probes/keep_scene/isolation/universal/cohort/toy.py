"""Choose how much shared branch motion to remove using planted supervision."""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path
from time import monotonic

import torch

from research.probes.keep_scene.isolation.universal.cohort.fit import (
    Pool,
    Rule,
    arms,
    direction,
    grams,
)

DEV = "cuda:0"
NAMES = (
    "shared_bias",
    "aligned_motion",
    "weak",
    "clean",
    "unrelated",
    "desired_overlap",
    "novel_basis",
    "opposite",
)
TRAIN = (0, 1, 2, 3, 4, 5)
HEADS = (
    "loss",
    "gain",
    "other_power",
    "matched_error",
    "relative_motion",
    "relative_amplitude",
)
FILES = 4
DIM = 16
OUT = 48


@dataclass
class Trial:
    pool: Pool
    future: Pool
    settings: tuple

    def score(self, a, desired=False):
        # Index 4 has the same activation as the target, with the planted
        # unwanted component removed. Its weights never enter the estimator.
        p = self.future
        goal = 0 if desired else 4
        size = p.scale[:, goal].clamp_min(1e-12)
        proj = (p.cross(0, goal) * a).sum((-2, -1)) / size
        energy = p.metric(0, a, a) / size
        other = (energy - proj.square()).clamp_min(0.0)
        matched = other / proj.clamp_min(0.05).square()
        change = p.metric(0, a - p.eye, a - p.eye) / p.scale[:, 0]
        cost = other + 2 * (1 - proj).relu().square() + 0.5 * (proj - 1).relu().square()
        size_ratio = (energy * size / p.scale[:, 0]).clamp_min(0.0).sqrt()
        return torch.stack(
            [cost, proj, other, matched, change, size_ratio], -1
        ).reshape(-1, len(self.settings), len(HEADS))


@torch.no_grad()
def trial(seed, copies, settings, stress=False):
    g = torch.Generator(device=DEV).manual_seed(seed)
    batch = copies * len(settings)
    group = torch.tensor(settings, device=DEV).repeat(copies)

    def rnd(*shape):
        return torch.randn(batch, *shape, device=DEV, generator=g)

    def value(row):
        return torch.tensor(row, device=DEV, dtype=torch.float32)[group][
            :, None, None, None
        ]

    # The first four channels share a response, while others describe a
    # distinct slider. A rotation hides this factorization from the fitter.
    overlap = value([0.9, 0.7, 0.7, 0.75, 0.01, 0.8, 0.2, 0.9])
    repeat = value([1.0, 1.0, 0.5, 0.0, 1.0, 0.9, 1.0, 1.0])
    wanted = value([0.0, 0.0, 0.2, 1.0, 0.0, 1.0, 0.0, 0.0])
    offset = value([1.6, 0.1, 0.15, 0.2, 0.2, 0.3, 0.2, 0.3])
    width = value([0.25, 0.4, 0.7, 0.3, 0.5, 0.6, 0.4, 0.3])
    strength = torch.exp(0.25 * rnd(FILES, 1, 1))
    flip = torch.ones_like(strength)
    flip[:, 0] = torch.where((group == 7)[:, None, None], -1.0, 1.0)
    common = rnd(1, OUT, 4)
    shared = (overlap * common + (1 - overlap) * rnd(FILES, OUT, 4)) * repeat * flip
    private = rnd(FILES, OUT, 4) * width
    other = rnd(FILES, OUT, 12)
    full = torch.cat([shared + private, other], -1) * strength
    clean = torch.cat([wanted * shared + private, other], -1) * strength
    # Unknown bases and output magnitudes differ in each member.
    rotation = torch.linalg.qr(rnd(FILES, DIM, DIM)).Q
    u = full @ rotation
    goal = clean @ rotation
    basis = overlap * rnd(1, 24, 4) + (1 - overlap) * rnd(FILES, 24, 4)
    own = rnd(FILES, 24, 12)
    coord = torch.cat([basis, own], -1) / 24**0.5

    def features(n, check=False):
        x = rnd(1, n, 24)
        if check:
            x = x * (0.6 if stress else 1.1)
            if stress:
                x = x + 1.2 * rnd(1, 1, 24)
        linear = x @ coord
        h = torch.tanh(linear) + 0.2 * linear
        h[:, :, :, :4] += offset
        return h @ rotation

    fit = features(96)
    check = features(104, True)
    return Trial(
        Pool(grams(fit), grams(u)),
        Pool(
            grams(torch.cat([check, check[:, :1]], 1)),
            grams(torch.cat([u, goal[:, :1]], 1)),
        ),
        settings,
    )


def controls():
    generator = torch.Generator(device=DEV).manual_seed(6551)

    def r(*shape):
        return torch.randn(*shape, dtype=torch.float64, device=DEV, generator=generator)

    x, u = r(8, 4, 53, 16), r(8, 4, 32, 16)
    pool = Pool(grams(x), grams(u))
    a = r(8, 16, 16)
    y = x @ u.mT
    changed = x[:, 0] @ a @ u[:, 0].mT
    torch.testing.assert_close(pool.scale, (y * y).sum((-1, -2)))
    torch.testing.assert_close(
        (a * pool.cross(0, 2)).sum((-2, -1)), (changed * y[:, 2]).sum((-2, -1))
    )
    torch.testing.assert_close(pool.metric(0, a, a), changed.square().sum((-1, -2)))
    # Rotate each file's rank coordinates independently. All branch outputs
    # and both signed corrections must agree in host coordinates.
    x[:, 1:] = 0.73 * x[:, :1] + 0.27 * x[:, 1:]
    u[:, 1:] = 0.6 * u[:, :1] + 0.4 * u[:, 1:]
    rot = torch.linalg.qr(r(8, 4, 16, 16)).Q
    before = Pool(grams(x), grams(u))
    after = Pool(grams(x @ rot), grams(u @ rot))
    first, _ = arms(before, 0, [1, 2, 3], Rule(), generator)
    second, _ = arms(after, 0, [1, 2, 3], Rule(), generator)
    for k in ("cohort", "cohort-reverse"):
        torch.testing.assert_close(first[k], rot[:, 0] @ second[k] @ rot[:, 0].mT)
    # Positive and null controls have equal fit displacement and power.
    ref = first["cohort"] - before.eye
    assert before.metric(0, ref, ref).sum() > 0.0
    for k in ("cohort", "cohort-reverse", "cohort-null"):
        d = first[k] - before.eye
        torch.testing.assert_close(before.metric(0, d, d), before.metric(0, ref, ref))
        torch.testing.assert_close(
            before.metric(0, first[k], first[k]), before.scale[:, 0]
        )
    # Zero donors give the identity even with no confidence weighting.
    u[:, 1:] = 0.0
    empty = Pool(grams(x), grams(u))
    skip, _ = arms(empty, 0, [1, 2, 3], Rule(confidence=0), generator)
    for v in skip.values():
        torch.testing.assert_close(v, empty.eye)


def search(study):
    group = study.pool
    cache = {}
    scores = {}

    def assess(law):
        if law not in scores:
            if law.ridge not in cache:
                cache[law.ridge] = direction(
                    group, 0, group.projection(0, [1, 2, 3], law.ridge)
                )
            m = study.score(cache[law.ridge].apply(law)).mean((0, 1))
            assert torch.isfinite(m).all()
            scores[law] = m.tolist()
        return scores[law][0]

    zero = Rule(strength=0.0)
    grid = [
        zero,
        *[
            Rule(*values)
            for values in product(
                (0.001, 0.03, 0.2), (0.0, 0.5, 1.5), (0.5, 1.0, 2.0), (0.5, 1.0, 1.5)
            )
        ],
    ]
    best = min(grid, key=assess)
    path = [best]
    for step in (1.0, 0.5, 0.25, 0.125):
        nearby = [best]
        for name, low, high, d in (
            ("ridge", 0.0002, 0.4, 0.03),
            ("confidence", 0.0, 3.0, 0.5),
            ("limit", 0.1, 4.0, 0.5),
            ("strength", 0.0, 2.0, 0.4),
        ):
            nearby.extend(
                [
                    replace(
                        best,
                        **{
                            name: max(
                                low, min(high, getattr(best, name) + step * m * d)
                            )
                        },
                    )
                    for m in (-1, 1)
                ]
            )
        best = min(nearby, key=assess)
        path.append(best)
    return best, {
        "n": len(scores),
        "initial_count": len(grid),
        "raw": scores[zero],
        "path": [[asdict(l), scores[l]] for l in path],
    }


def audit(study, rule):
    generator = torch.Generator(device=DEV).manual_seed(48581)
    models, fit = arms(study.pool, 0, [1, 2, 3], rule, generator)
    models["no-confidence"] = fit.apply(replace(rule, confidence=0))
    models["preset"] = fit.apply(Rule())
    # A completely separate donor is reserved as an evaluation reference.
    pair = direction(study.pool, 0, study.pool.projection(0, [1, 2], rule.ridge))
    models["two-donor"] = pair.apply(rule)
    residual = study.future
    tests = {k: study.score(v) for k, v in models.items()}
    assert all(torch.isfinite(v).all() for v in tests.values())
    groups = {
        NAMES[i]: {k: v[:, j].mean(0).tolist() for k, v in tests.items()}
        for j, i in enumerate(study.settings)
    }
    groups["unchanged_shared_bias_wanted"] = {
        k: study.score(v, True)[:, 0].mean(0).tolist() for k, v in models.items()
    }
    estimates = {
        k: residual.cosine(0, 3, models[k])
        .reshape(-1, len(study.settings))
        .mean(0)
        .tolist()
        for k in ("raw", "two-donor")
    }
    return {"scores": groups, "third_peer": estimates}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    assert __debug__ and torch.cuda.device_count() == 1
    torch.use_deterministic_algorithms(True)
    t0 = monotonic()
    controls()
    law, fit = search(trial(12741, 48, TRAIN))
    data = {
        "law": asdict(law),
        "columns": HEADS,
        "settings": NAMES,
        "search": fit,
        "independent": audit(trial(87239, 64, tuple(range(8))), law),
        "shift": audit(trial(114101, 64, tuple(range(8)), True), law),
    }
    data.update(
        seconds=monotonic() - t0, peak_mib=torch.cuda.max_memory_allocated() / 2**20
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=1)
    print("cohort", law, fit["n"], data["seconds"], data["peak_mib"])
    for key, v in data["independent"]["scores"].items():
        print(key, v["raw"][:3], v["cohort"][:3])


if __name__ == "__main__":
    main()
