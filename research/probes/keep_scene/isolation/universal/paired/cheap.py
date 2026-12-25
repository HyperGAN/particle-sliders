"""Can we predict the crossed correction without recomputing all teacher calls?

CUDA-only diagnostic on the two private training caches. Each validation fold
excludes both the current scene and the scene used as its counterfactual. Only
the unmodified responses are globally available. No test prompt is consulted.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from research.probes.keep_scene.isolation.native import (
    TargetCache,
    arguments,
    assets,
    sha,
)
from research.probes.keep_scene.isolation.universal.paired.anima import (
    OFFSETS,
    correction_field,
    crossed,
    dot,
    ratio,
    source,
    write,
)
from research.probes.keep_scene.isolation.universal.paired.cross import Rule

N_PROMPTS = 8
CONTEXT = OFFSETS[0]
SCENE_CYCLE = tuple((i * CONTEXT) % N_PROMPTS for i in range(N_PROMPTS))
assert len(set(SCENE_CYCLE)) == N_PROMPTS


def projection(z, onto):
    return ratio(dot(z, onto), dot(onto, onto))[:, None, None, None] * onto


def cap(delta, d, rule):
    weight = rule.cap * ratio(dot(d, d), dot(delta, delta)).sqrt()
    return delta * weight.clamp_max(1.0)[:, None, None, None]


def blind(d, half_contrast, rule):
    """Moment estimate of attenuation. Uses no positive comparison call.

    If d = effect - f*content and half_contrast = (content-other)/2
    with independent centered contents, then -E[d·h] / E[h·h] = f when
    effect has zero expected correlation with content. Use a row as sample.
    """
    h = half_contrast
    f = (-ratio(dot(h, d), dot(h, h))).clamp(0.0, 1.0)
    if rule.guard > 0:
        remaining = (1.0 - f).pow(4)
        f = f * remaining / (remaining + rule.guard**4)
    return cap(h * (rule.amount * f)[:, None, None, None], d, rule)


def aggregate(parts, d):
    """Compare corrections at equal weight per state in units of original effect."""
    ref2 = dot(d, d).clamp_min(1e-12)
    ref = parts[0]
    truth = ref - projection(ref, d)
    ref_energy = dot(ref, ref) / ref2
    truth_energy = dot(truth, truth) / ref2

    def metrics(guess):
        error = guess - ref
        orth = guess - projection(guess, d)
        error_orth = orth - truth
        z = dot(error, error) / ref2
        u = dot(error_orth, error_orth) / ref2
        kl = (dot(guess, guess) / ref2).mean()
        align = (dot(ref, guess) / ref2).mean()
        return {
            "relative_error": float(ratio(z.mean(), ref_energy.mean())),
            "non_scalar_error": float(ratio(u.mean(), truth_energy.mean())),
            "rms_in_effect_units": float(kl.sqrt()),
            "projection_on_reference": float(ratio(align, ref_energy.mean())),
            "projection_change_on_original": float((dot(guess, d) / ref2).mean()),
            "per_scene": ratio(
                z.view(8, -1).mean(-1), ref_energy.view(8, -1).mean(-1)
            ).tolist(),
            "per_step": ratio(
                z.view(-1, 10).mean(0), ref_energy.view(-1, 10).mean(0)
            ).tolist(),
        }

    return {
        "target_rms": float(ref_energy.mean().sqrt()),
        "target_non_scalar_fraction": float(
            ratio(truth_energy.mean(), ref_energy.mean())
        ),
        "measures": [metrics(p) for p in parts[1:]],
    }


def folds(count):
    # Each example i is an edge from i to i+3. For the held edge [0,1]
    # on this eight-cycle use only edges entirely within the other six nodes.
    assert count in (1, 2, 4)
    output = []
    for i in range(N_PROMPTS):
        train = [(i + SCENE_CYCLE[pos]) % N_PROMPTS for pos in (2, 4, 6, 3)[:count]]
        touched = set(train) | {(j + CONTEXT) % N_PROMPTS for j in train}
        assert len(train) == len(set(train)) == count
        assert not touched.intersection({i, (i + CONTEXT) % N_PROMPTS})
        output.append(train)
    return output


def design(parts, matrix):
    # Inputs are [8*2*10,C,H,W]. Each position has a different transfer law.
    def split(z):
        return z.flatten(2).mT.reshape(8, 2, 10, -1, z.shape[1]).transpose(1, 2)

    if matrix:
        zs = [split(x) for x in parts]
        return torch.cat([*zs, torch.ones_like(zs[0][..., :1])], dim=-1)
    return torch.stack([split(x).flatten(-2) for x in parts], dim=-1)


def predict(columns, target, fits, rule, d, *, matrix=False, first=False):
    """Tiny ridge fit. No high-dimensional matrix is needed for scalar coefficients."""
    z = design(columns, matrix)
    y = target.flatten(2).mT.reshape(8, 2, 10, -1, target.shape[1]).transpose(1, 2)
    if not matrix:
        y = y.flatten(-2).unsqueeze(-1)
    paths = slice(0, 1) if first else slice(None)
    x = z[:, :, paths].flatten(2, 3)
    labels = y[:, :, paths].flatten(2, 3)
    xtx = x.mT @ x
    xty = x.mT @ labels
    by_train = {}
    for count, scenes in fits.items():
        # There is one independent set of training edges per held edge.
        idx = torch.tensor(scenes, device=z.device, dtype=torch.long)
        gram = xtx[idx].sum(1)
        rhs = xty[idx].sum(1)
        norm = gram.diagonal(dim1=-2, dim2=-1).clamp_min(1e-8)
        coef = torch.linalg.solve(gram + 0.025 * torch.diag_embed(norm), rhs)
        pred = z.flatten(2, 3) @ coef
        full = pred.reshape(8, 10, 2, -1, target.size(1)).transpose(1, 2)
        delta = full.reshape(160, -1, target.size(1)).mT.reshape_as(target)
        assert torch.isfinite(delta).all()
        by_train[count] = cap(delta, d, rule)
    return by_train


@torch.no_grad()
def compare(base, fields, rule):
    assert len(fields) == 1
    n, p, x = base["neutral"], base["positive"], base["latent"]
    d = p - n
    h = (n - fields[0][:, 0]) * 0.5
    truth = correction_field(base, fields, rule)
    assert torch.isfinite(truth).all() and dot(truth, truth).mean() > 0
    # Normalize call counts to the 304 baseline predictions needed to make
    # the two full trajectories. 152 further neutral calls give h.
    methods = {}

    def add(name, result, calls):
        if name in methods:
            raise ValueError("Duplicate candidate")
        methods[name] = {
            "extra_calls": calls,
            **aggregate([truth, result], d)["measures"][0],
        }

    add("unchanged", torch.zeros_like(truth), 0)
    add("neutral-only", blind(d, h, rule), 152)
    add("cache-neutral", blind(d, n, rule), 0)
    add("cache-neutral-minus-state", blind(d, n - projection(n, x), rule), 0)
    # Diagnostic lower bound for every row-specific multiplicative rescaling.
    add("scalar-oracle", projection(truth, d), 304)
    add("exact", truth, 304)
    train = {k: folds(k) for k in (1, 2, 4)}
    for name, columns, matrix, first, need_control in (
        ("gain", [d], False, False, False),
        ("response", [n, d], False, False, False),
        ("state", [x, n, d], False, False, False),
        ("state-short", [x, n, d], False, True, False),
        ("channels", [x, n, d], True, False, False),
        ("channels-short", [x, n, d], True, True, False),
        ("contrast", [h, d], False, False, True),
    ):
        estimates = predict(columns, truth, train, rule, d, matrix=matrix, first=first)
        for count, guess in estimates.items():
            calls = (
                (152 + 19 * count) if need_control else ((20 if first else 38) * count)
            )
            add(f"{name}-{count}", guess, calls)
    assert abs(methods["unchanged"]["relative_error"] - 1.0) < 1e-6
    assert abs(methods["scalar-oracle"]["non_scalar_error"] - 1.0) < 2e-5
    summary = aggregate([truth], d)
    del summary["measures"]
    return {**summary, "folds": train, "methods": methods}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--rule", default="selected")
    a = parser.parse_args()
    assert __debug__ and torch.cuda.device_count() == 1
    assert torch.are_deterministic_algorithms_enabled()
    rule = Rule(**json.loads(a.rules.read_text())[a.rule])
    a.out.mkdir(parents=True, exist_ok=False)
    for task in a.tasks:
        started = monotonic()
        _, meta, path = assets(a, task)
        cache = TargetCache(path, verify=True, max_shards=8)
        rows = [cache[i] for i in range(len(cache))]
        assert cache.index["identity"]["split"] == "train"
        assert all(row["position"] == i % 10 for i, row in enumerate(rows))
        base = source(rows)
        fields, hashes = crossed(cache, a.fields / task, 1)
        original = json.loads((a.fields / task / "summary.json").read_text())
        assert original["cache"] == meta["cache"]
        assert all(original["hashes"][k] == h for k, h in hashes.items())
        summary = compare(base, fields, rule)
        manifest = {
            "task": task,
            "cache": meta["cache"],
            "rules": sha(a.rules),
            "rule": asdict(rule),
            "baseline_calls": 304,
            "controls": 1,
            "device": torch.cuda.get_device_name(),
            "seconds": monotonic() - started,
            "peak_bytes": torch.cuda.max_memory_allocated(),
            **summary,
        }
        write(a.out / f"{task}.json", manifest)
        print(
            task,
            "target and non-scalar fraction",
            round(summary["target_rms"], 4),
            round(summary["target_non_scalar_fraction"], 4),
        )
        for name, item in summary["methods"].items():
            print(
                task,
                name,
                item["extra_calls"],
                round(item["relative_error"], 4),
                round(item["non_scalar_error"], 4),
            )


if __name__ == "__main__":
    main()
