"""Position allocation in two archived Anima Turbo sliders. No image scoring.

The solver uses only six original training prompts. Inspect two remaining
training prompts after selecting the rule and the global control strength.
These prompts test the post-fit operation, not generalization of the original
slider. All edits are constant matrices in a normal Joint2 checkpoint.
"""

import argparse
import json
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch
from lumen_studio.contracts import canonical, digest
from lumen_studio.particles import JOINT2_FORMAT
from lumen_studio.study.training import check_native_cache
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from research.probes.keep_scene.isolation.edit import verify_names
from research.probes.keep_scene.isolation.native import (
    TargetCache,
    arguments,
    assets,
    attach,
    runtime,
    sha,
)
from research.probes.keep_scene.isolation.universal.where.allocation import (
    Rule,
    field_metrics,
    moments,
    signal,
    solve,
)
from research.probes.keep_scene.isolation.universal.where.toy import ARMS, dump, run

FIT = tuple(range(6))
CHECK = (6, 7)
STEPS = (0, 2, 5, 8)
IMAGE = (0, 1, 2, 3, 4, 7)
SHUFFLE = 8148


def patches(z):
    # Cosmos flattens [frame, height, width] after patching and unflattens
    # the projection as [patch height, patch width, patch time, channel].
    batch, channels, frames, h, w = z.shape
    assert z.is_cuda and batch == frames == 1 and h % 2 == w % 2 == 0
    blocks = z.reshape(channels, h // 2, 2, w // 2, 2)
    return blocks.permute(1, 3, 2, 4, 0).reshape(-1, 4 * channels)


@dataclass
class Row:
    group: int
    step: int
    args: tuple
    neutral: torch.Tensor
    goal: torch.Tensor

    def predict(self, rt):
        return patches(rt.predict(*self.args) - self.neutral)


def rows(rt, cache, groups):
    result = []
    for group in groups:
        for step in STEPS:
            r = cache[20 * group + step]
            assert r["position"] == step and r["trajectory"] == "neutral"
            n, p = (r[side].to(rt.device) for side in ("neutral", "positive"))
            args = (
                r["latent"].to(rt.device),
                r["timestep"],
                r["embedding"].to(rt.device),
            )
            result.append(Row(group, step, args, n, patches(p - n)))
    return result


def clock():
    torch.cuda.synchronize()
    return monotonic()


def capture(rt, net, train, raw, rule):
    ids = [i for i in range(len(net.names)) if i % 8 in IMAGE]
    up = raw[ids]
    k = up.mT @ up
    p, rank = len(train[0].goal), up.size(-1)
    f = up.new_empty((len(ids), p, rank))
    shape = (len(FIT), len(ids), 2, rank, rank)
    stats = {key: up.new_zeros(shape) for key in ("where", "where-shuffle")}
    seen = [0] * len(ids)
    rng = torch.Generator(device=rt.device).manual_seed(SHUFFLE)
    reference = []

    def capture_input(j):
        def receive(_, inputs):
            x = inputs[0].reshape(-1, rank)
            assert seen[j] == index and x.shape == (p, rank)
            f[j].copy_(x)
            seen[j] += 1

        return receive

    with ExitStack() as hooks:
        for j, i in enumerate(ids):
            h = net.branches[i].up.register_forward_pre_hook(capture_input(j))
            hooks.callback(h.remove)
        for index, row in enumerate(train):
            response = row.predict(rt)
            assert all(n == index + 1 for n in seen)
            d = signal(row.goal, response, rule.contrast)
            order = torch.randperm(p, generator=rng, device=rt.device)
            stats["where"][row.group] += moments(f, d, k)
            stats["where-shuffle"][row.group] += moments(f, d[order], k)
            reference.append(field_metrics(response, row.goal))

    variants, diagnostics = {}, {}
    for name, collection in stats.items():
        v, report = solve(collection, up, rule)
        assert torch.isfinite(v).all() and torch.isfinite(report).all()
        full = raw.clone()
        full[ids] = v
        variants[name] = full
        diagnostics[name] = {
            "columns": [
                "crossfit_multiplier",
                "projection_change",
                "relative_update_rms",
            ],
            "mean": report.mean(0).tolist(),
            "role_order": IMAGE,
            "role_means": report.reshape(-1, len(IMAGE), 3).mean(0).tolist(),
            "maximum_absolute_projection_change": float(report[:, 1].abs().max()),
        }
    return variants, diagnostics, torch.stack(reference)


def apply(net, weights):
    assert weights.is_cuda and torch.isfinite(weights).all()
    for b, w in zip(net.branches, weights, strict=True):
        b.up.weight.copy_(w)


def field(rt, rows):
    matrix = torch.stack([field_metrics(row.predict(rt), row.goal) for row in rows])
    assert torch.isfinite(matrix).all()
    return matrix


def summary(m):
    return {
        "columns": ["teacher_projection", "orthogonal_rms", "quiet_rms"],
        "mean": m.mean(0).tolist(),
        "by_step": m.reshape(-1, len(STEPS), 3).mean(0).tolist(),
        "rows": m.tolist(),
    }


def match(rt, net, raw, train, reference, fitted):
    """Match mean teacher projection with one scalar over ALL old up weights.

    Two extra measurements allow one secant correction for nonlinearity.
    Keep the closest measured value, and report any mismatch explicitly.
    """
    y0, target = (float(x[:, 0].mean()) for x in (reference, fitted))
    observed = [(1.0, y0)]
    x = target / y0 if abs(y0) > 1e-8 else 1.25
    for _ in range(2):
        x = max(0.05, min(3.0, x))
        if any(abs(x - old) < 1e-7 for old, _ in observed):
            break
        apply(net, raw * x)
        y = float(field(rt, train)[:, 0].mean())
        prev_x, prev_y = observed[-1]
        observed.append((x, y))
        if abs(y - prev_y) < 1e-8:
            break
        x += (target - y) * (x - prev_x) / (y - prev_y)
    gain, actual = min(observed, key=lambda pair: abs(pair[1] - target))
    return gain, {
        "target": target,
        "probes": observed,
        "gain": gain,
        "actual": actual,
        "calibration_error": actual - target,
    }


def packet(rt, net, dest, raw, info):
    """Keep the native geometry and a new private provenance stamp."""
    with safe_open(raw, framework="pt") as f:
        source = json.loads(f.metadata()["anima"])
    header = {
        **source,
        "weights": "research-only-isolation",
        "manifest_sha256": digest(info),
    }
    data = {k: v.detach().contiguous().clone() for k, v in net.state_dict().items()}
    original = load_file(raw, device="cuda:0")
    assert data.keys() == original.keys()
    allowed = {
        f"branches.{i}.up.weight"
        for i in range(len(net.names))
        if info["arm"] == "where-gain" or i % 8 in IMAGE
    }
    assert allowed <= data.keys()
    assert torch.stack(
        [(v == original[k]).all() for k, v in data.items() if k not in allowed]
    ).all()
    assert torch.stack([torch.isfinite(v).all() for v in data.values()]).all()
    dest.parent.mkdir(parents=True, exist_ok=False)
    save_file(
        data,
        dest,
        metadata={
            "purpose": header["weights"],
            "anima": canonical(header),
            "provenance": canonical(info),
        },
    )
    assert net.load_export(dest, model_identity=rt.identity) == header
    restored = net.state_dict()
    assert data.keys() == restored.keys()
    assert torch.stack([(v == restored[k]).all() for k, v in data.items()]).all()
    return {"sha256": sha(dest), "bytes": dest.stat().st_size, "native_reload": True}


@torch.no_grad()
def fit(args, rt, task, rule, recipe):
    raw, meta, path = assets(args, task)
    folder = args.out / task
    folder.mkdir(parents=True, exist_ok=False)
    cache = TargetCache(path, verify=True)
    assert len(cache) == 160 and cache.index["identity"]["split"] == "train"
    assert len({cache[i * 20]["row"]["neutral"] for i in (*FIT, *CHECK)}) == 8
    assert tuple(rt.transformer.config.patch_size) == (1, 2, 2)
    assert check_native_cache(
        rt,
        cache,
        {
            "model_identity": rt.identity,
            "cache_fingerprint": meta["cache"],
            "response_shape": list(cache[0]["positive"].shape),
        },
    )
    info = {
        "task": task,
        "source": sha(raw),
        "cache": meta["cache"],
        "step": 256,
        "method": "within-row-position-allocation",
        "rule": asdict(rule),
        "recipe_sha256": sha(recipe),
        "fit_prompts": FIT,
        "held_prompts": CHECK,
        "steps": STEPS,
        "shuffle_seed": SHUFFLE,
        "roles": IMAGE,
    }
    paths, checks = {}, {}
    with attach(rt, raw, meta) as (net, network), network.scaled(1.0):
        assert net.format == JOINT2_FORMAT
        verify_names(net.names)
        net.requires_grad_(False)
        original = torch.stack([b.up.weight for b in net.branches])
        torch.cuda.reset_peak_memory_stats()
        start = clock()
        train = rows(rt, cache, FIT)
        changes, solver, base = capture(rt, net, train, original, rule)
        elapsed = clock() - start
        print(task, "fit", elapsed, "s", solver)
        apply(net, changes["where"])
        candidate = field(rt, train)
        gain, control = match(rt, net, original, train, base, candidate)
        changes["where-gain"] = original * gain
        diagnostic_time = clock() - start - elapsed
        print(task, "gain control", control)
        dump(
            folder / "fit.json",
            {
                "info": info,
                "solver": solver,
                "reference": summary(base),
                "candidate": summary(candidate),
                "control": control,
                "fit_forwards": len(train),
                "fit_seconds": elapsed,
                "control_forwards": len(control["probes"]) * len(train),
                "control_seconds": diagnostic_time,
                "peak_bytes": torch.cuda.max_memory_allocated(),
            },
        )
        # No subsequent measurement feeds selection or changes a coefficient.
        held = rows(rt, cache, CHECK)
        apply(net, original)
        checks["raw"] = {"field": summary(field(rt, held))}
        print(task, "raw", checks["raw"]["field"]["mean"])
        for arm in ARMS[1:]:
            apply(net, changes[arm])
            dest = folder / arm / "trial-256.safetensors"
            stamp = {**info, "arm": arm, "gain": gain if arm == "where-gain" else 1.0}
            entry = packet(rt, net, dest, raw, stamp)
            entry["field"] = summary(field(rt, held))
            checks[arm] = entry
            paths[arm] = str(dest.absolute())
            print(task, arm, entry["field"]["mean"])
            dump(folder / "checks.json", checks)
        apply(net, original)
        state, source = net.state_dict(), load_file(raw, device="cuda:0")
        assert torch.stack([(v == source[k]).all() for k, v in state.items()]).all()
    return paths


def main():
    parser = argparse.ArgumentParser()
    arguments(parser)
    parser.add_argument("--recipe", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    recipe = args.recipe
    if recipe is None:
        run(args.out / "toy")
        recipe = args.out / "toy" / "recipe.json"
    rule = Rule(**json.loads(recipe.read_text())["rule"])
    roots = {}
    with runtime(args.model) as rt:
        for task in args.tasks:
            roots[task] = fit(args, rt, task, rule, recipe)
            dump(args.out / "roots.json", roots)
    methods = [{"name": name, "parent": name} for name in ARMS[1:]]
    for name in ("methods", "edits"):
        dump(args.out / (name + ".json"), methods)


if __name__ == "__main__":
    main()
