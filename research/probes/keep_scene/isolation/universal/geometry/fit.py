"""Bake hidden-token geometry into two ordinary Anima Joint2 adapters.

Run the planted control search once, then calibrate each trained slider on
its own training cache. The optional panel input JSON never enters the fit.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch
from lumen_studio.study.training import check_native_cache

from research.probes.keep_scene.isolation.native import (
    TargetCache,
    arguments,
    assets,
    attach,
    runtime,
    sha,
)
from research.probes.keep_scene.isolation.train import save
from research.probes.keep_scene.isolation.universal.geometry.climb import run as climb
from research.probes.keep_scene.isolation.universal.geometry.sample import Pairs
from research.probes.keep_scene.isolation.universal.geometry.tangent import (
    Rule,
    coordinates,
    differential,
    evaluate,
    project,
    relation,
)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


@torch.no_grad()
def capture(rt, net, network, cache, pairs):
    n = len(cache) // 2
    assert n == 80
    modules = dict(rt.transformer.named_modules())
    frozen = [modules[k] for k in net.names]
    data = Pairs(frozen, net.branches, n, pairs)
    start = monotonic()
    with data.attach(), network.scaled(1.0):
        for i in range(n):
            data.slot = i
            row = cache[20 * (i // 10) + i % 10]
            assert row["trajectory"] == "neutral" and row["position"] == i % 10
            pred = rt.predict(
                row["latent"].to(rt.device),
                row["timestep"],
                row["embedding"].to(rt.device),
            )
            # Muted calibration must leave the complete neutral pass unchanged.
            assert torch.equal(pred, row["neutral"].to(rt.device)), i
    torch.cuda.synchronize()
    print("captured", n, "frozen responses", round(monotonic() - start, 2))
    return data


def hidden_stats(y, f, u, v, rule):
    """Validation metrics on held-out training states at branch strength one."""
    y = y.float()
    base = coordinates(y, rule.centered)
    g0 = relation(base, rule.kind)
    terms = []

    def changes(weight):
        dt = differential(y, f, rule.kind, rule.centered, weight)
        disp = evaluate(f, weight)
        end = coordinates(y + disp, rule.centered)
        finite = relation(end, rule.kind) - g0
        return [dt.flatten(1), finite.flatten(1), disp.flatten(1)]

    ref, alt = changes(u), changes(v)
    for a, b in zip(ref, alt, strict=True):
        terms.extend([(a * a).mean(1), (b * b).mean(1), (a * b).mean(1)])
    return torch.stack(terms, -1)


def summary(rows):
    q = torch.cat(rows, 0).reshape(-1, 3, 3).double()
    den, num, dot = q.unbind(-1)
    eps = den.amax(0).clamp_min(1e-20) * 1e-10
    valid = den > eps
    count = valid.sum(0).clamp_min(1)
    rms = ((num / den.clamp_min(eps)).clamp_min(0).sqrt() * valid).sum(0) / count
    gain = ((dot / den.clamp_min(eps)) * valid).sum(0) / count
    return {
        "mean_layer_rms_ratio": rms.tolist(),
        "mean_layer_signed_gain": gain.tolist(),
        "eligible_layers": valid.sum(0).tolist(),
        "order": ["relation_derivative", "finite_change", "output_displacement"],
    }


@torch.no_grad()
def solve(data, rules, validate=True, chunk=8):
    stats = {name: [] for name in rules}
    solved = {name: [None] * len(data.branches) for name in rules}
    for ids, y, f, u in data.chunks(chunk):
        scale = torch.tensor(
            [data.branches[i].scale for i in ids], device=u.device, dtype=u.dtype
        )[:, None, None]
        for name, r in rules.items():
            if validate:
                # Six prompts fit, the remaining two report transfer of *hidden*
                # geometry. These numbers never choose or tune a method.
                k = (data.calls // 4) * 3
                part = project(y[:, :k], f[:, :k], u, r)
                stats[name].append(
                    hidden_stats(y[:, k:], f[:, k:], u * scale, part * scale, r)
                )
            result = project(y, f, u, r)
            for i, value in zip(ids, result, strict=True):
                solved[name][i] = value
    return solved, {name: summary(z) for name, z in stats.items() if z}


@torch.no_grad()
def learn(a, rt, task, rules):
    raw, meta, path = assets(a, task)
    cache = TargetCache(path, verify=True)
    assert check_native_cache(
        rt,
        cache,
        {
            "model_identity": rt.identity,
            "cache_fingerprint": meta["cache"],
            "response_shape": list(cache[0]["positive"].shape),
        },
    )
    dest = a.out / task
    dest.mkdir(parents=True, exist_ok=False)
    roots = {}
    with attach(rt, raw, meta) as (net, network):
        start = monotonic()
        pairs = capture(rt, net, network, cache, a.pairs)
        captured = monotonic() - start
        solved, diagnostic = solve(pairs, rules, not a.skip_diagnostic, a.chunk)
        torch.cuda.synchronize()
        elapsed = monotonic() - start
        write(dest / "held.json", diagnostic)
        for key, rule in rules.items():
            if key in diagnostic:
                print(task, key, diagnostic[key]["mean_layer_rms_ratio"])
            for b, v in zip(net.branches, solved[key], strict=True):
                b.up.weight.copy_(v)
            folder = dest / key
            folder.mkdir()
            report = save(
                net,
                folder,
                {
                    "step": 256,
                    "task": task,
                    "source": sha(raw),
                    "cache": meta["cache"],
                    "method": "token-pair-tangent-v1",
                    "name": key,
                    "rule": asdict(rule),
                    "calls": pairs.calls,
                    "pairs_per_call": a.pairs,
                    "capture_seconds": captured,
                    "calibration_seconds_all_variants": elapsed,
                    "verified_neutral": True,
                },
            )
            write(folder / "result.json", report)
            roots[key] = str((folder / "trial-256.safetensors").resolve())
    print(
        task, "preparation", round(elapsed, 3), "total", round(monotonic() - start, 3)
    )
    return roots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--rules", type=Path)
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--chunk", type=int, default=8)
    parser.add_argument("--skip-diagnostic", action="store_true")
    parser.add_argument("--only", nargs="+")
    a = parser.parse_args()
    assert 2 <= a.pairs <= 20 and a.chunk > 0
    a.out.mkdir(exist_ok=False, parents=True)
    if a.rules is None:
        rules = climb(a.out / "toy")
        del rules["raw"]
    else:
        rules = {k: Rule(**r) for k, r in json.loads(a.rules.read_text()).items()}
    # Fixed, non-searched cross-network control shared with AR and audio probes.
    rules.setdefault("pair-fixed", Rule())
    if a.only:
        rules = {name: rules[name] for name in a.only}
    if not rules or any(not k.replace("-", "").isalnum() for k in rules):
        raise ValueError("Need named rules")
    write(a.out / "rules.json", {k: asdict(r) for k, r in rules.items()})
    with runtime(a.model) as rt:
        roots = {task: learn(a, rt, task, rules) for task in a.tasks}
    write(a.out / "roots.json", roots)
    methods = [{"name": k, "parent": k} for k in rules]
    write(a.out / "methods.json", methods)
    write(
        a.out / "primary.json", [m for m in methods if not m["name"].endswith("-match")]
    )
    write(
        a.out / "curve.json",
        [
            {
                "name": m["name"] + f"-{round(100 * g):03}",
                "parent": m["name"],
                "gain": g,
            }
            for m in methods
            if not m["name"].endswith("-match")
            for g in [0.85, 1.0, 1.15]
        ],
    )


if __name__ == "__main__":
    main()
