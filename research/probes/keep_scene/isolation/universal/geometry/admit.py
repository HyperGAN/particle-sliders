"""Collect geometry in an existing Anima cache validation pass.

This offline test repeats the stand-alone admission check for the archived
weights. In a fresh run watch() wraps the existing native admission check
before step 1. Discard the ephemeral tape after baking the edit at export.
"""

import argparse
from dataclasses import asdict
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
from research.probes.keep_scene.isolation.universal.geometry.climb import (
    STAT,
    TASKS,
    dataset,
    judge,
)
from research.probes.keep_scene.isolation.universal.geometry.fit import write
from research.probes.keep_scene.isolation.universal.geometry.frame_climb import (
    run as frame_search,
)
from research.probes.keep_scene.isolation.universal.geometry.passive import (
    Tape,
    joint_feature,
    paired_projection,
)
from research.probes.keep_scene.isolation.universal.geometry.tangent import (
    Rule,
    evaluate,
    project,
)
from research.probes.keep_scene.isolation.universal.geometry.transport import (
    fit as frame_fit,
)


def toy(folder):
    y, f, u, query, goal = dataset(range(7700, 7716))
    rule = Rule()
    strict = project(y, f, u, rule)
    report = {"tasks": TASKS, "metrics": STAT, "cases": {}}
    valid = torch.ones(y.shape[:2], dtype=torch.bool, device=y.device)
    for tag, teach in (
        ("no-teacher", None),
        ("unchanged", y),
        ("exact-target", y + evaluate(f, goal)),
        ("same-contamination", y + evaluate(f, u)),
        ("half-contamination", y + evaluate(f, (goal + u) * 0.5)),
        ("unrelated", y.roll(1, 1)),
        ("unaligned", y + evaluate(f, goal)),
        ("raw", None),
    ):
        if teach is None:
            out = strict if tag == "no-teacher" else u
        else:
            mask = valid if tag != "unaligned" else valid.logical_not()
            out, _, _ = paired_projection(y, teach, f, u, mask, rule)
            if tag in ("unchanged", "unaligned"):
                assert torch.equal(strict, out)
        result = judge(query, out, goal)
        report["cases"][tag] = result.mean(0).tolist()
    write(folder / "agreement.json", report)


def capture_admitted(rt, net, cache, request, pairs, repeat=False):
    layers = [rt.transformer.get_submodule(n) for n in net.names]
    calls = 2 * len(cache.index["shards"])
    tape = Tape(layers, calls, pairs, paired=True)
    timing = {}
    if repeat:
        torch.cuda.synchronize()
        start = monotonic()
        if not check_native_cache(rt, cache, request):
            raise RuntimeError("Original admission rejected")
        torch.cuda.synchronize()
        timing["untapped_admission_seconds"] = monotonic() - start
    torch.cuda.synchronize()
    start = monotonic()
    with tape.watch():
        if not check_native_cache(rt, cache, request):
            raise RuntimeError("Tapped admission rejected")
    torch.cuda.synchronize()
    timing["tapped_admission_seconds"] = monotonic() - start
    timing["tape_bytes"] = tape.nbytes
    return tape, timing


def project_admitted(tape, net, rules, chunk=8):
    solved = {name: [None] * len(net.branches) for name in rules}
    ratios = {name: [] for name in rules}
    feature = joint_feature(net.particles)
    for ids, y, f, u, aligned in tape.chunks(net.branches, feature, chunk):
        assert aligned is not None
        for name, (mode, rule) in rules.items():
            # Both strict and teacher-shaped variants see the same neutral
            # activations. The strict estimate does not inspect the goal.
            if mode == "transport":
                v, keep, total = paired_projection(
                    y[:, ::2], y[:, 1::2], f[:, ::2], u, aligned, rule
                )
                ratios[name].append(keep.sum(1) / total.sum(1).clamp_min(1e-20))
            elif mode == "frame":
                v = frame_fit(y[:, ::2], y[:, 1::2], f[:, ::2], u, aligned, rule)
            elif mode == "strict":
                v = project(y[:, ::2], f[:, ::2], u, rule)
            elif mode == "all":
                v = project(y, f, u, rule)
            else:
                raise ValueError(mode)
            for i, value in zip(ids, v, strict=True):
                solved[name][i] = value
    return solved, {k: float(torch.cat(v).mean()) for k, v in ratios.items() if v}


RULES = {
    "pair-admit": ("strict", Rule()),
    "pair-trust": ("transport", Rule()),
    "pair-absolute": ("transport", Rule(centered=False)),
    "pair-both": ("all", Rule()),
}


@torch.no_grad()
def bake(a, rt, task, rules):
    raw, meta, path = assets(a, task)
    cache = TargetCache(path, verify=True)
    request = {
        "model_identity": rt.identity,
        "cache_fingerprint": meta["cache"],
        "response_shape": list(cache[0]["positive"].shape),
    }
    roots = {}
    with attach(rt, raw, meta) as (net, _):
        tape, cost = capture_admitted(rt, net, cache, request, a.pairs, a.time_control)
        start = monotonic()
        solved, agreement = project_admitted(tape, net, rules)
        torch.cuda.synchronize()
        cost["all_solves_seconds"] = monotonic() - start
        print(task, cost, "allowed relation fraction", agreement)
        dest = a.out / task
        dest.mkdir()
        write(dest / "cost.json", cost)
        for name, (mode, rule) in rules.items():
            folder = dest / name
            folder.mkdir()
            for branch, new in zip(net.branches, solved[name], strict=True):
                branch.up.weight.copy_(new)
            report = save(
                net,
                folder,
                {
                    "step": 256,
                    "task": task,
                    "source": sha(raw),
                    "cache": meta["cache"],
                    "method": "token-pair-admission-v1",
                    "name": name,
                    "mode": mode,
                    "rule": asdict(rule),
                    "teacher_passes": tape.states,
                    "extra_passes_after_admission": 0,
                    "pairs_per_call": a.pairs,
                    "licensed_fraction": agreement.get(name),
                    **cost,
                },
            )
            write(folder / "result.json", report)
            roots[name] = str((folder / "trial-256.safetensors").resolve())
    return roots


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--pairs", type=int, default=24)
    parser.add_argument("--time-control", action="store_true")
    frames = [
        "frame-climb",
        "frame-default",
        "frame-flat-match",
        "frame-chord-match",
        "frame-unprotected",
    ]
    parser.add_argument(
        "--methods",
        choices=[*RULES, *frames],
        nargs="+",
        default=["pair-admit", "pair-trust"],
    )
    a = parser.parse_args()
    assert 2 <= a.pairs <= 64 and torch.cuda.device_count() == 1
    assert len(set(a.methods)) == len(a.methods)
    a.out.mkdir(exist_ok=False, parents=True)
    selected = dict(RULES)
    if any(k in RULES for k in a.methods):
        toy(a.out)
    if any(k in frames for k in a.methods):
        selected.update(
            {
                name: ("frame", rule)
                for name, rule in frame_search(a.out / "frame").items()
            }
        )
    rules = {name: selected[name] for name in a.methods}
    with runtime(a.model) as rt:
        roots = {task: bake(a, rt, task, rules) for task in a.tasks}
    write(a.out / "roots.json", roots)
    write(a.out / "methods.json", [{"name": k, "parent": k} for k in a.methods])
    write(
        a.out / "rules.json",
        {
            name: {"mode": rules[name][0], "rule": asdict(rules[name][1])}
            for name in a.methods
        },
    )


if __name__ == "__main__":
    main()
