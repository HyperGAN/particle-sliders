"""Paired native development loop. Writes per-image results and keeps every render."""

import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import load_file

from research.probes.keep_scene.isolation.edit import Bake, first, read_edits
from research.probes.keep_scene.isolation.measure import (
    Measure,
    cases,
    convert,
    distances,
    pixel_hash,
    read,
    references,
)
from research.probes.keep_scene.isolation.native import (
    DIAGNOSTICS,
    arguments,
    assets,
    attach,
    generate,
    record,
    runtime,
)


def options():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--stats", type=Path, required=True)
    p.add_argument("--control", action="store_true")
    p.add_argument("--edits", type=Path)
    p.add_argument("--score-only", action="store_true")
    p.add_argument("--inputs", type=Path, help="task -> list of prompt, seed, key")
    p.add_argument(
        "--parents", type=Path, help="mapping of experimental parents by task"
    )
    p.add_argument("--geometry", type=Path, help="folder with named changes of basis")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--secondary", action="store_true")
    p.add_argument("--baselines", action="store_true")
    return p


def references_dev(root, stats, task, scenes, diagnostics):
    keys = [r["key"] for r in scenes]
    for name, folder in references(root)[task].items():
        for label in ("old", "new"):
            ep = name if label == "old" else f"line32-{name}"
            paths = [folder / (k + "-" + label + ".png") for k in keys]
            if name == "raw":
                assert [r["hashes"][label] for r in scenes] == [
                    pixel_hash(read(p)) for p in paths
                ]
            yield ep, paths
    if diagnostics:
        for name in DIAGNOSTICS:
            if name not in ["restored", "euler"]:
                yield name, [stats / task / name / (k + ".png") for k in keys]


def split(items, n):
    for i in range(0, len(items), n):
        yield items[i : i + n]


@torch.inference_mode()
def features(metric, task, paths):
    feats = [
        metric.encode([read(p) for p in group], task) for group in split(paths, 12)
    ]
    return {k: torch.cat([f[k] for f in feats]) for k in feats[0]}


@torch.inference_mode()
def score(metric, task, name, ref, paths, scenes, out):
    now = features(metric, task, paths)
    d = distances(ref, now)
    folder = out / task / name
    folder.mkdir(parents=True, exist_ok=True)
    result = [
        dict(
            task=task,
            name=name,
            key=r["key"],
            seed=r["seed"],
            sha=pixel_hash(read(p)),
            **vals,
        )
        for r, p, vals in zip(scenes, paths, convert(d), strict=True)
    ]
    fname = folder / "metrics.json"
    fname.write_text(json.dumps(result, indent=1, allow_nan=False))
    avg = {k: round(v.mean().item(), 4) for k, v in d.items()}
    print(
        task,
        name,
        " ".join(
            f"{k}={v}"
            for k, v in avg.items()
            if k in ["m", "gram", "cls", "edge", "m2", "low"]
        ),
    )


def batch(a, rt, metric, task, items):
    raw, meta, _ = assets(a, task)
    dev = a.inputs is None
    scenes = cases(task) if dev else json.loads(a.inputs.read_text())[task]
    assert len({r["key"] for r in scenes}) == len(scenes)
    dest = a.out / task

    def paths(name):
        return [dest / name / (r["key"] + ".png") for r in scenes]

    def render(name, dial, network):
        imgs = paths(name)
        for r, p in zip(scenes, imgs):
            if not p.exists():
                record(generate(rt, network, r, dial, a.steps), p)
        return imgs

    if dev:
        assert a.steps == 10
        off = [
            references(a.root)[task]["raw"] / (r["key"] + "-off.png") for r in scenes
        ]
        ref = features(metric, task, off)
        for name, imgs in references_dev(a.root, a.stats, task, scenes, a.control):
            score(metric, task, name, ref, imgs, scenes, a.out)
    if a.score_only:
        return
    with attach(rt, raw, meta) as (net, network):
        if not dev:
            ref = features(metric, task, render("off", 0.0, network))
            if a.baselines:
                score(
                    metric, task, "raw", ref, render("raw", 1.0, network), scenes, a.out
                )
        parent = "raw"
        bake = Bake(net, a.stats / task)
        for e in items:
            start = monotonic()
            if e.parent != parent:
                parent = e.parent
                if parent == "raw":
                    net.load_export(raw, model_identity=rt.identity)
                else:
                    src = json.loads(a.parents.read_text())[task][parent]
                    net.load_state_dict(load_file(src, device="cuda:0"), strict=True)
                bake = Bake(net, a.stats / task)
            custom = None
            if e.mode != "ordinary":
                custom = load_file(
                    a.geometry / task / (e.mode + ".safetensors"), device="cuda:0"
                )["matrix"]
            bake.transform(e, custom)
            imgs = render(e.name, 1.0, network)
            score(metric, task, e.name, ref, imgs, scenes, a.out)
            print("time", e.name, round(monotonic() - start, 2))


@torch.inference_mode()
def shortlist(out, tasks, labels):
    """Inspect the development runs using the same strength floor as confirmation."""
    from research.probes.keep_scene.isolation.report import (
        NAMES,
        relative,
        rows,
        tensor,
    )

    def values(task):
        den = tensor(rows(out, task, "raw")).mean(0)
        assert (den[:2] > 0).all()
        x = torch.stack([tensor(rows(out, task, k)).mean(0) for k in labels])
        return relative(den, x)

    ratio = torch.stack([values(task) for task in tasks], 1)
    strength = (ratio[:, :, 0] >= 0.95).all(1) & (ratio[:, :, 1:3] >= 0.90).flatten(
        1
    ).all(1)
    order = (ratio[:, :, 3].mean(1) + 2 * (~strength).float()).argsort().tolist()
    summary = {}
    for idx in order:
        name = labels[idx]
        r = ratio[idx].tolist()
        summary[name] = {
            t: dict(zip(NAMES, z, strict=True)) for t, z in zip(tasks, r, strict=True)
        }
        print(
            "candidate",
            name,
            "*" if strength[idx] else "-",
            " ".join(
                f"{s[0] * 100:.1f}/{100 * (1 - s[3]):.1f}/{100 * (1 - s[4]):.1f}"
                for s in r
            ),
        )
    (out / "shortlist.json").write_text(json.dumps(summary, indent=1, allow_nan=False))


def main():
    a = options().parse_args()
    # A native calibration can optionally run immediately before this screen.
    # Its files remain independently reloadable. No implicit refit on a changed path.
    calibrate = None
    spec = json.loads(a.edits.read_text()) if a.edits else None
    if isinstance(spec, dict):
        from research.probes.keep_scene.isolation.edit import Edit

        calibrate = spec["calibrate"]
        assert calibrate["kind"] == "clock" and a.parents
        items = [Edit(**cfg) for cfg in spec["edits"]]
        assert len({x.name for x in items}) == len(items)
    else:
        items = read_edits(a.edits) if a.edits else list(first())
    a.out.mkdir(parents=True, exist_ok=True)
    design = {
        "edits": [e.asdict() for e in items],
        "steps": a.steps,
        "secondary": a.secondary,
        "cases": json.loads(a.inputs.read_text()) if a.inputs else "dev",
        "tasks": a.tasks,
    }
    if calibrate:
        design["calibrate"] = calibrate
    d = a.out / "design.json"
    s = json.dumps(design, indent=1)
    assert not d.is_file() or d.read_text() == s
    d.write_text(s)
    metric = Measure(secondary=a.secondary)
    if a.score_only:
        for task in a.tasks:
            batch(a, None, metric, task, items)
    else:
        with runtime(a.model) as rt:
            if calibrate:
                from research.probes.keep_scene.isolation.clock_gate import run

                params = argparse.Namespace(**vars(a))
                params.samples = calibrate["samples"]
                params.keep = calibrate.get("keep", False)
                params.only = None
                params.out = a.out.parent / calibrate["folder"]
                for task in a.tasks:
                    if not (params.out / task).exists():
                        run(params, rt, task)
            for task in a.tasks:
                batch(a, rt, metric, task, items)
        if a.secondary and items:
            shortlist(a.out, a.tasks, [e.name for e in items])


if __name__ == "__main__":
    main()
