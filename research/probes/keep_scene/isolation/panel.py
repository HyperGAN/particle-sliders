"""Render a fixed prompt panel with reloadable research adapters and ordinary weights."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from time import monotonic

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from research.probes.keep_scene.isolation.edit import Bake, Edit
from research.probes.keep_scene.isolation.measure import Measure, pixel_hash, read
from research.probes.keep_scene.isolation.native import (
    arguments,
    assets,
    attach,
    generate,
    record,
    runtime,
    sha,
)
from research.probes.keep_scene.isolation.routing import fold, routing
from research.probes.keep_scene.isolation.screen import features, score
from research.probes.keep_scene.isolation.timing import Profile, loader

FORMAT_FIRST = "joint2-isolation-research-v1"
FORMAT = "joint2-isolation-research-v2"


def verify_or_write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    text = json.dumps(data, indent=2, sort_keys=True, allow_nan=False)
    if path.exists():
        assert text == path.read_text(), path
    else:
        path.write_text(text)


def research_save(dest, net, raw, task, params, origin):
    """Unmodified tensor shapes, separate format including parent and optional timing."""
    metadata = {
        "format": FORMAT,
        "source": sha(raw),
        "derived_from": sha(origin),
        "task": task,
        "recipe": json.dumps(params, sort_keys=True),
    }
    with safe_open(raw, framework="pt") as f:
        reference = json.loads(f.metadata()["anima"])
    identity = {
        k: reference[k] for k in ("model_identity", "format", "architecture", "targets")
    }
    assert (
        identity["targets"] == net.names
        and identity["architecture"] == net.architecture
    )
    # The initial study's files only work next to the separate source. New files
    # carry their own model, architecture and target binding. Neither is a RAW.
    if dest.exists():
        with safe_open(dest, framework="pt") as f:
            if f.metadata()["format"] == FORMAT_FIRST:
                metadata["format"] = FORMAT_FIRST
    if metadata["format"] == FORMAT:
        metadata["identity"] = json.dumps(identity, sort_keys=True)
    before = {k: v.detach().contiguous() for k, v in net.state_dict().items()}
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        save_file(before, dest, metadata=metadata)
    with safe_open(dest, framework="pt") as f:
        assert f.metadata() == metadata
    after = load_file(dest, device="cuda:0")
    assert set(after) == set(before)
    assert torch.stack([(v == after[k]).all() for k, v in before.items()]).all()
    return sha(dest)


def configure(a, net, task, raw, method, roots):
    name = method["name"]
    parent = method.get("parent", "raw")
    source = raw if parent == "raw" else Path(roots[task][parent])
    if method.get("embedded"):
        from research.probes.keep_scene.isolation.universal.auto.bundle import TAG

        assert (
            set(method) <= {"name", "embedded", "gain", "parent"} and name not in a.pack
        )
        untagged = source
        source = Path(roots[task][method["embedded"]])
        with safe_open(source, framework="pt") as f:
            metadata = f.metadata()
            assert json.loads(metadata[TAG])["source"] == sha(untagged)
            if parent != "raw":
                with safe_open(untagged, framework="pt") as previous:
                    original = previous.metadata()
                assert original == {k: v for k, v in metadata.items() if k != TAG}
                assert original["purpose"] == "research-only-isolation"
                proof = json.loads(original["provenance"])
                assert (
                    proof["source"] == sha(raw)
                    and proof["task"] == task
                    and proof["arm"] == parent
                )
        net.load_state_dict(load_file(source, device="cuda:0"), strict=True)
        # Only the readout can differ from the specified untagged parent.
        baseline = load_file(untagged, device="cuda:0")
        assert set(net.state_dict()) == set(baseline)
        assert torch.stack(
            [(v == baseline[k]).all() for k, v in net.state_dict().items()]
        ).all()
        del baseline
    elif parent == "raw":
        net.load_state_dict(load_file(raw, device="cuda:0"), strict=True)
    else:
        with safe_open(source, framework="pt") as f:
            meta = f.metadata()
        if meta.get("format") in (FORMAT, FORMAT_FIRST):
            assert meta["task"] == task and meta["source"] == sha(raw)
            profile = json.loads(meta["recipe"]).get("profile")
            assert profile == method.get("profile")
        else:
            assert meta["purpose"] == "research-only-isolation"
            tag = json.loads(meta["provenance"])
            assert tag["task"] == task and tag["source"] == sha(raw)
        net.load_state_dict(load_file(source, device="cuda:0"), strict=True)
    if method.get("routing"):
        fold(net, method["routing"])
    if method.get("chart") and name in a.pack:
        raise ValueError("A research routing chart requires a custom forward pass")
    if method.get("edit") or method.get("matrix"):
        cfg = Edit(name, **method.get("edit", {}))
        custom = None
        if method.get("matrix"):
            custom = load_file(
                a.geometry / task / (method["matrix"] + ".safetensors"), device="cuda:0"
            )["matrix"]
        Bake(net, a.stats / task).transform(cfg, custom)
    data = {"source": sha(raw), "weights": sha(source), "method": method}
    if name in a.pack:
        path = a.out / "adapters" / task / (name + ".safetensors")
        data["packed"] = research_save(path, net, raw, task, method, source)
        net.load_state_dict(load_file(path, device="cuda:0"), strict=True)
    net.eval()
    return data


def paths(out, task, name, rows):
    return [out / task / name / (r["key"] + ".png") for r in rows]


def render(a, rt, net, network, task, rows, method, roots=None):
    profile = Profile(**method["profile"]) if "profile" in method else None
    dial = method.get("gain", 1.0)
    name = method["name"]
    files = paths(a.out, task, name, rows)
    duration = []
    ctx = loader(rt, net, profile) if profile else nullcontext()
    embedded = method.get("embedded")
    if embedded:
        from research.probes.keep_scene.isolation.universal.auto.bundle import automatic

        ctx = automatic(Path(roots[task][embedded]), net, runtime=rt)
    route = routing(net, method["chart"]) if method.get("chart") else nullcontext()
    with ctx as calls, route:
        if embedded and calls is None:
            raise ValueError("The loaded adapter lacks its activation readout")
        for i, (r, path) in enumerate(zip(rows, files, strict=True)):
            if calls is not None:
                calls.clear()
            expected = None
            stamp = path.with_suffix(".seconds.json")
            timed = getattr(a, "case_timing", False)
            if path.exists() and i > 0 and (not timed or stamp.exists()):
                if timed:
                    seen = json.loads(stamp.read_text())
                    assert (
                        seen["key"] == r["key"]
                        and seen["method"] == method
                        and seen["rgb"] == pixel_hash(read(path))
                    )
                    duration.append(seen["seconds"])
                continue
            if (
                i == 0
                and a.steps == 10
                and a.size == 512
                and method.get("name") in ("raw", "off")
            ):
                expected = (r.get("hashes") or {}).get("off" if dial == 0 else "old")
            if timed:
                torch.cuda.synchronize()
            t = monotonic()
            im = generate(rt, network, r, dial, steps=a.steps, size=a.size)
            if timed:
                torch.cuda.synchronize()
            duration.append(monotonic() - t)
            if profile:
                assert len(calls) == a.steps
                if a.steps == 10:
                    assert tuple(calls) == profile.weights()
            if embedded:
                assert len(calls) == a.steps and all(0 <= v <= 2 for v in calls)
                verify_or_write(path.with_suffix(".gains.json"), list(calls))
            rgb = record(im, path, expected, size=a.size)
            if timed:
                if stamp.exists():
                    seen = json.loads(stamp.read_text())
                    assert (
                        seen["key"] == r["key"]
                        and seen["method"] == method
                        and seen["rgb"] == rgb
                    )
                    duration[-1] = seen["seconds"]
                else:
                    verify_or_write(
                        stamp,
                        {
                            "key": r["key"],
                            "method": method,
                            "rgb": rgb,
                            "seconds": duration[-1],
                        },
                    )
            if i == 0 and (embedded or name in a.pack):
                control = generate(rt, network, r, 0.0, steps=a.steps, size=a.size)
                record(control, paths(a.out, task, "off", [r])[0], size=a.size)
    timefile = a.out / task / name / "duration.json"
    if getattr(a, "case_timing", False):
        assert len(duration) == len(rows)
        verify_or_write(timefile, duration)
    elif not timefile.is_file() and len(duration) == len(rows):
        timefile.write_text(json.dumps(duration))
    print("elapsed", task, name, len(duration), round(sum(duration), 2))
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--steps", type=int, choices=(8, 10, 12), default=10)
    p.add_argument("--size", type=int, choices=(512, 768), default=512)
    p.add_argument("--inputs", required=True, type=Path)
    p.add_argument("--shortlist", action="store_true")
    p.add_argument("--case-timing", action="store_true")
    p.add_argument("--methods", required=True, type=Path)
    p.add_argument("--roots", type=Path)
    p.add_argument("--pack", nargs="*", default=[])
    p.add_argument("--stats", type=Path)
    p.add_argument("--geometry", type=Path)
    a = p.parse_args()
    assert __debug__
    methods = json.loads(a.methods.read_text())
    names = [r["name"] for r in methods]
    assert len(set(names)) == len(names) and not set(names) & {"off", "raw"}
    assert set(a.pack) <= set(names)
    inputs = json.loads(a.inputs.read_text())
    roots = json.loads(a.roots.read_text()) if a.roots else {}
    metric = Measure(True)
    with runtime(a.model) as rt:
        for task in a.tasks:
            raw, meta, _ = assets(a, task)
            rows = inputs[task]
            verify_or_write(
                a.out / task / "inputs.json",
                {
                    "rows": rows,
                    "steps": a.steps,
                    **({"size": a.size} if a.size != 512 else {}),
                    "source": sha(raw),
                    "model": meta["model"],
                    "test": sha(a.inputs),
                },
            )
            assert len({r["key"] for r in rows}) == len(rows)
            with attach(rt, raw, meta) as (net, network):
                off_files = render(
                    a, rt, net, network, task, rows, {"name": "off", "gain": 0.0}
                )
                verify_or_write(
                    a.out / task / "off" / "hashes.json",
                    {
                        r["key"]: pixel_hash(read(f))
                        for r, f in zip(rows, off_files, strict=True)
                    },
                )
                ref = features(metric, task, off_files)
                for method in [{"name": "raw"}, *methods]:
                    data = configure(a, net, task, raw, method, roots)
                    key = method["name"]
                    verify_or_write(a.out / task / key / "source.json", data)
                    files = render(a, rt, net, network, task, rows, method, roots)
                    score(metric, task, key, ref, files, rows, a.out)
    if a.shortlist:
        from research.probes.keep_scene.isolation.screen import shortlist

        shortlist(a.out, a.tasks, names)


if __name__ == "__main__":
    main()
