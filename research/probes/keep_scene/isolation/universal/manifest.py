"""Construct a replay manifest only from verified, already exported copies.

Reads no held-out prompt or image. The alternate seeds here are for smoke
tests on the first four existing development prompts per slider.
"""

import argparse
import base64
import hashlib
import json
from pathlib import Path

from research.probes.keep_scene.isolation import seal

TUNE = "4bf5d035bef5048c570276c307a30c6400114e632f8cc3bbcc0b796f6720dca2"
TASKS = ("fur", "glass")
AUTO = {
    "cold-h1": "cold-h1",
    "cold-delay3": "cold-delay3",
    "loud185": "loud185",
    "loud200": "loud200",
    "shoulder": "shoulder",
    "finish": "finish",
}
BAKED = "learn-high-x103"


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        assert seal.read(path) == data
    else:
        with path.open("x") as f:
            json.dump(data, f, indent=1, allow_nan=False, sort_keys=True)


def copies(u, tasks):
    base = u / "paired/stock01"
    hits = seal.read(base / "verified.json")
    ready = {}
    for task in tasks:
        p = base / "copies" / (task + "-" + BAKED + ".safetensors")
        (row,) = [r for r in hits if r["filename"] == p.name]
        assert row["sha256"] == seal.digest(p) and row["matches"] == 10
        ready[task] = {BAKED: str(p)}
    return ready


INTENDED = {
    "cold-h1": (0, 1.55, 1.7),
    "cold-delay3": (0, 1.7, 1.7),
    "loud185": (0, 1.85, 1.85),
    "loud200": (0, 2, 2),
    "finish": (0, 1.55, 2),
    "finish-dual": (0, 1.55, 2),
    "early-quarter": (0.25, 1.55, 1.55),
    "early-half": (0.5, 1.5, 1.5),
    "early-soft": (0.75, 1.25, 1.25),
}


def load_header(p):
    with p.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        assert 2 <= n <= 100_000_000
        header = json.loads(f.read(n))
        return header["__metadata__"]


def automatic(u, key, files):
    """Bind the actual released head and its intended ten-step schedule."""
    combined = key.startswith("mix-")
    if combined:
        meta = seal.read(u / "surgery/combined01/receipts.json")[key]
        head_sha = meta["head"]
    elif key in AUTO:
        base = u / "auto/levels"
        meta = seal.read(base / "receipts.json")[key]
        source = base / (key + ".safetensors")
        head_sha = meta["head"]
    else:
        base = u / "auto/sweep01"
        meta = seal.read(base / "receipts.json")[key]
        source = base / "heads" / key / "shared.safetensors"
        head_sha = meta["sha"]
    label = "delay3" if combined else key.removeprefix("cold-")
    if combined or key.startswith("cold-"):
        source = u / "auto/cold" / label / "shared.safetensors"
        data = seal.read(source.parent / "fit.json")
        assert data["sha"] == head_sha and data["provenance"] == load_header(source)
    assert seal.digest(source) == head_sha
    record = load_header(source)
    assert (
        record["target"] == label
        and record["training_source"] == "synthetic-backbone-prefix"
    )
    if key == "shoulder":
        steps = [0, 0, 0.5] + [1.7] * 7
    else:
        a, b, c = INTENDED["cold-delay3" if combined else key]
        steps = [a] * 3 + [b] * 4 + [c] * 3
    assert meta["gains"] == steps
    receipts = meta["sliders"]
    for task in TASKS:
        expected = receipts[task]
        copy = Path(files[task][key])
        assert seal.digest(copy) == expected["packed_sha256"]
        assert (
            expected["head_sha256"] == head_sha
            and expected["unchanged_tensor_count"] == 2249
        )
        if combined:
            parent = Path(files[task][meta["parent"]])
            assert seal.digest(parent) == expected["source_sha256"]
            origin = json.loads(load_header(parent)["provenance"])
            assert (
                origin["source"] == expected["original_sha256"]
                and origin["arm"] == meta["parent"]
                and origin["task"] == task
            )
        tag = json.loads(load_header(copy)["particle_activation_research_v1"])
        assert tag["branch"] == 0 and tag["layout"] == "sample"
        assert tag["source"] == expected["source_sha256"]
        payload = base64.b64decode(tag["head"], validate=True)
        assert payload == source.read_bytes()
        assert hashlib.sha256(payload).hexdigest() == head_sha == tag["checksum"]
    return {
        "implementation": "embedded",
        "head": head_sha,
        "target": label,
        "backbone": record["backbone"],
        "intended": steps,
        "sliders": receipts,
        "parent": meta.get("parent", "raw"),
    }


def combine(out, u, dials, editions, extra):
    assert "raw" not in editions and "off" not in editions
    all_methods = {BAKED: {"name": BAKED, "parent": BAKED}}
    paths = copies(u, TASKS)
    bank = seal.read(u / "auto/levels/roots.json")
    for label, key in AUTO.items():
        all_methods[label] = {"name": label, "embedded": key}
        for task in TASKS:
            paths[task][key] = bank[task][key]
    for folder in extra:
        source = seal.read(folder / "roots.json")
        for r in seal.read(folder / "methods.json"):
            name = r["name"]
            if name not in editions:
                continue
            assert name not in all_methods
            assert (
                set(r)
                in (
                    {"name", "parent"},
                    {"name", "embedded"},
                    {"name", "embedded", "parent"},
                )
                and (r.get("embedded") or r.get("parent")) == name
            )
            assert all(
                name not in paths[t] or paths[t][name] == source[t][name] for t in TASKS
            )
            all_methods[name] = r
            for t in TASKS:
                paths[t][name] = source[t][name]
                if r.get("parent") and r.get("embedded"):
                    parent = r["parent"]
                    assert (
                        paths[t].setdefault(parent, source[t][parent])
                        == source[t][parent]
                    )
    assert len(set(dials)) == len(dials) and 100 not in dials
    methods = [{"name": f"dial{v:03d}", "gain": v / 100.0} for v in dials]
    methods.extend(all_methods[name] for name in editions)
    assert len({r["name"] for r in methods}) == len(methods)
    used = [
        all_methods[m].get("embedded") or all_methods[m]["parent"] for m in editions
    ]
    used.extend(m["parent"] for m in methods if m.get("parent") and m.get("embedded"))
    roots = {t: {m: paths[t][m] for m in used} for t in TASKS}
    hashes = {
        t: {m: seal.digest(Path(v)) for m, v in files.items()}
        for t, files in roots.items()
    }
    head_proofs = {
        m["name"]: automatic(u, m["embedded"], roots)
        for m in methods
        if m.get("embedded")
    }
    write(out / "head-proofs.json", head_proofs)
    write(out / "roots.json", roots)
    write(out / "parents.json", hashes)
    write(out / "methods.json", methods)
    print([m["name"] for m in methods])


def pilot(path, out, n):
    assert seal.digest(path) == TUNE and 1 <= n <= 12
    panel = {}
    for task, rows in seal.read(path).items():
        panel[task] = []
        for orig in rows[:n]:
            assert orig["key"] == orig["subject"] + "-1"
            other = {
                **orig,
                "key": orig["subject"] + "-2",
                "seed": orig["seed"] + 130000,
            }
            panel[task].extend([orig, other])
    write(out / "pilot.json", panel)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("u", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--dials", type=int, nargs="+", default=[90, 110])
    p.add_argument("--editions", nargs="+", default=[BAKED, "cold-h1", "cold-delay3"])
    p.add_argument("--extra", type=Path, nargs="*", default=[])
    p.add_argument("--pilot", type=int)
    args = p.parse_args()
    assert __debug__
    combine(args.out, args.u, args.dials, args.editions, args.extra)
    if args.pilot:
        pilot(args.u.parent / "tune.json", args.out, args.pilot)
