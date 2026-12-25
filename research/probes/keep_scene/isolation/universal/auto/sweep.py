"""Stress test early strength, corrected end timing and ordinary dial neighbors.

The Late Finish transfer control in levels.py had reused the feature channels
for a single switch on step four. The trial here explicitly uses the
two-boundary classifier of Auto instead. Keep the original results as-is.
"""

import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from research.probes.keep_scene.isolation import panel, seal
from research.probes.keep_scene.isolation.native import assets
from research.probes.keep_scene.isolation.universal import visual
from research.probes.keep_scene.isolation.universal.auto import bundle, cold, probe
from research.probes.keep_scene.isolation.universal.auto.levels import PLANS

TABLES = {
    "finish-dual": (0.0, 1.55, 2.0),
    "early-quarter": (0.25, 1.55, 1.55),
    "early-half": (0.5, 1.5, 1.5),
    "early-soft": (0.75, 1.25, 1.25),
}
DIALS = [50, 75, 125, 150]


@torch.no_grad()
def compile_methods(a):
    assert torch.cuda.device_count() == 1 and __debug__
    receipts = {}
    methods = []
    roots = {"fur": {}, "glass": {}}
    for name, (early, body, end) in TABLES.items():
        which = "h1" if end != body else "delay3"
        src = a.cold / which
        details = seal.read(src / "fit.json")
        assert seal.digest(src / "shared.safetensors") == details["sha"]
        assert details["channels"] and details["phase_count"] == 24
        state = load_file(src / "shared.safetensors", device="cuda:0")
        mapping = {0.0: early, 1.55: body, 1.7: end}
        table = [mapping[z] for z in details["labels"]]
        state["gain"] = state["gain"].new_tensor(table)
        if name == "finish-dual":
            assert table == [PLANS["finish"].apply(x) for x in details["levels"]]
        head = probe.Sparse(
            state["indices"],
            probe.Discrete(state["weight"], state["bias"], state["gain"]),
        )
        properties = {
            **details["provenance"],
            "parent_sha": details["sha"],
            "target": name,
        }
        saved = cold.freeze(a.dest / "heads" / name, head, properties)
        path = a.dest / "heads" / name / "shared.safetensors"
        saved["gains"] = [early] * 3 + [body] * 4 + [end] * 3
        saved["sliders"] = {}
        for task, paths in roots.items():
            raw, meta, _ = assets(a, task)
            assert properties["backbone"] == meta["model"]["sha256"]
            copy = a.dest / task / (name + ".safetensors")
            saved["sliders"][task] = bundle.package(
                raw, path, copy, source_sha=seal.digest(raw)
            )
            paths[name] = str(copy)
        methods.append({"name": name, "embedded": name})
        receipts[name] = saved
        print(name, saved["sha"], which, saved["gains"])
    methods.extend({"name": f"dial{v:03d}", "gain": v / 100} for v in DIALS)
    visual.receipt(a.dest / "receipts.json", receipts)
    visual.receipt(a.dest / "roots.json", roots)
    visual.receipt(a.dest / "methods.json", methods)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("dest", "cold", "root", "glass-cache"):
        ap.add_argument("--" + k, type=Path, required=True)
    args, extra = ap.parse_known_args()
    compile_methods(args)
    sys.argv = [
        sys.argv[0],
        "--root",
        str(args.root),
        "--glass-cache",
        str(args.glass_cache),
        "--methods",
        str(args.dest / "methods.json"),
        "--roots",
        str(args.dest / "roots.json"),
        *extra,
    ]
    panel.main()
