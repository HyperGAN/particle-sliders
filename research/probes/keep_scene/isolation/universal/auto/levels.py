"""Fresh comparison settings for visible intensity at the ordinary user dial.

Each candidate is an independent inference copy. No reference schedule, cache
or prompt is read during playback. The learned phase estimator is held fixed.
"""

import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from research.probes.keep_scene.isolation.native import arguments, assets, sha
from research.probes.keep_scene.isolation.timing_rule import (
    SEARCH_WINNER,
    WAIT_THREE,
    Profile,
)
from research.probes.keep_scene.isolation.universal.auto.bundle import package
from research.probes.keep_scene.isolation.universal.auto.native_probe import get, write

PLANS = {
    "cold-h1": SEARCH_WINNER,
    "cold-delay3": WAIT_THREE,
    "loud185": Profile(3, 1.85, 1.85),
    "loud200": Profile(3, 2.0, 2.0),
    "shoulder": Profile(3, 1.7, 1.7, 0.5),
    "finish": Profile(3, 1.55, 2.0),
}
TRIAL = ("loud185", "loud200", "shoulder", "finish")


def prepare(source, name, folder):
    receipt = get(source / "fit.json")
    original = source / "shared.safetensors"
    assert sha(original) == receipt["sha"]
    assert receipt["provenance"]["training_source"] == "synthetic-backbone-prefix"
    layers = load_file(original, device="cuda:0")
    spec = {**receipt["provenance"], "target": name}
    gains = [PLANS[name].apply(t) for t in receipt["levels"]]
    if name.startswith("cold-"):
        assert gains == receipt["labels"]
        return original, receipt["provenance"]
    spec["parent_sha"] = receipt["sha"]
    # Only the table read by the classifier changes.
    layers["gain"] = layers["gain"].new_tensor(gains)
    rebuilt = folder / (name + ".safetensors")
    if not rebuilt.exists():
        save_file(layers, rebuilt, metadata=spec)
    with safe_open(rebuilt, framework="pt") as f:
        assert f.metadata() == spec
    copy = load_file(rebuilt, device="cuda:0")
    assert (
        copy.keys() == layers.keys()
        and torch.stack([(copy[k] == v).all() for k, v in layers.items()]).all()
    )
    return rebuilt, spec


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--cold", type=Path, required=True)
    a = p.parse_args()
    assert a.tasks == ["fur", "glass"] and torch.cuda.device_count() == 1
    a.out.mkdir(exist_ok=True, parents=True)
    receipts = {}
    roots = {k: {} for k in a.tasks}
    for name, profile in PLANS.items():
        head, spec = prepare(
            a.cold / ("h1" if name == "cold-h1" else "delay3"), name, a.out
        )
        results = {}
        for task in a.tasks:
            raw, meta, _ = assets(a, task)
            assert spec["backbone"] == meta["model"]["sha256"]
            dest = a.out / task / (name + ".safetensors")
            results[task] = package(raw, head, dest, source_sha=sha(raw))
            roots[task][name] = str(dest)
        receipts[name] = {
            "head": sha(head),
            "gains": profile.weights(),
            "sliders": results,
        }
        print(
            name,
            results["fur"]["additional_bytes"],
            results["glass"]["additional_bytes"],
        )
    write(a.out / "receipts.json", receipts)
    write(a.out / "roots.json", roots)
    write(a.out / "methods.json", [{"name": k, "embedded": k} for k in TRIAL])
    write(
        a.out / "controls.json",
        [{"name": k, "embedded": k} for k in PLANS if k not in TRIAL],
    )


if __name__ == "__main__":
    main()
