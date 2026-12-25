"""Combine a paired correction with automatic control without a sampler hook.

This packaging step compares file bytes only. For playback the standard panel
verifies all floating point tensors on the GPU, including the embedded parent.
"""

import argparse
import json
from pathlib import Path

from research.probes.keep_scene.isolation import seal
from research.probes.keep_scene.isolation.universal import manifest
from research.probes.keep_scene.isolation.universal.auto.bundle import package

ALIASES = {
    "mix-paired": "surg-paired",
    "mix-push": "surg-paired-push",
    "mix-half": "surg-paired-half",
    "mix-clean": "surg-paired-time-clean",
}


def build(u, out):
    roots = seal.read(u / "surgery/fit01/roots.json")
    originals = seal.read(u / "auto/levels/receipts.json")["cold-delay3"]
    h = u / "auto/cold/delay3/shared.safetensors"
    assert seal.digest(h) == originals["head"]
    files = {t: {} for t in manifest.TASKS}
    methods = []
    receipts = {}
    for name, parent in ALIASES.items():
        methods.append({"name": name, "embedded": name, "parent": parent})
        proof = {}
        for task, values in files.items():
            path = Path(roots[task][parent])
            meta = manifest.load_header(path)
            provenance = json.loads(meta["provenance"])
            assert meta["purpose"] == "research-only-isolation"
            assert provenance["task"] == task and provenance["arm"] == parent
            assert provenance["source"] == originals["sliders"][task]["source_sha256"]
            assert provenance["method"] == "paired-output-jacobian"
            dest = out / task / (name + ".safetensors")
            values[parent] = str(path)
            proof[task] = package(path, h, dest, source_sha=seal.digest(path))
            proof[task]["original_sha256"] = provenance["source"]
            values[name] = str(dest)
        receipts[name] = {
            "head": originals["head"],
            "gains": originals["gains"],
            "sliders": proof,
            "parent": parent,
        }
    manifest.write(out / "receipts.json", receipts)
    manifest.write(out / "methods.json", methods)
    manifest.write(out / "roots.json", files)
    for key in receipts:
        check = manifest.automatic(u, key, files)
        assert check["head"] == originals["head"]
        print(key, check["parent"], check["target"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("u", type=Path)
    a = p.parse_args()
    assert __debug__
    build(a.u, a.u / "surgery/combined01")
