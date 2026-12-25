"""Make one native inference copy with an automatic activity table.

The application chooses a policy when exporting a qualified slider. Its user
still sees a single strength control. This module is included in the optional
research kit together with two bounded, data-only backbone readouts.
"""

import argparse
import json
import os
from hashlib import sha256
from importlib.resources import as_file, files
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors import safe_open

from .bundle import _json, _parts, package

BACKBONE = "eb5520f293d42a19df9242d8d442d5d2068e5121620814418c2b50a97de0552f"
STRUCTURE = "2b2a0a16b45cb87ea1997e94674b50f99759997a58bf0228050e9caf0a0fe1d0"
TABLE = {
    "auto": "a652b1fe9b2cb101722184613a94c741545e6063f6690f98b8b9ea1734c36ef6",
    "strong": "c70e5f8e389394c8085a405fe83c5d30be236d9b7ff31cf1410ea0f888085e2b",
}


def _check(path):
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
        if set(meta) != {"anima"} or len(f.keys()) != 2249:
            raise ValueError("Expected one unmodified native Joint2 training export")
    header, _ = _parts(path)
    header.pop("__metadata__")
    info = json.loads(meta["anima"])
    if (
        info["format"] != "anima-turbo-joint2-sharednet-particles-v1"
        or info["model_identity"]["sha256"] != BACKBONE
    ):
        raise ValueError("This calibration needs Anima Turbo v1.1")
    if info["weights"] != "live":
        raise ValueError("This experiment was checked with live training weights")
    layout = [
        info["targets"],
        info["architecture"],
        {k: [v["dtype"], v["shape"]] for k, v in header.items()},
    ]
    if sha256(_json(layout).encode()).hexdigest() != STRUCTURE:
        raise ValueError("Incompatible target names or tensor layout")


def prepare_slider(source, destination, *, policy="auto"):
    """For use immediately after the host verifies its own completed export.

    Keep the original training record. The caller owns the new manifest and
    must assign the returned hash to the new, research-only inference copy.
    """
    if policy not in TABLE:
        raise ValueError("Unknown research export policy")
    src = Path(source).resolve(strict=True)
    dest = Path(destination)
    if dest.is_symlink() or dest.resolve() == src or dest.suffix != ".safetensors":
        raise ValueError("Provide a new .safetensors destination")
    _check(src)
    checksum = sha256(src.read_bytes()).hexdigest()
    dest.parent.mkdir(exist_ok=True, parents=True)
    data = files(__package__).joinpath(policy + ".safetensors")
    with as_file(data) as head, TemporaryDirectory(dir=dest.parent) as tmp:
        if sha256(head.read_bytes()).hexdigest() != TABLE[policy]:
            raise ValueError("The packaged readout has changed")
        copy = Path(tmp) / "trial.safetensors"
        result = package(src, head, copy, source_sha=checksum)
        if sha256(src.read_bytes()).hexdigest() != checksum:
            raise RuntimeError("Training file changed while preparing a copy")
        try:
            os.link(copy, dest)
        except FileExistsError:
            if (
                dest.is_symlink()
                or not dest.is_file()
                or sha256(dest.read_bytes()).hexdigest() != result["packed_sha256"]
            ):
                raise FileExistsError("Refusing to replace an existing file") from None
    return {"policy": policy, **result}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--policy", choices=TABLE, default="auto")
    a = p.parse_args()
    print(
        json.dumps(prepare_slider(a.source, a.destination, policy=a.policy), indent=2)
    )


if __name__ == "__main__":
    main()
