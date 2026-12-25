"""Apply a recognized optional policy after Studio loads the original leaves.

This module goes inside the versioned particle_auto kit. Every validation and
host load remains in the product. No clock or sampling code enters this module.
"""

import json
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from safetensors import safe_open

from .bundle import MAX_BYTES, TAG, _json, embedded
from .export import BACKBONE, STRUCTURE, TABLE
from .probe import Sparse
from .reader import _own, _shared


@contextmanager
def read_loaded(runtime, files, *, history=False):
    """Enter while open_rack still owns its files. Hold through the last render."""
    heads = {}
    targets = set()
    for name, file in files.items():
        path = Path(file)
        with safe_open(path, framework="pt") as data:
            encoded = (data.metadata() or {}).get(TAG)
        if encoded is None:
            continue
        if (
            len(encoded) > 2 * MAX_BYTES
            or json.loads(encoded).get("checksum") not in TABLE.values()
        ):
            raise ValueError("Unexpected automatic policy for the Studio rack")
        if runtime.identity.get("sha256") != BACKBONE:
            raise ValueError("Automatic policy needs the qualified backbone")
        _check_tagged(path)
        adapter = runtime.mixer.adapters[name]
        decision = embedded(path, adapter)
        if decision is None:
            raise RuntimeError("Activation record changed during load")
        gate, start, tokens = decision
        if not isinstance(gate, Sparse) or start != 0 or tokens:
            raise ValueError("Expected one multiplier from the first projection")
        heads[name] = gate
        targets.add(adapter.names[0])
    if not heads:
        yield {}
        return
    if len(targets) != 1:
        raise ValueError("Inconsistent observation projections")
    (first,) = targets
    with (
        _own(runtime),
        _shared(runtime, first, heads, history=history) as (traces, slots),
    ):
        yield {k: {"trace": traces[k], "classifier": slots[k]} for k in heads}


def _check_tagged(path):
    """Check the native metadata, including network shape and training kind."""
    with safe_open(path, framework="pt") as data:
        metadata = data.metadata() or {}
        header = {
            name: {
                "dtype": data.get_slice(name).get_dtype(),
                "shape": data.get_slice(name).get_shape(),
            }
            for name in sorted(data.keys())
        }
    if set(metadata) != {"anima", TAG} or len(header) != 2249:
        raise ValueError("Expected one tagged native export")
    native = json.loads(metadata["anima"])
    if (
        native.get("format") != "anima-turbo-joint2-sharednet-particles-v1"
        or native["model_identity"]["sha256"] != BACKBONE
        or native.get("weights") != "live"
    ):
        raise ValueError("Activation policy provenance mismatch")
    layout = [
        native["targets"],
        native["architecture"],
        {k: [v["dtype"], v["shape"]] for k, v in header.items()},
    ]
    if sha256(_json(layout).encode()).hexdigest() != STRUCTURE:
        raise ValueError("Activation policy target mismatch")
