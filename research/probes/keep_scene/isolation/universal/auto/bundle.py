"""Single-file research fallback for a shared slider loader.

The original tensor data are unmodified. Only the header gets one additional
typed field. The optional gate is bounded inert inference data, not a callable
or anything deserialized with pickle. Only the loader understands that field.
"""

import base64
import json
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load

from research.probes.keep_scene.isolation.universal.auto.gate import (
    Readout,
    branch_loader,
    branches_of,
)
from research.probes.keep_scene.isolation.universal.auto.probe import (
    Discrete,
    Sparse,
    fast_loader,
)

TAG = "particle_activation_research_v1"
MAX_BYTES = 512 * 1024
MAX_HEADER = 100_000_000


def _json(item):
    return json.dumps(
        item, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )


def _parts(path):
    path = Path(path)
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 2 <= size <= MAX_HEADER:
            raise ValueError("Invalid safetensors header size")
        header = json.loads(stream.read(size))
        payload = stream.read()
    return header, payload


def _identity(header, payload):
    # Canonical metadata and tensor bytes, independent of header whitespace.
    return sha256(_json(header).encode() + payload).hexdigest()


def package(raw, head, output, *, branch=0, tokenwise=False, source_sha=None):
    """Append a source-bound readout to an immutable research copy."""
    raw, head, output = map(Path, (raw, head, output))
    if output in (raw, head) or not 0 < head.stat().st_size <= MAX_BYTES:
        raise ValueError("A separate output and a small readout are required")
    if type(branch) is not int or branch < 0 or type(tokenwise) is not bool:
        raise ValueError("Invalid activation scope")
    with safe_open(raw, framework="pt") as h:
        count = len(h.keys())
        original_meta = h.metadata() or {}
    with safe_open(head, framework="pt") as h:
        receipt = h.metadata() or {}
        if set(h.keys()) == {"weight", "bias", "gain", "indices"}:
            if (
                receipt.get("format") != "sparse-activation-research-v1"
                or "anima" not in original_meta
            ):
                raise ValueError("Expected an Anima backbone calibration")
            model = json.loads(original_meta["anima"])["model_identity"]
            if receipt.get("backbone") != model["sha256"] or tokenwise or branch != 0:
                raise ValueError(
                    "Readout needs its calibrated backbone and first projection"
                )
        elif set(h.keys()) not in ({"weight", "bias"}, {"weight", "bias", "gain"}):
            raise ValueError("Expected one learned readout")
    original = sha256(raw.read_bytes()).hexdigest()
    if original != receipt.get("source", source_sha):
        raise ValueError("Readout belongs to a different source slider")
    header, payload = _parts(raw)
    meta = header.get("__metadata__")
    if not meta or TAG in meta:
        raise ValueError("Expect an ordinary source slider with its native identity")
    data = head.read_bytes()
    item = {
        "branch": branch,
        "layout": "token" if tokenwise else "sample",
        "binding": _identity(header, payload),
        "source": original,
        "checksum": sha256(data).hexdigest(),
        "head": base64.b64encode(data).decode("ascii"),
    }
    meta[TAG] = _json(item)
    encoded = _json(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    if len(encoded) > MAX_HEADER:
        raise ValueError("Packed header too large")
    blob = len(encoded).to_bytes(8, "little") + encoded + payload
    output.parent.mkdir(exist_ok=True, parents=True)
    if output.exists():
        if output.read_bytes() != blob:
            raise FileExistsError("Existing bundle has different bytes")
    else:
        with output.open("xb") as f:
            f.write(blob)
    with safe_open(output, framework="pt") as h:
        if len(h.keys()) != count or h.metadata()[TAG] != meta[TAG]:
            raise ValueError("Packed slider did not round trip")
    packed, stored = _parts(output)
    packed["__metadata__"].pop(TAG)
    if stored != payload or _identity(packed, stored) != item["binding"]:
        raise ValueError("Native tensor payload changed")
    return {
        "additional_bytes": len(blob) - raw.stat().st_size,
        "source_sha256": original,
        "head_sha256": item["checksum"],
        "packed_sha256": sha256(blob).hexdigest(),
        "unchanged_tensor_count": count,
    }


def embedded(path, adapter):
    """Read one strict sidecar-free head, or return None for stock files."""
    with safe_open(path, framework="pt") as h:
        if TAG not in (h.metadata() or {}):
            return None
    header, payload = _parts(path)
    tag = header["__metadata__"].pop(TAG)
    if len(tag) > 2 * MAX_BYTES:
        raise ValueError("Oversized activation record")
    item = json.loads(tag)
    if set(item) != {"branch", "layout", "binding", "source", "checksum", "head"}:
        raise ValueError("Unexpected activation record")
    if item["binding"] != _identity(header, payload):
        raise ValueError("Activation record does not match this slider")
    data = base64.b64decode(item["head"], validate=True)
    if len(data) > MAX_BYTES or item["checksum"] != sha256(data).hexdigest():
        raise ValueError("Corrupt activation record")
    branches = branches_of(adapter)
    start = item["branch"]
    if (
        type(start) is not int
        or not 0 <= start < len(branches)
        or item["layout"] not in ("sample", "token")
    ):
        raise ValueError("Unknown activation binding")
    branch = branches[start]
    device = branch.down.weight.device
    if device.type != "cuda":
        raise ValueError("CUDA-resident slider required")
    # safetensors parses bytes on the host. Validate values only on the GPU.
    tensors = load(data)
    indices = tensors.pop("indices", None)
    if not all(v.dtype == torch.float32 for v in tensors.values()):
        raise ValueError("Expected float32 readout values")
    tensors = {k: v.to(device) for k, v in tensors.items()}
    if not all(torch.isfinite(v).all() for v in tensors.values()):
        raise ValueError("Nonfinite readout")
    if set(tensors) == {"weight", "bias", "gain"}:
        gate = Discrete(**tensors)
        k = gate.gain.numel()
        if not (
            1 <= k <= 32
            and gate.gain.shape == (k,)
            and ((gate.gain >= 0) & (gate.gain <= 2)).all()
        ):
            raise ValueError("Invalid gain table")
    elif set(tensors) == {"weight", "bias"}:
        gate = Readout(**tensors)
        k = 1
    else:
        raise ValueError("Unexpected activation readout")
    width = branch.down.in_features
    if indices is not None:
        if not (
            isinstance(gate, Discrete)
            and indices.dtype == torch.int64
            and indices.ndim == 1
            and 1 <= len(indices) <= min(width, 128)
            and start == 0
            and item["layout"] == "sample"
        ):
            raise ValueError("Expected a sparse first-projection table")
        indices = indices.to(device)
        if not (
            (0 <= indices).all()
            and (indices < width).all()
            and indices.unique().numel() == indices.numel()
        ):
            raise ValueError("Invalid channel indices")
        width = len(indices)
    if gate.weight.shape != (width, k) or gate.bias.shape != (k,):
        raise ValueError("Incompatible branch dimensions")
    if indices is not None:
        gate = Sparse(indices, gate)
    return gate, start, item["layout"] == "token"


@contextmanager
def automatic(path, adapter, *, runtime=None, history=True):
    """One native-load integration point. The external dial is untouched."""
    definition = embedded(path, adapter)
    if definition is None:
        yield None
        return
    gate, start, tokenwise = definition
    if runtime is not None and not tokenwise and start == 0:
        # Only for unbatched models using the additive strength mixer.
        ctx = fast_loader(runtime, adapter, gate, history=history)
    else:
        ctx = branch_loader(
            adapter, gate, start=start, tokenwise=tokenwise, history=history
        )
    with ctx as trace:
        yield trace
