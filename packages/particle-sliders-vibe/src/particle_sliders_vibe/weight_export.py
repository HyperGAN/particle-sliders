"""Bind the training-time projection correction to each native artifact.

The collector and archived workflows do not require an installed training engine.
Import the core only when training or handling a V2 receipt.
"""
from pathlib import Path

from . import file_digest, read_json


def fit_policy(path):
    """Keep a previously committed fit on its original export path."""
    saved = read_json(path) if path.exists() else None
    if saved is not None and "export_policy" not in saved:
        return None
    from particle_sliders.export_v2 import EXPORT_V2

    if saved is not None and saved["export_policy"] != EXPORT_V2:
        raise ValueError("Unknown saved weight export policy")
    return EXPORT_V2


def sidecar(path):
    return Path(str(path) + ".export-v2.json")


def verify(path, receipt, *, policy):
    """Check both the saved fit record and the sidecar, including old unmarked fits."""
    if policy is None:
        if receipt is not None or sidecar(path).exists():
            raise ValueError("Unexpected Export V2 receipt on an unmarked fit")
        return None
    from particle_sliders.export_v2 import EXPORT_V2, verify_receipt

    if policy != EXPORT_V2 or not receipt or verify_receipt(path) != receipt:
        raise ValueError("Export V2 receipt differs from the fitted weights")
    return receipt


def bind(path, proof):
    """Bind a fresh proof or rebind it after stamping serving metadata."""
    from particle_sliders.export_v2 import EXPORT_V2, write_receipt

    if proof.get("policy") != EXPORT_V2:
        raise ValueError("Missing Export V2 proof")
    if not sidecar(path).exists():
        return write_receipt(path, proof)
    return verify(path, dict(proof, sha256=file_digest(path)), policy=EXPORT_V2)
