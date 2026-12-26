"""Merging sliders into one file, for every model, on every surface.

Two modes:

``exact`` (default, every product)
    A lossless ``particle-slider-native-union-v1`` file: the original native
    adapters plus their signed weights, byte-for-byte. Rendering it expands back
    into the same rack, so a merge samples exactly like the rack it came from,
    and each leaf keeps its own searched alpha. This needs no fitted solver and
    works for joint2 Anima, routed RAW, LoRA, audio and text sliders alike.

``native``
    The model's own merge backend (``particle_sliders.merge_backends``), which
    writes one fitted native adapter. Products that have one (the LoRA family,
    single-adapter audio and text runtimes) list ``"native"`` in
    ``SamplerInfo.merge_modes``. Each leaf's alpha is applied to its weight
    before fitting, so the merged file serves at alpha 1.0.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .contract import RequestError
from .rack import RackItem, combine

RESULT_SCHEMA = "particle-slider-merge-result-v1"


@dataclass(frozen=True)
class MergeResult:
    path: Path
    receipt: dict
    cached: bool = False


def merge_key(model, items, mode):
    parts = sorted((i.sha256, repr(float(i.strength))) for i in combine(items))
    blob = json.dumps({"model": model, "mode": mode, "leaves": parts}, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def merge(model, items, output, *, mode="exact", validate=None, companions=None,
          provider=None, options=None, calibrate=True):
    """Merge ``RackItem`` values into ``output`` and return the receipt.

    ``validate(path, model)`` must return the native cohort identity that every
    leaf has to share (the sampler's ``validate_adapter``).
    """
    items = combine(items)
    if len(items) < 2:
        raise RequestError("a merge needs at least two sliders at non-zero strength")
    output = Path(output).expanduser().absolute()
    if output.suffix != ".safetensors":
        raise RequestError("merge output must end in .safetensors")
    if os.path.lexists(output):
        raise FileExistsError(f"merge output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    sources = [{"path": str(i.path), "sha256": i.sha256, "weight": i.strength} for i in items]
    if mode == "exact":
        from particle_slider_merging.union import file_hash, write_union

        evidence = write_union({"model": model, "sources": sources, "output": str(output)},
                               validate=validate, companions=companions)
        return {**evidence, "schema": RESULT_SCHEMA, "mode": "exact", "model": model,
                "sources": sources, "output": str(output),
                "size_bytes": output.stat().st_size, "sha256": file_hash(output)}
    if mode == "native":
        # A fitted merge is one new adapter with no per-leaf alpha left to read,
        # so each leaf's searched alpha is applied to its weight here (as the
        # site's text merge already does) and the result serves at alpha 1.0.
        from particle_slider_merging.task import merge as native_merge
        from .rack import calibration

        weighted = [(i.path, i.strength * calibration(i.path, calibrate)[0]) for i in items]
        receipt = native_merge(model, weighted, output, options=options or {}, provider=provider)
        return {**receipt, "mode": "native", "alpha_applied": bool(calibrate)}
    raise RequestError(f"unknown merge mode {mode!r}; expected exact or native")


class MergeCache:
    """Content-addressed store of merges, so a repeated rack never merges twice."""

    def __init__(self, root):
        self.root = Path(root).expanduser()

    def path(self, model, items, mode="exact"):
        return self.root / model / f"{merge_key(model, items, mode)}.safetensors"

    def get_or_merge(self, model, items, *, mode="exact", **kwargs):
        target = self.path(model, items, mode)
        receipt_path = target.with_suffix(".json")
        if target.is_file() and receipt_path.is_file():
            return MergeResult(target, json.loads(receipt_path.read_text()), cached=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".merge-") as scratch:
            pending = Path(scratch) / target.name
            receipt = merge(model, items, pending, mode=mode, **kwargs)
            receipt["output"] = str(target)
            try:
                os.link(pending, target)
            except FileExistsError:  # another worker published the same merge first
                pass
            receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True))
        return MergeResult(target, receipt)


def as_items(receipt_sources):
    """Rebuild RackItems from a merge receipt's sources (for audits and re-merges)."""
    return tuple(RackItem(Path(s["path"]), float(s["weight"]), s["sha256"]) for s in receipt_sources)
