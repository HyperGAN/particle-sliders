"""One rule for turning a slider list into native doses, on every surface.

The site's workers, the standalone samplers, ComfyUI nodes and agents all call
:func:`open_rack`. It

1. combines repeated sliders (same file bytes) by summing their strengths and
   drops sliders at strength 0, so strength 0 is exactly the base model;
2. expands saved exact unions (``particle-slider-native-union-v1`` merges)
   into their original leaves, multiplying the union's inner weights;
3. reads each leaf's searched serving alpha from its own metadata and applies
   ``effective_dose = strength * alpha`` (``particle_sliders.calibration``),
   so strength 1.0 means the searched best for every leaf, merged or not.

Weights are never folded into tensors here. A file whose metadata has no
``alpha_detail`` is legacy and serves at alpha 1.0 with a loud warning, exactly
as ``particle_sliders.calibration`` prescribes.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct

from .contract import RequestError


@dataclass(frozen=True)
class RackItem:
    """A slider whose bytes are local: path, caller strength, checked digest."""

    path: Path
    strength: float
    sha256: str
    label: str = ""


@dataclass(frozen=True)
class RackLeaf:
    """One native adapter the product applies, at its final dose."""

    path: Path
    sha256: str
    strength: float  # caller strength x union inner weight
    alpha: float
    calibrated: bool
    label: str = ""

    @property
    def dose(self):
        return self.strength * self.alpha

    def to_json(self):
        return {"path": str(self.path), "sha256": self.sha256, "strength": self.strength,
                "alpha": self.alpha, "calibrated": self.calibrated, "dose": self.dose,
                "label": self.label}


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def combine(items):
    """Sum repeated sliders by content digest, keep first-seen order, drop zeros."""
    combined = {}
    for item in items:
        if not isinstance(item, RackItem):
            raise TypeError("combine takes RackItem values")
        if item.strength == 0:
            continue
        prior = combined.get(item.sha256)
        if prior is None:
            combined[item.sha256] = item
        else:
            combined[item.sha256] = RackItem(prior.path, prior.strength + item.strength,
                                             prior.sha256, prior.label or item.label)
    return tuple(item for item in combined.values() if item.strength != 0)


def item(path, strength=1.0, *, sha256=None, label=""):
    """Build a RackItem, hashing the file and checking an expected digest."""
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise RequestError(f"slider is not a file: {path.name}")
    digest = file_sha256(path)
    if sha256 is not None and sha256 != digest:
        raise RequestError(f"slider {label or path.name} differs from its catalog hash")
    return RackItem(path, float(strength), digest, label or path.stem)


def calibration(path, calibrate=True):
    """Return ``(alpha, calibrated)`` for one native adapter file."""
    if not calibrate:
        return 1.0, False
    from ..calibration import load_calibration

    try:
        found = load_calibration(path)
    except (ValueError, KeyError, OSError, struct.error):
        # A bare adapter with no family record (plain LoRA, MOSS bundle): legacy dose.
        from ..calibration import warn_uncalibrated

        warn_uncalibrated(Path(path).name)
        return 1.0, False
    return found.alpha, found.calibrated


def _is_union(path):
    try:
        from particle_slider_merging.union import is_union
    except ImportError:  # merging extra absent: no saved union can be read either
        return False
    return is_union(path)


@contextmanager
def open_rack(items, *, model, calibrate=True):
    """Yield the resolved ``RackLeaf`` tuple for one inference lifetime.

    Leaves expanded from a union live in a temporary directory that is removed
    when the context exits, so render inside the ``with`` block.
    """
    items = combine(items)
    if not any(_is_union(i.path) for i in items):
        leaves = []
        for i in items:
            alpha, calibrated = calibration(i.path, calibrate)
            leaves.append(RackLeaf(i.path, i.sha256, i.strength, alpha, calibrated, i.label))
        yield _combine_leaves(leaves)
        return
    from particle_slider_merging.union import open_rack as open_native_rack

    sources = [(i.path, i.strength) for i in items]
    labels = {i.path: i.label for i in items}
    with open_native_rack(sources, model=model) as native:
        leaves = []
        for path, strength in native:
            alpha, calibrated = calibration(path, calibrate)
            leaves.append(RackLeaf(Path(path), file_sha256(path), float(strength), alpha,
                                   calibrated, labels.get(Path(path), Path(path).stem)))
        yield _combine_leaves(leaves)


def _combine_leaves(leaves):
    combined = {}
    for leaf in leaves:
        prior = combined.get(leaf.sha256)
        if prior is None:
            combined[leaf.sha256] = leaf
        else:
            combined[leaf.sha256] = RackLeaf(prior.path, prior.strength + leaf.strength, prior.sha256,
                                             prior.alpha, prior.calibrated, prior.label)
    return tuple(leaf for leaf in combined.values() if leaf.strength != 0)
