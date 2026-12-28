"""Construct reusable 13-feature demonstrations without consulting test images."""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from .. import archive, pixels
from ..archive import require
from ..policy import COUNT
from . import band, relative, simulate, textures, units


@cache
def _image(index):
    return pixels.features(textures.texture(index))


def inputs(ids):
    require(
        len(ids) == len(set(ids)) == COUNT
        and all(0 <= i < len(textures.POOL) for i in ids),
        "need 16 different texture indices",
    )
    return np.stack([_image(i) for i in ids])


def demonstrate(w, *, source=simulate.DATA):
    """Return inputs, target changes and the training multiplier. Export without adjustment."""
    require(w.shape == (13, 3) and np.isfinite(w).all(), "need one finite 13 by 3 map")
    method, length = relative.winner(source)
    x = inputs(relative.fields(source, w, method))
    return units.change_units(x, x @ w, length)


@dataclass(frozen=True)
class Design:
    source: Path
    method: str
    length: float | None
    calibration: dict

    def schedule(self, w, old):
        if old:
            return relative.fixed(self.source), 1.0
        ids = relative.fields(self.source, w, self.method)
        # A forecast needs the multiplier, never a copy of the full training tensors.
        changes = np.empty((COUNT, pixels.SIDE**2, 3))
        for row, i in zip(changes, ids, strict=True):
            np.matmul(_image(i), w, out=row)
        return ids, units.multiplier(changes, self.length)

    def gram(self, ids):
        return band.pool()[list(ids)]

    def errors(self, effect, old):
        return self.calibration[effect, old]


def locked(source):
    method, length = relative.winner(source)
    records = archive.read(source / units.DEV)
    selected = archive.read(
        source
        / {"band": band.DEV, "units": units.DEV, "relative": relative.DEV}[method]
    )

    def errors(data, effect, size):
        picked = [
            row for row in data if row["effect"] == effect and row.get("length") == size
        ]
        require(
            tuple(r["seed"] for r in picked) == units.SEEDS, "wrong calibration seeds"
        )
        w = np.asarray([row["weight"] for row in picked])
        require(
            w.shape == (len(units.SEEDS), 13, 3) and np.isfinite(w).all(),
            "invalid calibration fits",
        )
        return w - units.goal(effect)

    calibration = {
        (e, old): errors(records, e, None) if old else errors(selected, e, length)
        for e in units.EFFECTS
        for old in (True, False)
    }
    return Design(source, method, length, calibration)
