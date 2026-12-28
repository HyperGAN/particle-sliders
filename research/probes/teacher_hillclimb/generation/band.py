"""Select gray fields with learnable response lengths, using the supplied filter only."""

import argparse
from functools import cache
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..policy import COUNT
from . import region, release, simulate, stock, textures, units

DEV = "band-development.json"
LOCK = "band-choice.json"


@cache
def pool():
    return np.stack(
        [
            textures.moments(pixels.features(textures.texture(i)))
            for i in range(len(textures.POOL))
        ]
    )


@cache
def reference(source):
    drawings = [pixels.scene(0, j, i)[0] for j in range(4) for i in range(96)]
    return np.stack([np.mean(drawings, axis=0), region.photos(source).mean(0)])


def choose(gram, refs, w):
    require(
        gram.shape[1:] == (13, 13)
        and refs.shape == (2, 13, 13)
        and w.shape == (13, 3)
        and np.isfinite(w).all(),
        "incompatible map or fields",
    )
    ids = np.flatnonzero(np.linalg.eigvalsh(gram)[:, 0] > 1e-5)
    require(len(ids) >= COUNT, "not enough full-rank fields")
    lengths = np.sqrt(np.maximum(0, region.energy(gram[ids], w)))
    distance = np.abs(lengths - np.clip(lengths, 10, 15))
    if np.count_nonzero(distance == 0) >= COUNT:
        ids = ids[distance == 0]
    else:
        ids = np.sort(ids[np.argsort(distance, kind="stable")[:COUNT]])
    selected = []
    total = np.zeros((13, 13))
    for j in range(COUNT):
        remaining = (total + gram[ids]) / (j + 1)
        loss = textures.objectives(remaining, refs).max(axis=1)
        i = int(loss.argmin())
        k = int(ids[i])
        selected.append(k)
        total += gram[k]
        ids = np.delete(ids, i)
    return selected


def bank(ids):
    return np.stack([pixels.features(textures.texture(i)) for i in ids])


def fit(source, out):
    from .. import field

    require(all(version(k) == v for k, v in release.STACK.items()), "wrong release")
    rows = []
    for seed, effect in product(units.SEEDS, units.EFFECTS):
        w = units.goal(effect)
        ids = choose(pool(), reference(source), w)
        x = bank(ids)
        fitted = field.fit(
            x, x @ w, seed=seed, release=release.VERSION, **stock.field_control.locked()
        )
        rows.append(
            {"seed": seed, "effect": effect, "fields": ids, "weight": fitted.tolist()}
        )
        print(seed, effect, flush=True)
    study.dump(out / DEV, rows)


def design(source):
    rows = archive.read(source / DEV)
    require(
        [(r["seed"], r["effect"]) for r in rows]
        == list(product(units.SEEDS, units.EFFECTS)),
        "different development fits",
    )
    refs = reference(source)
    errors = {}
    lengths = {}
    for e in units.EFFECTS:
        w = units.goal(e)
        ids = choose(pool(), refs, w)
        records = [r for r in rows if r["effect"] == e]
        fits = np.asarray([r["weight"] for r in records])
        require(
            fits.shape == (len(units.SEEDS), 13, 3)
            and np.isfinite(fits).all()
            and all(r["fields"] == ids for r in records),
            "different inputs or bad fit",
        )
        mse = region.energy(refs, fits[:, None] - w).mean(0) / region.energy(refs, w)
        errors[e] = np.sqrt(mse).tolist()
        lengths[e] = np.sqrt(region.energy(pool()[ids].mean(0), w)).item()
    return {
        "fits_sha256": archive.digest((source / DEV).read_bytes()),
        "errors": errors,
        "lengths": lengths,
        "worst": max(max(v) for v in errors.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "choose"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "fit":
        fit(args.source, args.out)
    else:
        study.dump(args.out / LOCK, design(args.source))
