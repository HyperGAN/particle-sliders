"""Choose units for the same 16 linear demonstrations, entirely on training data."""

import argparse
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..policy import COUNT
from . import region, release, simulate, stock, textures

EFFECTS = pixels.EFFECTS + region.EFFECTS
LENGTHS = (None, 9, 12, 15, 18)
SEEDS = (1200000, 1200001)
DEV = "units-development.json"
LOCK = "units-choice.json"


def goal(effect):
    return (
        pixels.filters(effect)[0] if effect in pixels.EFFECTS else region.goal(effect)
    )


def multiplier(y, length):
    require(
        y.ndim == 3
        and len(y) == COUNT
        and np.isfinite(y).all()
        and (length is None or (np.isfinite(length) and length > 0)),
        "invalid demonstration or length",
    )
    norm = float(np.linalg.norm(y) / np.sqrt(COUNT))
    require(np.isfinite(norm), "nonfinite change length")
    return (
        1.0 if length is None or norm == 0 else float(np.clip(length / norm, 0.25, 4.0))
    )


def change_units(x, y, length):
    """Scale features and demonstrations together. Return the multiplier for auditing."""
    require(
        x.ndim == 3 and x.shape[:2] == y.shape[:2] and np.isfinite(x).all(),
        "invalid demonstration inputs",
    )
    s = multiplier(y, length)
    return s * x, s * y, s


def fit(source, out, *, lengths=LENGTHS, filename=DEV):
    from .. import field

    require(all(version(k) == v for k, v in release.STACK.items()), "wrong release")
    x = textures.locked(source)
    rows = []
    for seed, length, effect in product(SEEDS, lengths, EFFECTS):
        a, b, s = change_units(x, x @ goal(effect), length)
        w = field.fit(
            a, b, seed=seed, release=release.VERSION, **stock.field_control.locked()
        )
        rows.append(
            {
                "seed": seed,
                "length": length,
                "effect": effect,
                "scale": s,
                "weight": w.tolist(),
            }
        )
        print(seed, length, effect, flush=True)
    study.dump(out / filename, rows)


def design(source):
    rows = archive.read(source / DEV)
    require(
        [(r["seed"], r["length"], r["effect"]) for r in rows]
        == list(product(SEEDS, LENGTHS, EFFECTS)),
        "changed development panel",
    )
    x = textures.locked(source)
    drawings = [pixels.scene(0, j, i)[0] for j in range(4) for i in range(96)]
    grams = np.stack([np.mean(drawings, axis=0), region.photos(source).mean(0)])
    scores = []
    for length in LENGTHS:
        errors = {}
        for effect in EFFECTS:
            w = goal(effect)
            scale = change_units(x, x @ w, length)[2]
            panel = [r for r in rows if r["length"] == length and r["effect"] == effect]
            fit = np.array([r["weight"] for r in panel])
            require(
                fit.shape == (len(SEEDS), 13, 3)
                and np.isfinite(fit).all()
                and all(
                    np.isclose(scale, r["scale"], rtol=0, atol=1e-12) for r in panel
                ),
                "invalid development fits",
            )
            mse = region.energy(grams, fit[:, None] - w).mean(0) / region.energy(
                grams, w
            )
            errors[effect] = np.sqrt(mse).tolist()
        worst = max(max(v) for v in errors.values())
        scores.append({"length": length, "errors": errors, "worst": worst})
    return {
        "fits_sha256": archive.digest((source / DEV).read_bytes()),
        "rows": scores,
        "length": min(scores, key=lambda r: r["worst"])["length"],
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
