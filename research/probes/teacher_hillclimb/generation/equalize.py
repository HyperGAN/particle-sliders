"""Balance the two chroma directions of an affine, luma-preserving print."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..policy import COUNT
from . import color, palette, simulate, standards

STRENGTHS = tuple(
    i / 1000 for i in (100, 110, 120, 130, 140, 150, 155, 160, 170, 180, 190, 200, 210)
)
SEEDS = (970000, 970001, 970002)
PILOT = "equalize-pilot.json"
LOCK = "equalize-lock.json"


def patches(w, strength):
    """Place the neutral swatches symmetrically around their desired outputs."""
    require(
        w.shape == (4, 3) and np.isfinite(w).all() and strength in STRENGTHS,
        "expected a print and one pilot strength",
    )
    luma = palette.LUMA
    a = np.cross([0, 0, 1], luma)
    a /= np.linalg.norm(a)
    b = np.cross(luma, a)
    b /= np.linalg.norm(b)
    y, u, v = np.array(list(product((0.32, 0.68), (-1, 1), (-1, 1)))).T
    goal = color.edit(np.repeat(y[:, None], 3, axis=1), w)
    tiles = goal + strength * (u[:, None] * a + v[:, None] * b)
    return y, goal, tiles


def fields(w, strength):
    """Construct the sixteen training inputs from eight valid patches."""
    y, goal, tiles = patches(w, strength)
    require(
        np.allclose(color.edit(tiles, w), goal, rtol=0, atol=1e-12)
        and np.allclose(goal @ palette.LUMA, y, rtol=0, atol=1e-12)
        and tiles.min() >= 0
        and tiles.max() <= 1,
        "map must send every swatch to a valid print of the same brightness",
    )
    flat = np.repeat(tiles, 512, axis=0)
    x = color.inputs(
        np.stack(
            [np.random.default_rng([910000, i]).permutation(flat) for i in range(COUNT)]
        )
    )
    require(np.all(np.linalg.matrix_rank(x) == 4), "degenerate swatches")
    return x


def budget(source):
    config = standards.locked(source)["config"]
    require(config == {"steps": 192, "lr": 0.005}, "changed print budget")
    return config


def pilot(source, out):
    from ..field import fit

    goal = standards.standards(source)["silver"]
    config = budget(source)
    rows = []
    for t in STRENGTHS:
        x = fields(goal, t)
        for seed in SEEDS:
            w = fit(x, x @ goal, width=4, seed=seed, release="0.20.0", **config)
            rows.append({"strength": t, "seed": seed, "weight": w.tolist()})
    study.dump(out / PILOT, rows)


def select(rows, gram, goal):
    require(
        [(r["strength"], r["seed"]) for r in rows] == list(product(STRENGTHS, SEEDS)),
        "changed silver sweep",
    )
    candidates = []
    for t in STRENGTHS:
        errors, passed = [], []
        for r in rows:
            if r["strength"] != t:
                continue
            w = np.asarray(r["weight"])
            require(w.shape == (4, 3) and np.isfinite(w).all(), "invalid silver map")
            gain, spill = pixels.readings(gram, w, goal)
            errors.append(float(np.mean((gain - 1) ** 2 + spill**2)))
            passed.append(color.summary(pixels.passing(gain, spill))["passing"])
        candidates.append(
            {
                "strength": t,
                "passing": passed,
                "mse": errors,
                "mean": float(np.mean(errors)),
            }
        )
    chosen = min(candidates, key=lambda r: r["mean"])["strength"]
    return {
        "criterion": "mean_squared_relative_rgb_error",
        "choice": chosen,
        "trace": candidates,
    }


def choice(source):
    return select(
        archive.read(source / PILOT),
        standards.bank(archive.read(source / "color-cal.json"), "cal"),
        standards.standards(source)["silver"],
    )


def locked(source):
    record = choice(source)
    require(archive.read(source / LOCK) == record, "changed chart tuning")
    return record["choice"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("pilot", "select"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "pilot":
        pilot(args.source, args.out)
    else:
        study.dump(args.out / LOCK, choice(args.source))
