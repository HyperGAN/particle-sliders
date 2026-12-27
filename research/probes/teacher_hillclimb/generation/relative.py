"""Choose demonstration fields to limit error relative to each estimated change."""

import argparse
from functools import cache
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..policy import COUNT
from . import band, region, release, simulate, stock, textures, units

DEV = "relative-development.json"
LOCK = "relative-choice.json"
LENGTHS = (11, 13, 15)
CHECK = "relative-check.json"
EXTRA = tuple(range(1200002, 1200006))


@cache
def fixed(source):
    row = archive.read(source / textures.LOCK)["trace"][-1]
    textures.locked(source)
    return tuple(row["ids"])


def choose(pool, refs, w, fallback):
    require(
        pool.shape[1:] == (13, 13)
        and refs.shape == (2, 13, 13)
        and w.shape == (13, 3)
        and np.isfinite(w).all(),
        "invalid fields or map",
    )
    target = region.energy(refs, w)
    if np.any(target <= 1e-12):
        return tuple(fallback)
    ids = np.flatnonzero(np.linalg.eigvalsh(pool)[:, 0] > 1e-5)
    require(len(ids) >= COUNT, "insufficient full-rank fields")
    chosen = []
    total = np.zeros((13, 13))
    for j in range(COUNT):
        h = (total + pool[ids]) / (j + 1)
        ratios = textures.objectives(h, refs) / target
        cost = ratios.max(1) * np.maximum(region.energy(h, w), 3.25**2)
        i = int(np.argmin(cost))
        chosen.append(int(ids[i]))
        total += pool[ids[i]]
        ids = np.delete(ids, i)
    return tuple(chosen)


def fields(source, w, method):
    """Only the estimated map and fixed collections enter field choice."""
    if method == "units":
        return fixed(source)
    if method == "band":
        return tuple(band.choose(band.pool(), band.reference(source), w))
    require(method == "relative", "unknown field design")
    return choose(band.pool(), band.reference(source), w, fixed(source))


def fit(source, out, check=False):
    from .. import field

    require(all(version(k) == v for k, v in release.STACK.items()), "different game")
    if check:
        method, length = winner(source)
        seeds, lengths = EXTRA, (length,)
    else:
        method, lengths, seeds = "relative", LENGTHS, units.SEEDS
    rows = []
    for seed, length, e in product(seeds, lengths, units.EFFECTS):
        w = units.goal(e)
        ids = fields(source, w, method)
        x = band.bank(ids)
        a, b, s = units.change_units(x, x @ w, length)
        y = field.fit(
            a, b, seed=seed, release=release.VERSION, **stock.field_control.locked()
        )
        rows.append(
            {
                "seed": seed,
                "length": length,
                "effect": e,
                "fields": list(ids),
                "scale": s,
                "weight": y.tolist(),
            }
        )
        print(seed, length, e, flush=True)
    study.dump(out / (CHECK if check else DEV), rows)


@cache
def development(source):
    x = np.stack([pixels.scene(0, j, i)[0] for j in range(4) for i in range(96)])
    return x, region.photos(source)


def validate(rows, method, lengths, seeds):
    actual = [(r["seed"], r.get("length"), r["effect"]) for r in rows]
    require(actual == list(product(seeds, lengths, units.EFFECTS)), "incomplete pilot")
    require(method in ("band", "units", "relative"), "unknown pilot")


def summarize(source, method, length, rows, seeds=units.SEEDS):
    selected = [a for a in rows if a.get("length") == length]
    validate(selected, method, (length,), seeds)
    errors, fracs = [], []
    results = {}
    for e in units.EFFECTS:
        w = units.goal(e)
        ids = fields(source, w, method)
        x = band.bank(ids)
        scale = units.change_units(x, x @ w, length)[-1]
        records = [row for row in selected if row["effect"] == e]
        for row in records:
            require(
                row.get("fields", list(ids)) == list(ids)
                and np.isclose(row.get("scale", 1), scale, rtol=0, atol=1e-12),
                "mismatched pilot inputs",
            )
        fitted = np.asarray([row["weight"] for row in records])
        require(
            fitted.shape == (len(seeds), 13, 3) and np.isfinite(fitted).all(),
            "invalid pilot",
        )
        counts = []
        for bank in development(source):
            gram = bank.mean(0)
            err = region.energy(gram, fitted - w).mean() / region.energy(gram, w)
            errors.append(float(err))
            good = bank[region.energy(bank, w) > 1e-12]
            gains, spill = pixels.readings(good, fitted[:, None], w)
            passed = pixels.passing(gains, spill).sum(1)
            fracs.extend((passed / len(bank)).tolist())
            counts.append(passed.tolist())
        results[e] = {"counts": counts, "rms": np.sqrt(errors[-2:]).tolist()}
    return {
        "method": method,
        "length": length,
        "effects": results,
        "minimum": min(fracs),
        "worst": float(np.sqrt(max(errors))),
        "mse": float(np.mean(errors)),
    }


def design(source):
    files = (band.DEV, units.DEV, DEV)
    raw = {k: archive.read(source / k) for k in files}
    validate(raw[DEV], "relative", LENGTHS, units.SEEDS)
    single = units.design(source)
    require(
        single == archive.read(source / units.LOCK)
        and band.design(source) == archive.read(source / band.LOCK),
        "preliminary choice changed",
    )
    rows = [
        summarize(source, "band", None, raw[band.DEV]),
        summarize(source, "units", single["length"], raw[units.DEV]),
        *[summarize(source, "relative", x, raw[DEV]) for x in LENGTHS],
    ]
    selected = min(rows, key=lambda z: (-z["minimum"], z["worst"], z["mse"]))
    return {
        "sha256": {k: archive.digest((source / k).read_bytes()) for k in files},
        "rows": rows,
        "method": selected["method"],
        "length": selected["length"],
    }


def winner(source):
    record = archive.read(source / LOCK)
    require(
        all(
            archive.digest((source / k).read_bytes()) == record["sha256"][k]
            for k in (band.DEV, units.DEV, DEV)
        ),
        "changed development exports",
    )
    return record["method"], record["length"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "choose", "check", "verify"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage in ("fit", "check"):
        fit(args.source, args.out, args.stage == "check")
    elif args.stage == "choose":
        study.dump(args.out / LOCK, design(args.source))
    else:
        result = summarize(
            args.source, *winner(args.source), archive.read(args.source / CHECK), EXTRA
        )
        study.dump(args.out / "relative-validation.json", result)
