"""Replay the twenty early requests with and without disabling inactive features."""

import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .. import archive, field_control, pixels, study
from ..archive import require
from . import (
    accent,
    accent_parts,
    accent_pilot,
    breadth,
    few_pairs,
    mode_game,
    release,
    simulate,
    stock,
    support,
    teaching,
)

FILE = "support-pilot.json"
ARMS = ("clean", "broader-0.1", "adjust", "adjust-all")
FROZEN = "921dceed3828bed74d1c97764f4970e0949ec6ca363946c71503d946a20b477d"


def cases(source):
    for j, (c, e) in enumerate(stock.CELLS):
        for i in range(2):
            seed = 2010000 + 1000 * j + i
            task = simulate.draw(e, c, seed, n=breadth.STREAM)
            modified, goal = accent.compound(task)
            _, g, pos, _ = few_pairs.draw(modified, 8, source=source)
            _, plain, _ = few_pairs.estimate(g, pos, accent.RULE)
            _, w, limited = support.estimate(g, pos)
            require(not limited, "pilot clip changed")
            maps = {
                "clean": goal,
                "broader-0.1": accent.variants(g, pos, plain)["broader-0.1"],
                "adjust": w,
                "adjust-all": w,
            }
            yield task, c, e, seed, maps


def joint(boards, primary, tint, w):
    return np.min(
        [accent_parts.decisions(g, primary, tint, w)[:2] for g in boards], 0
    ).tolist()


def evaluate(source, *, fit=False, supplied=None):
    if fit:
        from .. import field

        require(
            all(version(k) == v for k, v in release.STACK.items()), "different release"
        )
    else:
        supplied = iter(
            archive.read(source / FILE)["rows"] if supplied is None else supplied
        )
    reference = archive.read(source / accent_pilot.FILE)["rows"]
    old = {(int(r["seed"]), r["arm"]): np.asarray(r["weight"]) for r in reference}
    photos = mode_game.first(source)
    rows = []
    baseline = {a: [] for a in ("clean", "broader-0.1")}
    for task, c, e, seed, maps in cases(source):
        primary = pixels.filters(e)[0]
        extra = maps["clean"] - primary
        boards = task.test, photos
        for a, scores in baseline.items():
            scores.append(joint(boards, primary, extra, old[seed, a]))
        for name in ARMS:
            w = maps[name]
            use_mask = name != "adjust-all"
            x, y, _ = teaching.demonstrate(w, source=source)
            if use_mask:
                x = support.restrict(x, w)
            require(np.allclose(x @ w, y, rtol=1e-12, atol=1e-12), "altered targets")
            if fit:
                learned = field.fit(
                    x, y, seed=seed, **field_control.locked(), release=release.VERSION
                )
            else:
                record = next(supplied)
                learned = np.asarray(record["weight"])
            active = support.active(w)
            require(
                learned.shape == (13, 3)
                and np.isfinite(learned).all()
                and (not use_mask or not learned[~active].any()),
                "invalid pilot export",
            )
            row = {
                "effect": e,
                "condition": c,
                "seed": seed,
                "used": active.tolist(),
                "arm": name,
                "target": w.tolist(),
                "weight": learned.tolist(),
                "score": [joint(boards, primary, extra, z) for z in (w, learned)],
            }
            if not fit:
                require(row == record, "changed exploratory fit")
            rows.append(row)
    require(fit or next(supplied, None) is None, "extra fit")
    return {
        "rows": rows,
        "before": {a: np.sum(x, 0).tolist() for a, x in baseline.items()},
        "new": {
            a: np.sum([r["score"] for r in rows if r["arm"] == a], 0).tolist()
            for a in ARMS
        },
    }


def calibrate(source):
    """Ten paired clean games for each primary effect and mask choice."""
    require(
        archive.digest((source / FILE).read_bytes()) == FROZEN, "different masked pilot"
    )
    old = archive.read(source / accent_pilot.FILE)["rows"]
    records = archive.read(source / FILE)["rows"]
    lookup = {
        (r["seed"], m): r
        for m, data in ((False, old), (True, records))
        for r in data
        if r["arm"] == "clean"
    }
    bank = mode_game.first(source)
    entries = {(e, m): [] for e in pixels.EFFECTS for m in (False, True)}
    for task, c, e, seed, maps in cases(source):
        y = maps["clean"]
        p = pixels.filters(e)[0]
        for masked in (False, True):
            row = lookup.pop((seed, masked))
            require(row["effect"] == e and row["condition"] == c, "unpaired pilot")
            w = np.asarray(row["weight"])
            hit = joint((task.test, bank), p, y - p, w)[1]
            entries[e, masked].append((hit, w - y))
    require(
        not lookup and all(len(r) == 10 for r in entries.values()),
        "calibration incomplete",
    )
    return {
        k: (sum(q[0] for q in r), np.stack([q[1] for q in r]))
        for k, r in entries.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--source", type=Path, default=simulate.DATA)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    study.dump(a.out / FILE, evaluate(a.source, fit=a.fit))
