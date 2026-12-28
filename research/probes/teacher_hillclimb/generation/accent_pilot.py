"""Repeat the exploratory coverage check on the first 20 tinted development tasks."""

import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .. import archive, field_control, study
from ..archive import require
from . import (
    accent,
    accent_readout,
    breadth,
    few_pairs,
    mode_game,
    release,
    simulate,
    stock,
    teaching,
)

FILE = "accent-pilot.json"
ARMS = ("clean", "plain", "eight", "broader-0.1")


def evaluate(source, *, fit=False):
    if fit:
        from ..field import fit as train

        require(
            all(version(k) == v for k, v in release.STACK.items()), "different release"
        )
        config = field_control.locked()
    else:
        previous = iter(archive.read(source / FILE)["rows"])
    photos = mode_game.first(source)
    rows = []
    for j, (c, e) in enumerate(stock.CELLS):
        for i in range(2):
            seed = 2010000 + 1000 * j + i
            t, goal = accent.compound(simulate.draw(e, c, seed, n=breadth.STREAM))
            _, g, pos, _ = few_pairs.draw(t, 8, source=source)
            _, w, _ = few_pairs.estimate(g, pos, accent.RULE)
            maps = {"clean": goal, **accent.variants(g, pos, w)}
            for name in ARMS:
                target = maps[name]
                entry = {
                    "seed": seed,
                    "condition": c,
                    "effect": e,
                    "arm": name,
                    "target": archive.digest(target.astype("<f8").tobytes()),
                }
                if fit:
                    x, y, _ = teaching.demonstrate(target, source=source)
                    learned = train(x, y, seed=seed, **config, release=release.VERSION)
                else:
                    record = next(previous)
                    learned = np.array(record["weight"])
                require(
                    learned.shape == (13, 3) and np.isfinite(learned).all(),
                    "invalid fit",
                )
                score = accent_readout.score((t.test, photos), entry, learned)
                result = {**entry, "weight": learned.tolist(), "score": score}
                if not fit:
                    require(result == record, "changed development check")
                rows.append(result)
    require(fit or next(previous, None) is None, "extra development fit")
    totals = {a: sum(row["score"][2] for row in rows if row["arm"] == a) for a in ARMS}
    return {"rows": rows, "joint": totals}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--fit", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    study.dump(a.out / FILE, evaluate(a.source, fit=a.fit))
