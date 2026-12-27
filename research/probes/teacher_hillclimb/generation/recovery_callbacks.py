"""Repeat the 480 stopped purchases using actual pixel arrays, outside the trainer."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from . import (
    breadth,
    geometry,
    mode_replay,
    region,
    render,
    simulate,
    stock,
    stream,
    stream_game,
)
from . import recovery as r
from . import recovery_game as game


def verify(source, cache):
    require(
        region.extract(cache) == archive.read(source / region.SOURCE),
        "different location collection",
    )
    photos = region.photos(source)
    fields = np.stack(
        [geometry.features(render.load(cache, i)) for i in render.FOLDS["confirmation"]]
    )
    totals = {
        k: {
            "requests": 0,
            "renders": 0,
            "location_checks": 0,
            "targeted_pairs": 0,
            "max_abs": 0.0,
        }
        for k in r.PANELS
    }
    for (task, head, _, target), info, _ in game.checked(source):
        c, e, seed, arm = head[:4]
        if arm != "paid":
            continue
        tag = info["panel"]
        if tag == r.REGULAR:
            t = simulate.draw(e, c, seed, n=breadth.STREAM)
            n = int(info["starts"])
            mask = np.zeros_like(t.menu.valid[:n])
            mask.flat[list(map(int, info["paid"].split()))] = True
            ids = np.array(info["selected"].split(), dtype=int)
            _, check, _, _ = stock.packet(
                t, c, arm, ids, mask, cost=int(info["renders"])
            )
            error = stream_game.checked_purchase(t, check, target, info, 24)
        else:
            t = region.draw(photos, c, e, seed)
            mask = stream.purchase(t, t.menu, 24)
            error = mode_replay.purchase(
                t, fields[t.indices], mask, {**info, "arm": "minority"}, target
            )
        if head[4] == COUNT:
            x, y = game.demonstration(task, np.arange(COUNT), target)
            require(np.allclose(x @ target, y, atol=1e-12, rtol=0), "changed operator")
        stats = totals[tag]
        stats["requests"] += 1
        stats["renders"] += int(info["renders"])
        stats["location_checks"] += len(info["votes"])
        stats["targeted_pairs"] += int(info["targeted_pairs"])
        stats["max_abs"] = max(stats["max_abs"], float(error))
    require(
        all(v["requests"] == r.N[k] * len(r.CELLS[k]) for k, v in totals.items()),
        "partial replay",
    )
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--cache", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    study.dump(args.out / "recovery-callbacks.json", verify(args.source, args.cache))
