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
    teaching,
)
from . import recovery as r
from . import recovery_game as game


def verify(source, cache):
    require(
        region.extract(cache) == archive.read(source / region.SOURCE),
        "different location collection",
    )
    photos = region.photos(source)
    design = teaching.locked(source)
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
            "field_matches": 0,
            "max_scale_error": 0.0,
            "max_training_error": 0.0,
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
            error, w = stream_game.checked_purchase(
                t, check, target, info, 24, return_map=True
            )
        else:
            t = region.draw(photos, c, e, seed)
            mask = stream.purchase(t, t.menu, 24)
            error, w = mode_replay.purchase(
                t,
                fields[t.indices],
                mask,
                {**info, "arm": "minority"},
                target,
                return_map=True,
            )
        stats = totals[tag]
        if head[4] == COUNT:
            ids, scale = design.schedule(w, False)
            require(ids == task.fields, "different textures from full pixels")
            stats["field_matches"] += 1
            ds = abs(task.scale - scale)
            x, y = game.demonstration(task, np.arange(COUNT), target)
            live_x, live_y, live_s = teaching.demonstrate(w, source=source)
            diff = float(max(np.abs(live_x - x).max(), np.abs(live_y - y).max()))
            require(
                live_s == scale
                and ds < 1e-9
                and diff < 1e-9
                and np.allclose(live_x @ w, live_y, atol=1e-12, rtol=0),
                "different demonstration from full pixels",
            )
            stats["max_scale_error"] = max(stats["max_scale_error"], ds)
            stats["max_training_error"] = max(stats["max_training_error"], diff)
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
