"""Buy and grade from full pixels at each price without unpurchased information."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import (
    breadth,
    geometry,
    grade_game,
    grade_order,
    grade_search,
    mode_replay,
    region,
    render,
    simulate,
    stream,
    teaching,
)
from . import minimum_game as game
from . import recovery as r


def verify(source, cache):
    require(
        region.extract(cache) == archive.read(source / region.SOURCE),
        "different location collection",
    )
    fields = np.stack(
        [geometry.features(render.load(cache, i)) for i in render.FOLDS["confirmation"]]
    )
    photos = region.photos(source)
    design = teaching.locked(source)
    rule = grade_search.locked(source)["few"]
    order = grade_order.locked(source)
    totals = {
        key: {
            a: {"requests": 0, "renders": 0, "checks": 0, "max_abs": 0.0}
            for a in ("paid", "later")
        }
        for key in r.PANELS
    }
    for (task, head, _, target), info, _ in game.checked(source):
        c, e, seed, arm = head[:4]
        if arm not in ("paid", "later"):
            continue
        floor = 16 if arm == "paid" else 24
        tag = info["panel"]
        if tag == r.REGULAR:
            t = simulate.draw(e, c, seed, n=breadth.STREAM)
            error = grade_game.verify_one(
                t, rule, info, target, design, stop_order=order, floor=floor
            )
        else:
            t = region.draw(photos, c, e, seed)
            mask = stream.purchase(t, t.menu, floor)
            require(
                " ".join(map(str, np.flatnonzero(mask))) == info["paid"],
                "different location purchase",
            )
            error, w = mode_replay.purchase(
                t,
                fields[t.indices],
                mask,
                {**info, "arm": "minority"},
                target,
                return_map=True,
                floor=floor,
            )
            if w is not None:
                ids, scale = design.schedule(w, False)
                require(
                    ids == task.fields and abs(scale - task.scale) < 1e-9,
                    "different location demonstration",
                )
        stats = totals[tag][arm]
        stats["requests"] += 1
        stats["renders"] += int(info["renders"])
        stats["checks"] += len(info["votes"])
        stats["max_abs"] = max(stats["max_abs"], float(error))
    for key, arms in totals.items():
        require(
            all(v["requests"] == r.N[key] * len(r.CELLS[key]) for v in arms.values()),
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
    study.dump(args.out / "minimum-callbacks.json", verify(args.source, args.cache))
