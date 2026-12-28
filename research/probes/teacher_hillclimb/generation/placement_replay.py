"""Check the proposed purchases by giving the collector only real pixel arrays."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import (
    geometry,
    mode_replay,
    placement,
    placement_game,
    region,
    render,
    simulate,
    teaching,
)


def verify(source, cache):
    bank = region.photos(source)
    require(
        region.extract(cache) == archive.read(source / region.SOURCE),
        "different inputs",
    )
    fields = np.stack(
        [geometry.features(render.load(cache, i)) for i in render.FOLDS["confirmation"]]
    )
    design = teaching.locked(source)
    costs = {
        k: {
            "purchases": 0,
            "renders": 0,
            "questions": 0,
            "max_abs": 0.0,
            "max_scale": 0.0,
        }
        for k in placement.PRICES
    }
    for (lesson, head, _, target), info, _ in placement_game.checked(source):
        c, e, seed, arm = head[:4]
        if arm not in placement.PRICES:
            continue
        t = region.draw(bank, c, e, seed)
        n = int(info["starts"])
        mask = np.zeros_like(t.menu.valid[:n])
        mask.flat[list(map(int, info["paid"].split()))] = True
        error, w = mode_replay.purchase(
            t,
            fields[t.indices],
            mask,
            info,
            target,
            return_map=True,
            runner=partial(placement.run, plan=arm),
            limit=9,
        )
        charge = costs[arm]
        if w is not None:
            ids, scale = design.schedule(w, False)
            diff = abs(scale - lesson.scale)
            require(ids == lesson.fields and diff < 1e-9, "changed teaching fields")
            charge["max_scale"] = max(charge["max_scale"], diff)
        charge["purchases"] += 1
        charge["renders"] += int(info["renders"])
        charge["questions"] += len(info["votes"])
        charge["max_abs"] = max(charge["max_abs"], error)
    require(
        all(
            x["purchases"] == len(region.CELLS) * placement_game.N
            for x in costs.values()
        ),
        "partial replay",
    )
    return costs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--cache", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    study.dump(args.out / "placement-callbacks.json", verify(args.source, args.cache))
