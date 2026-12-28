"""Repeat the sparse binary checks through the user-facing array callbacks."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import collect, geometry, modes, region, render, simulate, stream
from . import mode_game as game


def purchase(
    t, fields, mask, info, target, *, return_map=False, floor=24, runner=None, limit=5
):
    view = t.menu
    opened, edits, inspected = [], [], []

    def start(i):
        require(i == len(opened) < len(mask), "unexpected neutral")
        opened.append(i)
        return collect.Neutral(view.frame[i], 0, -1, fields[i])

    def edit(i, k):
        require(i in opened and mask[i, k] and (i, k) not in edits, "unexpected edit")
        edits.append((i, k))
        if not view.valid[i, k]:
            return None
        # All location grades are hidden from the acquisition and ranking steps.
        return collect.Edit(
            view.on[i, k],
            -1,
            view.quality[i, k],
            view.matched[i, k],
            fields[i] @ t.coef[i, k],
        )

    def review(i, k):
        require(
            len(inspected) < limit
            and (i, k) in edits
            and view.valid[i, k]
            and (i, k) not in inspected,
            "unauthorized location grade",
        )
        inspected.append((i, k))
        return bool(view.review[i, k])

    def encode(keys):
        return game.rg.encode(i * mask.shape[1] + k for i, k in keys)

    if runner is None:
        result = modes.run(
            start,
            edit,
            review,
            seed=t.seed,
            protect_minority=info["arm"] == "minority",
            floor=floor,
        )
    else:
        result = runner(start, edit, review, seed=t.seed)
    collection = result.collection
    require(
        collection.bought == tuple(edits)
        and collection.starts == len(opened) == len(mask)
        and len(edits) == mask.sum()
        and collection.renders == int(info["renders"])
        and encode(collection.chosen) == info["selected"]
        and encode(collection.direction) == info["direction"]
        and encode(inspected) == info["inspections"]
        and tuple(inspected) == tuple(k for k, _ in result.answers)
        and "".join(str(int(a)) for _, a in result.answers) == info["votes"]
        and collection.limited == bool(int(info["limited"])),
        "different reviews or teachers",
    )
    if target is None:
        require(collection.common is None, "trained on incomplete collection")
        return (0.0, None) if return_map else 0.0
    error = float(np.abs(target - collection.common).max())
    require(error < 1e-9, "different map from full pixels")
    return (error, collection.common) if return_map else error


def verify(source, cache):
    bank = region.photos(source)
    require(
        region.extract(cache) == archive.read(source / region.SOURCE),
        "different inputs",
    )
    fields = np.stack(
        [geometry.features(render.load(cache, i)) for i in render.FOLDS["confirmation"]]
    )
    rows = iter(game.checked(source))
    total = 0
    errors = []
    for c, e, seed in game.tasks():
        t = region.draw(bank, c, e, seed)
        mask = stream.purchase(t, t.menu, 24)
        frames = fields[t.indices]
        for arm in game.ARMS:
            (_, head, _, target), record, _ = next(rows)
            require(head[:4] == [c, e, seed, arm], "different task")
            if arm in ("group", "minority"):
                errors.append(purchase(t, frames, mask, record, target))
                total += len(record["votes"])
    require(next(rows, None) is None and len(errors) == 640, "missing callback")
    return {"queries": total, "collections": len(errors), "max_abs": max(errors)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--cache", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    study.dump(args.out / "modes-callbacks.json", verify(args.source, args.cache))
