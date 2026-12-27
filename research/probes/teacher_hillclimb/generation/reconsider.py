"""Price extra votes on the two adaptive location panels with one alternate fit."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive
from ..archive import require
from ..policy import COUNT
from . import (
    dispute,
    minimum_game,
    mode_game,
    modes,
    region,
    region_game,
    region_readout,
    simulate,
    stock,
    stream,
    teaching,
    votes,
)
from . import recovery as r
from . import recovery_game as game

TAG = "reconsider"
PLAN = TAG + "-plan.csv"
FROZEN = "1cde14e353127468fe4947a371f854df5533f2191f9307c50f53a50de9fe7da9"
SOURCES = (
    (r.TAG, r.FIRST[r.LOCATION], "paid", game.FROZEN),
    (minimum_game.TAG, minimum_game.FIRST[r.LOCATION], "later", minimum_game.FROZEN),
)
COLUMNS = [
    *stock.HEAD,
    "panel",
    "study",
    "first_selection",
    "exact_selection",
    "eligible",
    "first_votes",
    "order",
    "other_group",
    "correct",
    "extended_votes",
    "switched",
    "direction",
    "targets_sha256",
    "fields",
    "scale",
]


def tasks(shard=None):
    """Two sets of 20 in each of the eight original cells."""
    require(len(SOURCES) * r.N[r.LOCATION] == mode_game.N, "wrong panel size")
    for j, (condition, effect) in enumerate(region.CELLS):
        for k, (study, offset, arm, _) in enumerate(SOURCES):
            for i in range(r.N[r.LOCATION]):
                idx = j * mode_game.N + k * r.N[r.LOCATION] + i
                if shard is None or idx // mode_game.SIZE == shard:
                    yield study, condition, effect, offset + 1000 * j + i, arm


def first_plans(source):
    records = {}
    for tag, _, arm, digest in SOURCES:
        path = source / (tag + "-plan.csv")
        require(archive.digest(path.read_bytes()) == digest, "different prior plan")
        columns = game.COLUMNS if tag == r.TAG else minimum_game.COLUMNS
        for raw in votes.records(path, columns):
            row = dict(zip(columns, raw, strict=True))
            if row["panel"] == r.LOCATION and row["arm"] in ("clean", arm):
                records[int(row["seed"]), row["arm"]] = raw[: len(game.COLUMNS)]
    require(len(records) == 2 * mode_game.N * len(region.CELLS), "missing prior plan")
    return records


def trials(source, shard=None):
    old = first_plans(source)
    design = teaching.locked(source)
    bank = region.photos(source)
    photos = mode_game.first(source)
    rule = modes.locked(source)
    for study, c, e, seed, arm in tasks(shard):
        drawings, choices = r.collect(source, r.LOCATION, c, e, seed)
        paid = choices["paid"]
        for name, item in (("clean", choices["clean"]), (arm, paid)):
            _, meta, _ = game.lesson(
                design, r.LOCATION, c, e, seed, name, item, (drawings, photos)
            )
            require(meta == old[seed, name], "changed first outcome inputs")
        first = dict(zip(game.COLUMNS, old[seed, arm], strict=True))
        task = region.draw(bank, c, e, seed)
        mask = stream.purchase(task, task.menu, 24)
        eligible = int((mask & task.menu.valid[: len(mask)]).sum())
        trace, w = dispute.alternative(task, mask, rule, paid.weight, first)
        n = 0
        fields = ()
        scale = 1.0
        gram = np.empty((0, 13, 13))
        target = None
        if w is not None:
            fields, scale = design.schedule(w, False)
            gram = design.gram(fields) * scale**2
            target = np.broadcast_to(w, (COUNT, *w.shape))
            n = COUNT
        info = [
            r.LOCATION,
            study,
            first["selection_sha256"],
            old[seed, "clean"][5],
            eligible,
            first["votes"],
            *trace,
            region_game.encode(fields),
            scale,
        ]
        digest = archive.digest(repr((seed, info)).encode())
        head = [c, e, seed, "other", n, digest]
        lesson = game.Lesson(seed, gram, fields, scale)
        yield (
            (lesson, head, np.arange(n), target),
            list(map(str, [*head, *info])),
            drawings,
        )


def checked(source, shard=None):
    return game.compare_plan(
        source / PLAN, FROZEN, COLUMNS, mode_game.SIZE, shard, trials(source, shard)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "fit"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.stage == "plan":
        region_readout.write(
            a.out / PLAN, COLUMNS, (row for _, row, _ in trials(a.source))
        )
    elif a.shard is None:
        p.error("fit needs --shard")
    else:
        game.train(a.out, a.shard, TAG, checked(a.source, a.shard))
