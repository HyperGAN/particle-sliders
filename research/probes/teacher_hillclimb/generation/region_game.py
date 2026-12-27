"""Freeze the acquisition trace and cheap predictions before fitting any new edit."""

import argparse
import csv
from dataclasses import dataclass
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..policy import COUNT
from ..toy import works
from . import (
    agreement,
    geometry,
    region,
    release,
    simulate,
    stock,
    stream,
    texture_game,
    textures,
    votes,
)

TAG = "region"
PLAN = "region-plan.csv"
FROZEN = "1925261cca51232cad15d0d8c438543f18fa2307a47067e52d8341ff92c5661f"
METRICS = ("drawings", "photos", "joint", "wrong", "drawing_scenes", "photo_scenes")
COLUMNS = [
    *stock.HEAD,
    "starts",
    "renders",
    "paid",
    "selected",
    "direction",
    "limited",
    "correct_selected",
    "correct_direction",
    "weights_sha256",
    *METRICS,
]
SIZE = region.N * len(region.CELLS) // stock.SHARDS


@dataclass(frozen=True)
class Inputs:
    seed: int
    gram: np.ndarray


def tasks(shard=None):
    for j, (condition, effect) in enumerate(region.CELLS):
        for i in range(region.N):
            if shard is None or (j * region.N + i) // SIZE == shard:
                yield condition, effect, 950000 + 1000 * j + i


def score(boards, effect, w):
    if w is None:
        return [0] * len(METRICS)

    def check(gram, goal):
        visible = region.energy(gram, goal) > 1.0e-12
        yes = np.zeros(len(gram), dtype=bool)
        yes[visible] = pixels.passing(*pixels.readings(gram[visible], w, goal))
        return int(works(yes)), int(yes.sum())

    a, b = (check(gram, region.goal(effect)) for gram in boards)
    wrong = region.goal(region.other(effect))
    return [
        a[0],
        b[0],
        min(a[0], b[0]),
        max(check(g, wrong)[0] for g in boards),
        a[1],
        b[1],
    ]


def heldout(source):
    path = source / geometry.FILE
    require(
        archive.digest(path.read_bytes())
        == "11e5a23c9be2c029e34c57c78ee33b494f9e5d785929f21512c7202faf861baa",
        "changed geometry",
    )
    panel = archive.read(path)["heldout"]
    return geometry.bank(panel, "heldout", panel["source"])


def encode(ids):
    return " ".join(map(str, ids))


def trials(source, shard=None):
    bank = region.photos(source)
    test = heldout(source)
    inputs = textures.moments(textures.locked(source))
    scoring, rank = study.locked()[1], agreement.ranks()[1]
    floor = stream.locked(source)
    require(floor == 24, "changed purchase floor")
    for condition, effect, seed in tasks(shard):
        t = region.draw(bank, condition, effect, seed)
        mask = stream.purchase(t, t.menu, floor)
        boards = (region.drawings(seed), test)
        requests = Inputs(seed, inputs)
        entries = [
            ("clean", [], [], region.goal(effect), False),
            *region.choices(t, mask, scoring, rank),
        ]
        require(tuple(x[0] for x in entries) == region.ARMS, "changed order")
        for arm, ids, positions, w, limited in entries:
            clean = arm == "clean"
            n = COUNT if clean else len(ids)
            rows = np.arange(n)
            paid = [] if clean else np.flatnonzero(mask)
            starts = 0 if clean else len(mask)
            cost = starts + len(paid)
            record = [
                starts,
                cost,
                encode(paid),
                encode(ids),
                encode(positions),
                int(limited),
                int(t.correct.ravel()[ids].sum()),
                int(t.correct.ravel()[positions].sum()),
            ]
            digest = archive.digest(
                repr((record, t.indices[:starts].tolist())).encode()
            )
            head = [condition, effect, seed, arm, n, digest]
            require((w is not None) == (n == COUNT), "wrong availability")
            target = "" if w is None else archive.digest(w.astype("<f8").tobytes())
            coef = None if w is None else np.broadcast_to(w, (COUNT, *w.shape))
            fast = None if w is None else pixels.fit(inputs, coef)
            meta = [*head, *record, target, *score(boards, effect, fast)]
            yield (requests, head, rows, coef), list(map(str, meta)), boards


def predict(out, source):
    with (out / PLAN).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for _, meta, _ in trials(source):
            writer.writerow(meta)


def checked(source, shard=None):
    require(archive.digest((source / PLAN).read_bytes()) == FROZEN, "changed plan")
    ledger = list(votes.records(source / PLAN, COLUMNS))
    width = SIZE * len(region.ARMS)
    require(len(ledger) == stock.SHARDS * width, "different number of comparisons")
    if shard is not None:
        ledger = ledger[shard * width : (shard + 1) * width]
    for (trial, meta, boards), row in zip(trials(source, shard), ledger, strict=True):
        require(row == meta, "changed plan or prediction")
        yield trial, dict(zip(COLUMNS, meta, strict=True)), boards


def fit(out, source, shard):
    from .. import field

    require(all(version(k) == v for k, v in release.STACK.items()), "different game")
    stock.fit_trials(
        out,
        shard,
        TAG,
        (t for t, _, _ in checked(source, shard)),
        fit=partial(field.fit, release=release.VERSION),
        prepare=partial(texture_game.teaching, textures.locked(source)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("predict", "fit"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "predict":
        predict(args.out, args.source)
    elif args.shard is not None:
        fit(args.out, args.source, args.shard)
    else:
        p.error("please provide a training shard")
