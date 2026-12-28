"""Check the same six examples for direction and amount on the original draws."""

import argparse
import csv
from dataclasses import replace
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..policy import COUNT
from . import (
    agreement,
    breadth,
    geometry,
    region_game,
    release,
    saving,
    simulate,
    stock,
    stream,
    texture_game,
    textures,
    votes,
)
from . import stream_game as sg

TAG = "six"
PLAN = "six-plan.csv"
FROZEN = "c4d5cdf8957e0c561e73d18764b11115c966096fcd98a601b73328a1562a5070"
COLUMNS = [*sg.HEAD, "original_fast", "six_fast"]
ARMS = ("stopped", "coarse_stopped")


def joint(gram, boards, coef, effect):
    if len(coef) < COUNT:
        return 0
    w = pixels.fit(gram, coef)
    return min(int(geometry.decisions(board, w, effect)[1]) for board in boards)


def trials(source, shard=None):
    rank = agreement.ranks()[1]
    scoring = study.locked()[1]
    floor = stream.locked(source)
    gram = textures.moments(textures.locked(source))
    heldout = region_game.heldout(source)
    path = source / sg.PLAN
    require(
        archive.digest(path.read_bytes()) == sg.FROZEN, "different stopped purchases"
    )
    before = votes.distinct(
        [
            ((int(r[2]), r[3]), r)
            for r in votes.records(path, sg.COLUMNS)
            if r[3] in ARMS
        ]
    )
    for c, e, seed in sg.tasks(shard):
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        for reader, arm in zip(saving.READERS, ARMS, strict=True):
            if reader == "coarse" and seed % 1000 >= sg.SUBSET:
                continue
            table = saving.view(t, reader)
            paid = stream.purchase(t, table, floor)
            pairs = stream.paid_pairs(t, table, paid, scoring)
            ids = pairs.pick(rank)
            cost = len(paid) + int(paid.sum())
            _, head, _, _ = stock.packet(t, c, arm, ids, paid, cost=cost)
            fixed = [*head, len(paid), cost]
            old, chosen, limited = stream.target(t, ids, pairs, rank, "top")

            def meta(w, positions, limited, fixed=fixed):
                return list(
                    map(
                        str,
                        [
                            *fixed,
                            " ".join(map(str, positions)),
                            int(limited),
                            archive.digest(w.astype("<f8").tobytes()),
                        ],
                    )
                )

            require(
                meta(old, chosen, limited) == before[seed, arm][: len(sg.HEAD)],
                "changed comparator",
            )
            coef, six, hit = stream.target(
                t, ids, pairs, rank, "review", scale_on_direction=True
            )
            job = replace(t, gram=gram), head, np.arange(len(ids)), coef
            predictions = [
                str(joint(gram, (t.test, heldout), z, e)) for z in (old, coef)
            ]
            yield job, [*meta(coef, six, hit), *predictions]


def predict(out, source):
    with (out / PLAN).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for _, row in trials(source):
            writer.writerow(row)


def panel(shard=None, *, source=simulate.DATA, ledger=None):
    require(archive.digest((source / PLAN).read_bytes()) == FROZEN, "changed six plan")
    wanted = {i for _, _, i in sg.tasks(shard)}
    rows = (r for r in votes.records(source / PLAN, COLUMNS) if int(r[2]) in wanted)
    for (job, meta), row in zip(trials(source, shard), rows, strict=True):
        require(row == meta, "different six or predictions")
        if ledger is not None:
            ledger.append(dict(zip(COLUMNS, row, strict=True)))
        yield job


def verify(source):
    floor = stream.locked(source)
    log = []
    errors = []
    for task, head, _, coef in panel(source=source, ledger=log):
        err = sg.checked_purchase(
            task,
            head,
            coef,
            log[-1],
            floor,
            prefer_review=True,
            scale_on_direction=True,
        )
        errors.append(err)
    require(len(errors) == 400, "missing six comparisons")
    return {"collections": len(errors), "max_abs": max(errors)}


def fit(out, source, shard):
    from .. import field

    require(all(version(k) == v for k, v in release.STACK.items()), "different game")
    stock.fit_trials(
        out,
        shard,
        TAG,
        panel(shard, source=source),
        fit=partial(field.fit, release=release.VERSION),
        prepare=partial(texture_game.teaching, textures.locked(source)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("predict", "verify", "fit"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "predict":
        predict(args.out, args.source)
    elif args.stage == "verify":
        study.dump(args.out / "six-callbacks.json", verify(args.source))
    elif args.shard is not None:
        fit(args.out, args.source, args.shard)
    else:
        p.error("select a training shard")
