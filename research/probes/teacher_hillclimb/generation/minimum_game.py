"""Buy until 16 qualify, then forecast the game from a small matched history."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .. import archive
from ..archive import require
from . import (
    breadth,
    grade_order,
    grade_search,
    length_forecast,
    mode_game,
    mode_search,
    modes,
    region,
    simulate,
    stock,
    stream,
    teaching,
    units,
    votes,
)
from . import recovery as r
from . import recovery_game as game

TAG = "minimum"
PLAN = TAG + "-plan.csv"
SAMPLE = TAG + "-sample.csv"
FROZEN = "a32705458a7f835086c87e80732f8e91662fbff36f1a5776d4a660b7e8f6be0b"
SAMPLE_SHA = "b89dac38d6698925ee7e2ca33fb8a75dcd5b511ddb31ddf1f61efa3fda6a1d3d"
ARMS = ("clean", "fixed_paid", "paid", "later")
COLUMNS = [*game.COLUMNS, "transported", "historical"]
FIRST = {r.REGULAR: 1710000, r.LOCATION: 1730000}
SIZE = len(ARMS) * sum(r.N[k] * len(r.CELLS[k]) for k in r.PANELS) // stock.SHARDS
K = 4
PAID = ("fixed_paid", "paid")


def tasks(shard=None):
    for key, c, e, seed in r.tasks(shard):
        yield key, c, e, seed - r.FIRST[key] + FIRST[key]


def sample(out, source):
    """Only the 144 old exports are needed downstream, with no outcome labels."""
    with (out / SAMPLE).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(stock.WEIGHTS)
        for row in stock.read_exports(source, False, r.TAG):
            if row[3] in PAID and int(row[2]) % 1000 < K:
                writer.writerow(row)


def old_jobs(source, design, photos):
    for key, c, e, seed in r.tasks():
        if seed % 1000 >= K:
            continue
        g, options = r.collect(source, key, c, e, seed)
        for a in PAID:
            job, _, _ = game.lesson(design, key, c, e, seed, a, options[a], (g, photos))
            yield job, g


def matrix(design, task):
    return length_forecast.transform(design, task.fields, task.scale)


def history(source, design, photos):
    path = source / SAMPLE
    require(archive.digest(path.read_bytes()) == SAMPLE_SHA, "different pilot inputs")
    bank = defaultdict(list)
    for row, (job, g) in zip(
        votes.records(path, stock.WEIGHTS),
        old_jobs(source, design, photos),
        strict=True,
    ):
        ((task, head, weights),) = stock.fitted([row], [job])
        e, arm = head[1], head[3]
        require(weights["stock"] is not None, "short historical collection")
        residual = matrix(design, task) @ (weights["stock"] - job[3][0])
        prior = r.score((g, photos), e, weights["stock"])[2]
        bank[e, arm].append((task.seed, residual, prior))
    for key in r.PANELS:
        for _, e in r.CELLS[key]:
            seeds = [[i for i, *_ in bank[e, arm]] for arm in PAID]
            require(
                seeds[0] == seeds[1]
                and len(set(seeds[0])) == K * sum(k == e for _, k in r.CELLS[key]),
                "unpaired historical fits",
            )
    return bank


def collect(source, key, c, e, seed):
    choices = {"clean": r.Estimate(0, (), (), (), (), units.goal(e))}
    if key == r.REGULAR:
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        drawings = t.test
        rule = grade_search.locked(source)["few"]
        order = grade_order.locked(source)
    else:
        require(key == r.LOCATION, "unknown collection")
        t = region.draw(region.photos(source), c, e, seed)
        drawings = region.drawings(seed)
    for arm, floor in (("paid", 16), ("later", 24)):
        if key == r.REGULAR:
            (item,) = grade_search.estimates(t, [rule], floor=floor, stop_order=order)
        else:
            mask = stream.purchase(t, t.menu, floor)
            group = mode_search.ask(t, mask, t.menu.review, protect_minority=True)
            checks = tuple((group.ids[i], v) for i, v in group.answers)
            selected, w, limited = group.estimate(modes.locked(source))
            item = r.estimate(t, mask, group.ids, selected, w, limited, checks)
        require(len(item.checks) <= (4 if key == r.REGULAR else 5), "too many grades")
        choices[arm] = item
    early, late = choices["paid"], choices["later"]
    require(
        early.starts <= late.starts and set(early.paid) <= set(late.paid),
        "purchases do not nest",
    )
    choices["fixed_paid"] = early
    return drawings, choices


def predictions(design, task, item, boards, e, history):
    prior = "".join(str(p) for _, _, p in history)
    if item.weight is None:
        return ["0" * len(history)] * 2
    errors = np.stack([err for _, err, _ in history])
    weights = item.weight + np.linalg.solve(matrix(design, task), errors)
    bits = "".join(str(r.score(boards, e, w)[2]) for w in weights)
    return [bits, prior]


def jobs(source, shard=None):
    design = teaching.locked(source)
    photos = mode_game.first(source)
    bank = history(source, design, photos)
    for key, c, e, seed in tasks(shard):
        drawings, choices = collect(source, key, c, e, seed)
        boards = drawings, photos
        for arm in ARMS:
            item = choices[arm]
            job, meta, _ = game.lesson(design, key, c, e, seed, arm, item, boards)
            if arm == "clean":
                new = ["", ""]
            else:
                old = "fixed_paid" if arm == "fixed_paid" else "paid"
                new = predictions(design, job[0], item, boards, e, bank[e, old])
            yield job, [*meta, *new], drawings


def plan(out, source):
    with (out / PLAN).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for _, meta, _ in jobs(source):
            writer.writerow(meta)


def checked(source, shard=None):
    return game.compare_plan(
        source / PLAN, FROZEN, COLUMNS, SIZE, shard, jobs(source, shard)
    )


def fit(out, source, shard):
    game.train(out, shard, TAG, checked(source, shard))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("sample", "plan", "fit"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "sample":
        sample(args.out, args.source)
    elif args.stage == "plan":
        plan(args.out, args.source)
    elif args.shard is None:
        p.error("need --shard")
    else:
        fit(args.out, args.source, args.shard)
