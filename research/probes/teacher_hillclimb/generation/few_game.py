"""Lock 1,000 paired requests and 200 additional dose checks before training."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from . import (
    breadth,
    few_search,
    mode_game,
    simulate,
    stock,
    strength_trial,
    teaching,
)
from . import few_pairs as few
from . import recovery_game as game

TAG = "few"
EXTRA = "multipliers"
ARMS = {TAG: ("clean", "small", "reference", "full"), EXTRA: ("lower", "higher")}
RATIO = {"lower": 0.8, "higher": 1.1}
N = 100
CHECK = 10
FIRST = 1810000
SIZE = (N * len(ARMS[TAG]) + CHECK * len(RATIO)) // 2
COLUMNS = [*game.COLUMNS, "eligible_goal", "supplied_pairs", "multiplier"]
PLAN = TAG + "-plan.csv"
FROZEN = "22f82f4734f75b24a74564fc7b635f72502a9f2ceea14460987189b8345570a3"


def tasks(shard=None):
    """Even and odd offsets split each condition over two equal shards."""
    for k in range(stock.SHARDS) if shard is None else [shard]:
        require(0 <= k < stock.SHARDS, "bad shard")
        j, first = divmod(k, 2)
        c, e = stock.CELLS[j]
        for i in range(first, N, 2):
            yield c, e, FIRST + 1000 * j + i


def options(source, rule, c, e, seed):
    t = simulate.draw(e, c, seed, n=breadth.STREAM)
    _, earlier = strength_trial.options(source, c, e, seed)
    small = few.simulate_choice(t, rule, source=source)
    ref = few.simulate_choice(t, few.REFERENCE, source=source)
    require(
        set(small.paid) <= set(ref.paid) <= set(earlier["full95"].paid)
        and small.starts <= ref.starts <= 32
        and max(len(small.checks), len(ref.checks)) <= 4,
        "unexpected price or grades",
    )
    rows = {
        "clean": (earlier["clean"], 0, 1.0),
        "small": (small, rule.count, rule.multiplier),
        "reference": (ref, COUNT, few.REFERENCE.multiplier),
        "full": (earlier["full95"], COUNT, 0.95),
    }
    if seed % 1000 < CHECK:
        for a, m in RATIO.items():
            w = None if small.weight is None else small.weight * m
            rows[a] = replace(small, weight=w), rule.count, rule.multiplier * m
    return t.test, rows


def jobs(source, shard=None):
    rule = few_search.locked(source)
    design = teaching.locked(source)
    photos = mode_game.first(source)
    for c, e, seed in tasks(shard):
        g, choices = options(source, rule, c, e, seed)
        for a, (item, required, factor) in choices.items():
            tag = EXTRA if a in RATIO else TAG
            job, meta, _ = game.lesson(design, tag, c, e, seed, a, item, (g, photos))
            # The same reference error is scaled along with the supplied map.
            # Keep this prediction distinct from the unscaled two-fit estimate.
            direct, pilot = game.predict(
                (g, photos), e, item.weight, design.errors(e, False) * factor
            )
            require(
                meta[-2] == str(direct)
                and (len(item.selected) == required) == (item.weight is not None),
                "different prediction or purchase shortfall",
            )
            meta[-1] = str(pilot)
            yield job, [*meta, str(required), str(len(item.selected)), str(factor)], g


def plan(out, source):
    require(
        few_search.develop(out, source) == archive.read(source / few_search.FILE),
        "changed small-pair screen",
    )
    with (out / PLAN).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for _, meta, _ in jobs(source):
            writer.writerow(meta)


def checked(source, shard=None):
    return game.compare_plan(
        source / PLAN, FROZEN, COLUMNS, SIZE, shard, jobs(source, shard)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "fit", "verify"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "plan":
        plan(args.out, args.source)
    elif args.stage == "verify":
        from . import few_callbacks

        study.dump(args.out / "few-callbacks.json", few_callbacks.verify(args.source))
    elif args.shard is None:
        p.error("need --shard")
    else:
        game.train(args.out, args.shard, TAG, checked(args.source, args.shard))
