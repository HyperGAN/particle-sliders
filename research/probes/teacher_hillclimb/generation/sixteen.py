"""Give the more expensive collector the same two improvements as the cheaper ones."""

import argparse
import csv
from functools import partial
from pathlib import Path

from .. import study
from ..archive import require
from . import (
    breadth,
    few_game,
    few_pairs,
    grade_game,
    mode_game,
    recovery_game,
    simulate,
    sparse,
    sparse_game,
    staged_game,
    stock,
    teaching,
)

TAG = "sixteen"
PLAN = TAG + "-plan.csv"
FROZEN = "b93af210770294e73e891fef6140ef5f69b84a02b7e3645ba9c333e78cf316e6"
RULES = {
    "shrunk": (few_pairs.SHRUNK, None),
    "pruned": (few_pairs.UPPER, sparse.prune),
}
ARMS = tuple(RULES)
SIZE = few_game.N * len(stock.CELLS) * len(ARMS) // stock.SHARDS


def choices(t, source):
    items = {
        a: few_pairs.simulate_choice(t, rule, source=source, refine=process)
        for a, (rule, process) in RULES.items()
    }
    # Only the estimates, their scaling limits and subsequent lessons may change.
    first, second = items.values()
    require(
        first.record()[:7] == second.record()[:7]
        and first.targeted_pairs == second.targeted_pairs,
        "different purchases, selections or answers at 16",
    )
    return items


def jobs(source, shard=None):
    old = staged_game.earlier(source)
    design = teaching.locked(source)
    photos = mode_game.first(source)
    for c, e, seed in sparse_game.tasks(shard):
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        for a, item in choices(t, source).items():
            previous = old[seed, "reference"]
            require(
                previous["condition"] == c
                and previous["effect"] == e
                and int(previous["starts"]) <= item.starts
                and set(map(int, previous["paid"].split())) <= set(item.paid)
                and set(map(int, previous["selected"].split())) <= set(item.selected),
                "missing earlier purchase",
            )
            rule = RULES[a][0]
            yield sparse_game.lesson(
                design,
                TAG,
                c,
                e,
                seed,
                a,
                (t.test, photos),
                item,
                rule.count,
                rule.multiplier,
            )


def plan(out, source):
    with (out / PLAN).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(few_game.COLUMNS)
        for _, meta, _ in jobs(source):
            writer.writerow(meta)


def checked(source, shard=None):
    return recovery_game.compare_plan(
        source / PLAN, FROZEN, few_game.COLUMNS, SIZE, shard, jobs(source, shard)
    )


def verify(source):
    design = teaching.locked(source)
    errors = []
    for (_, head, _, w), info, _ in checked(source):
        c, e, seed, a = head[:4]
        rule, process = RULES[a]
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        errors.append(
            grade_game.verify_one(
                t, rule, info, w, design, runner=partial(few_pairs.run, refine=process)
            )
        )
    require(len(errors) == SIZE * stock.SHARDS, "incomplete verification")
    return {"purchases": len(errors), "max_abs": float(max(errors))}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "verify", "fit"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.stage == "plan":
        plan(a.out, a.source)
    elif a.stage == "verify":
        study.dump(a.out / "sixteen-callbacks.json", verify(a.source))
    elif a.shard is None:
        p.error("need --shard")
    else:
        recovery_game.train(a.out, a.shard, TAG, checked(a.source, a.shard))
