"""Match a second, faint requested color to each earlier eight-pair purchase."""

import argparse
import csv
from pathlib import Path

from .. import archive, pixels, study
from ..archive import require
from . import (
    accent,
    breadth,
    few_game,
    few_pairs,
    grade_game,
    mode_game,
    recovery,
    recovery_game,
    simulate,
    sparse,
    sparse_game,
    staged_game,
    stock,
    teaching,
)

TAG = "accent"
PLAN = TAG + "-plan.csv"
FROZEN = "00c89abd7774efe6d28601cce1dde31ef65335e31bfa8aefa62c0e905641a243"
ARMS = ("ordinary", "clean", "plain", "eight", "protected")
COLUMNS = few_game.COLUMNS
SIZE = len(ARMS) * few_game.N // 2
PAYMENT = ("starts", "renders", "paid", "selected")
REVIEW = (*PAYMENT, "direction", "inspections", "votes", "limited", "targeted_pairs")


def options(t, source):
    mask, g, pos, answers = few_pairs.draw(t, 8, source=source)
    for name, transform in (
        ("plain", None),
        ("eight", sparse.prune),
        ("protected", accent.refine(g, pos)),
    ):
        direction, w, limited = few_pairs.estimate(
            g, pos, accent.RULE, refine=transform
        )
        yield (
            name,
            recovery.estimate(
                t, mask, g.ids, direction, w, limited, answers, required=8
            ),
        )


def choices(t, source):
    modified, goal = accent.compound(t)
    yield "ordinary", dict(options(t, source))["protected"], pixels.filters(t.effect)[0]
    yield "clean", recovery.Estimate(0, (), (), (), (), goal), goal
    for name, entry in options(modified, source):
        yield name, entry, goal


def jobs(source, shard=None):
    earlier = staged_game.earlier(source)
    design = teaching.locked(source)
    photos = mode_game.first(source)
    for c, e, seed in sparse_game.tasks(shard):
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        boards = (t.test, photos)
        ordinary = earlier[seed, "eight"]
        for name, item, goal in choices(t, source):
            job, meta, g = recovery_game.lesson(
                design, TAG, c, e, seed, name, item, boards
            )
            n, factor = (0, 1.0) if name == "clean" else (8, accent.RULE.multiplier)
            if item.weight is not None:
                pred = accent.predictions(
                    boards, item.weight[None], goal, design.errors(e, False) * factor
                )
                meta[-2:] = map(str, pred[0])
            meta.extend(map(str, (n, len(item.selected), factor)))
            info = dict(zip(COLUMNS, meta, strict=True))
            if name != "clean":
                require(
                    all(info[k] == ordinary[k] for k in PAYMENT), "different purchase"
                )
                if name == "plain":
                    tint_review = info
                baseline = ordinary if name == "ordinary" else tint_review
                require(
                    all(info[k] == baseline[k] for k in REVIEW),
                    "different graded group",
                )
            yield job, meta, g


def plan(out, source):
    require(
        archive.read(source / accent.DEV) == accent.develop(source),
        "changed exploration",
    )
    with (out / PLAN).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for _, row, _ in jobs(source):
            writer.writerow(row)


def checked(source, shard=None):
    return recovery_game.compare_plan(
        source / PLAN, FROZEN, COLUMNS, SIZE, shard, jobs(source, shard)
    )


def verify(source):
    design = teaching.locked(source)
    errors = []

    def protect(start, edit, ask, *, seed, rule):
        require(rule == accent.RULE, "different policy")
        return accent.run(start, edit, ask, seed=seed)

    def prune(start, edit, ask, *, seed, rule):
        return few_pairs.run(
            start, edit, ask, seed=seed, rule=rule, refine=sparse.prune
        )

    for (_, head, _, w), row, _ in checked(source):
        c, e, seed, name = head[:4]
        if name == "clean":
            continue
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        if name != "ordinary":
            t, _ = accent.compound(t)
        runner = {
            "ordinary": protect,
            "protected": protect,
            "plain": few_pairs.run,
            "eight": prune,
        }[name]
        errors.append(
            grade_game.verify_one(t, accent.RULE, row, w, design, runner=runner)
        )
    require(len(errors) == 4 * len(stock.CELLS) * few_game.N, "missing purchase")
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
        study.dump(a.out / "accent-callbacks.json", verify(a.source))
    elif a.shard is None:
        p.error("need --shard")
    else:
        recovery_game.train(a.out, a.shard, TAG, checked(a.source, a.shard))
