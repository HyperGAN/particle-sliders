"""Link adaptive purchases to frozen fixed-count trials before training."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .. import archive, study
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
    staged,
    stock,
    teaching,
    votes,
)

TAG = "staged"
PLAN = TAG + "-plan.csv"
FROZEN = "4aa85a3d7775530592c9a66fe0ffb32717bd2a32b8eef44b2238c56ec176cde2"
COLUMNS = [*sparse_game.COLUMNS, "winner", "strengths", "chosen_sha256"]
SIZE = few_game.N // 2


def earlier(source):
    path = source / sparse_game.PLAN
    require(
        archive.digest(path.read_bytes()) == sparse_game.FROZEN, "changed fixed plan"
    )
    result = {}
    for row in votes.records(path, sparse_game.COLUMNS):
        info = dict(zip(sparse_game.COLUMNS, row, strict=True))
        key = (int(info["seed"]), info["arm"])
        require(key not in result, "duplicate fixed purchase")
        result[key] = info
    require(len(result) == sparse_game.SIZE * stock.SHARDS, "missing earlier receipt")
    return result


def fixed(c, t, n, design, photos, source):
    rule = staged.rule(n)
    item = few_pairs.simulate_choice(t, rule, source=source, refine=sparse.prune)
    job, meta, g = sparse_game.lesson(
        design,
        TAG if n == 4 else sparse_game.TAG,
        c,
        t.effect,
        t.seed,
        staged.COUNTS[n],
        (t.test, photos),
        item,
        n,
        rule.multiplier,
    )
    return job, dict(zip(sparse_game.COLUMNS, [*meta, ""], strict=True)), g


def jobs(source, shard=None):
    earlier_rows = earlier(source)
    design = teaching.locked(source)
    photos = mode_game.first(source)
    for c, e, seed in sparse_game.tasks(shard):
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        n, trace = staged.simulate_count(t)
        job, four, g = fixed(c, t, 4, design, photos, source)
        selected = four
        if n > 4:
            _, selected, _ = fixed(c, t, n, design, photos, source)
            require(
                selected == earlier_rows[seed, staged.COUNTS[n]], "changed fixed lesson"
            )
        require(
            set(four["paid"].split()) <= set(selected["paid"].split())
            and int(four["starts"]) <= int(selected["starts"])
            and max(len(x["votes"]) for x in (four, selected)) <= 4,
            "non-nested payments or excess grades",
        )
        yield (
            job,
            [
                *four.values(),
                selected["arm"],
                " ".join(map(str, trace)),
                selected["selection_sha256"],
            ],
            g,
        )


def checked(source, shard=None):
    return recovery_game.compare_plan(
        source / PLAN, FROZEN, COLUMNS, SIZE, shard, jobs(source, shard)
    )


def plan(out, source):
    require(
        archive.read(source / staged.ARTIFACT) == staged.develop(source),
        "changed stopping rule development",
    )
    with (out / PLAN).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for _, row, _ in jobs(source):
            writer.writerow(row)


def verify(source):
    """Replay both the four-pair arm and the rule that may buy more."""
    errors = []
    design = teaching.locked(source)
    photos = mode_game.first(source)
    counts = {v: k for k, v in staged.COUNTS.items()}

    def adaptive(start, edit, ask, *, seed, rule):
        inputs, paid, n, trace = staged.purchase(start, edit, seed=seed)
        require(
            n == rule.count
            and len(trace) == len(expected)
            and np.allclose(trace, expected, atol=1e-9, rtol=0),
            "different decision or strength from full RGB",
        )
        return few_pairs.finish(inputs, paid, ask, rule, refine=sparse.prune)

    def four(start, edit, ask, *, seed, rule):
        return few_pairs.run(
            start, edit, ask, seed=seed, rule=rule, refine=sparse.prune
        )

    for (_, head, _, w), row, _ in checked(source):
        c, e, seed = head[:3]
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        errors.append(
            grade_game.verify_one(t, staged.rule(4), row, w, design, runner=four)
        )
        expected = tuple(map(float, row["strengths"].split()))
        n = counts[row["winner"]]
        selected, info, _ = fixed(c, t, n, design, photos, source)
        require(
            info["selection_sha256"] == row["chosen_sha256"], "changed chosen lesson"
        )
        errors.append(
            grade_game.verify_one(
                t, staged.rule(n), info, selected[3], design, runner=adaptive
            )
        )
    require(len(errors) == 2 * SIZE * stock.SHARDS, "missing callbacks")
    return {"purchases": len(errors), "max_abs": float(max(errors))}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "verify", "fit"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "plan":
        plan(args.out, args.source)
    elif args.stage == "verify":
        study.dump(args.out / "staged-callbacks.json", verify(args.source))
    elif args.shard is None:
        p.error("need --shard")
    else:
        recovery_game.train(args.out, args.shard, TAG, checked(args.source, args.shard))
