"""Freeze lighter purchases, matched teaching and exact reuse before the game."""

import argparse
import csv
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import (
    breadth,
    changed,
    few_game,
    few_pairs,
    few_search,
    grade_game,
    mode_game,
    recovery,
    recovery_game,
    release,
    simulate,
    sparse,
    stock,
    teaching,
    units,
)

TAG = "sparse"
PLAN = TAG + "-plan.csv"
FROZEN = "5d1564ed19b0f4cad95485767ff691fb27687a55f14be92543d836e797d092b0"
ARMS = ("clean", "reference", "six", "plain", "eight", "ungraded", "twelve")
COLUMNS = [*few_game.COLUMNS, "reuse"]
SIZE = len(ARMS) * few_game.N // 2
FIRST = 2110000


def tasks(shard=None):
    for c, e, seed in few_game.tasks(shard):
        yield c, e, seed - few_game.FIRST + FIRST


def policies(source):
    eight = sparse.rule(8)
    prune = {"refine": sparse.prune}
    return {
        "reference": (few_search.locked(source), {}),
        "six": (sparse.rule(6), prune),
        "plain": (eight, {}),
        "eight": (eight, prune),
        "ungraded": (eight, {**prune, "review": False}),
        "twelve": (sparse.rule(12), prune),
    }


def options(t, rules, source):
    rows = {
        "clean": (recovery.Estimate(0, (), (), (), (), units.goal(t.effect)), 0, 1.0)
    }
    for a, (rule, kwargs) in rules.items():
        item = few_pairs.simulate_choice(t, rule, source=source, **kwargs)
        rows[a] = (item, rule.count, rule.multiplier)
    clean, reference, six, plain, eight, ungraded, twelve = (rows[a][0] for a in ARMS)
    require(
        not clean.paid
        and set(six.paid) <= set(plain.paid) <= set(reference.paid)
        and plain.paid == eight.paid == ungraded.paid
        and plain.selected == eight.selected == ungraded.selected
        and plain.direction == eight.direction
        and plain.checks == eight.checks
        and not ungraded.checks
        and twelve.paid == reference.paid
        and twelve.direction == reference.direction
        and twelve.checks == reference.checks
        and all(len(x.checks) <= 4 for x, _, _ in rows.values()),
        "unmatched evidence or excess inspections",
    )
    return rows


def lesson(methods, tag, c, e, seed, a, panels, item, n, factor):
    job, meta, g = recovery_game.lesson(methods, tag, c, e, seed, a, item, panels)
    direct, calibration = recovery_game.predict(
        panels, e, item.weight, methods.errors(e, a.startswith("fixed_")) * factor
    )
    require(
        meta[-2] == str(direct)
        and (len(item.selected) == n) == (item.weight is not None),
        "different estimate or collection size",
    )
    meta[-1] = str(calibration)
    return job, [*meta, str(n), str(len(item.selected)), str(factor)], g


def jobs(source, shard=None):
    methods = teaching.locked(source)
    rules = policies(source)
    photos = mode_game.first(source)
    for c, e, seed in tasks(shard):
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        panels = (t.test, photos)
        previous = None
        for a, (item, n, factor) in options(t, rules, source).items():
            job, meta, g = lesson(methods, TAG, c, e, seed, a, panels, item, n, factor)
            trial = (job, meta, g)
            reuse = ""
            if (
                a == "ungraded"
                and item.weight is not None
                and changed.identical(previous, trial)
            ):
                require(previous[0][1][3] == "eight", "unmatched reuse")
                reuse = "eight"
            yield job, [*meta, reuse], g
            previous = trial


def plan(out, source):
    require(
        archive.read(source / sparse.ARTIFACT) == sparse.develop(source),
        "changed development measurements",
    )
    with (out / PLAN).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for _, meta, _ in jobs(source):
            writer.writerow(meta)


def checked(source, shard=None):
    return recovery_game.compare_plan(
        source / PLAN, FROZEN, COLUMNS, SIZE, shard, jobs(source, shard)
    )


def verify(source):
    rules = policies(source)
    design = teaching.locked(source)
    errors = []
    for (_, head, _, w), info, _ in checked(source):
        c, e, seed, a = head[:4]
        if a == "clean":
            continue
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        rule, kwargs = rules[a]
        errors.append(
            grade_game.verify_one(
                t, rule, info, w, design, runner=partial(few_pairs.run, **kwargs)
            )
        )
    require(
        len(errors) == len(rules) * len(stock.CELLS) * few_game.N, "incomplete replay"
    )
    return {"purchases": len(errors), "max_abs": float(max(errors))}


class Training:
    """Reuse an adjacent result only when both the receipt and the tensors agree."""

    def __init__(self, fit, prefix=""):
        self.fit = fit
        self.prefix = prefix
        self.previous = None
        self.current = None

    def trials(self, rows):
        for job, info, _ in rows:
            self.current = info
            yield job

    def __call__(self, x, y, *, seed, **config):
        if self.current["reuse"]:
            require(self.previous is not None, "missing graded result")
            before, X, Y, old_seed, old_config, answer = self.previous
            require(
                self.current["arm"] == self.prefix + "ungraded"
                and before == self.current["reuse"] == self.prefix + "eight"
                and seed == old_seed
                and old_config == config
                and x.dtype == X.dtype
                and y.dtype == Y.dtype
                and np.array_equal(x, X)
                and np.array_equal(y, Y),
                "different inputs for a reused fit",
            )
            self.previous = None
            return answer.copy()
        result = self.fit(x, y, seed=seed, **config)
        self.previous = (self.current["arm"], x, y, seed, config, result)
        return result


def fit(out, source, shard):
    from .. import field

    require(all(version(k) == v for k, v in release.STACK.items()), "wrong release")
    trainer = Training(partial(field.fit, release=release.VERSION))
    stock.fit_trials(
        out,
        shard,
        TAG,
        trainer.trials(checked(source, shard)),
        fit=trainer,
        prepare=recovery_game.demonstration,
    )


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
        study.dump(args.out / "sparse-callbacks.json", verify(args.source))
    elif args.shard is None:
        p.error("need --shard")
    else:
        fit(args.out, args.source, args.shard)
