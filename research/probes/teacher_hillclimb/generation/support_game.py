"""Match four additional first fits against the earlier purchases of tinted examples."""

import argparse
import csv
from dataclasses import dataclass
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from . import (
    accent,
    accent_game,
    breadth,
    few_game,
    few_pairs,
    grade_game,
    mode_game,
    recovery,
    release,
    simulate,
    sparse_game,
    stock,
    support,
    support_pilot,
    teaching,
    votes,
)
from . import recovery_game as game

TAG = "support"
PLAN = TAG + "-plan.csv"
FROZEN = "de483d4c0e3dd7a02613910f5b4e07d554b4163fa1160d8b56a543a20f28ed38"
ARMS = ("clean", "protected", "unmasked", "weighted")
COLUMNS = [
    *game.COLUMNS[:-2],
    "active",
    "masked",
    "previous",
    "direct",
    "add",
    "product",
    "all_add",
    "all_product",
]
SIZE = len(ARMS) * few_game.N // 2


@dataclass(frozen=True)
class Lesson(game.Lesson):
    masked: bool


def demonstrate(task, scenes, coef):
    x, y = game.demonstration(task, scenes, coef)
    if task.masked:
        x = support.restrict(x, coef[0])
        require(np.allclose(x @ coef, y, rtol=1e-12, atol=1e-12), "target changed")
    return x, y


def old_plans(source):
    path = source / accent_game.PLAN
    require(archive.digest(path.read_bytes()) == accent_game.FROZEN, "changed purchase")
    return {
        (int(x[2]), x[3]): dict(zip(accent_game.COLUMNS, x, strict=True))
        for x in votes.records(path, accent_game.COLUMNS)
        if x[3] in ("clean", "protected")
    }


def estimates(t, goal, source):
    paid, g, pos, answers = few_pairs.draw(t, 8, source=source)

    def package(values):
        direction, w, limited = values
        return recovery.estimate(
            t, paid, g.ids, direction, w, limited, answers, required=8
        )

    before = few_pairs.estimate(g, pos, accent.RULE, refine=accent.refine(g, pos))
    after = support.estimate(g, pos)
    exact = recovery.Estimate(0, (), (), (), (), goal)
    later = package(after)
    return {
        "clean": exact,
        "protected": package(before),
        "unmasked": later,
        "weighted": later,
    }


def predictions(boards, e, tint, w, history, masked):
    """Binary direct forecast and two counts, each out of ten, per method."""
    if w is None:
        return [0] * 5
    primary = pixels.filters(e)[0]

    def test(v):
        return support_pilot.joint(boards, primary, tint, v)[1]

    direct = test(w)

    def both(mask):
        good, errors = history[e, mask]
        return [sum(test(w + err) for err in errors), direct * good]

    all_inputs = both(False)
    return [direct, *(both(True) if masked else all_inputs), *all_inputs]


def jobs(source, shard=None):
    plans = old_plans(source)
    design = teaching.locked(source)
    bank = mode_game.first(source)
    history = support_pilot.calibrate(source)
    for c, e, seed in sparse_game.tasks(shard):
        t, goal = accent.compound(simulate.draw(e, c, seed, n=breadth.STREAM))
        tint = accent.tint(e, seed)[0]
        boards = t.test, bank
        for arm, entry in estimates(t, goal, source).items():
            masked = arm != "unmasked"
            job, meta, drawings = game.lesson(
                design, TAG, c, e, seed, arm, entry, boards
            )
            task, head, scenes, coef = job
            info = dict(zip(game.COLUMNS, meta, strict=True))
            previous = ""
            if arm in ("clean", "protected"):
                original = plans[seed, arm]
                require(
                    all(
                        info[k] == original[k]
                        for k in (*stock.HEAD[:5], *game.COLUMNS[7:-2])
                    ),
                    "changed original example",
                )
                previous = original["selection_sha256"]
            elif arm == "unmasked":
                require(
                    all(
                        info[k] == plans[seed, "protected"][k]
                        for k in accent_game.REVIEW
                        if k != "limited"
                    ),
                    "purchases or grades changed",
                )
                compare = meta.copy()
            else:
                require(
                    meta[4:-2] == compare[4:-2], "different weighting before masking"
                )
            w = entry.weight
            active = (
                "" if w is None else "".join(str(int(v)) for v in support.active(w))
            )
            key = archive.digest(repr((head[5], masked, active)).encode())
            head[5] = meta[5] = key
            trial = Lesson(task.seed, task.gram, task.fields, task.scale, masked)
            forecast = predictions(boards, e, tint, w, history, masked)
            row = [*meta[:-2], active, str(int(masked)), previous, *map(str, forecast)]
            yield (trial, head, scenes, coef), row, drawings


def plan(out, source):
    with (out / PLAN).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for _, row, _ in jobs(source):
            writer.writerow(row)


def checked(source, shard=None):
    return game.compare_plan(
        source / PLAN, FROZEN, COLUMNS, SIZE, shard, jobs(source, shard)
    )


def verify(source):
    errors = []
    design = teaching.locked(source)

    def runner(start, edit, ask, *, seed, rule):
        require(rule == accent.RULE, "different purchase count")
        return support.run(start, edit, ask, seed=seed)

    for (task, head, scenes, coef), row, _ in checked(source):
        if coef is not None:
            demonstrate(task, scenes, coef)
        if row["arm"] == "weighted":
            c, e, seed = head[:3]
            t, _ = accent.compound(simulate.draw(e, c, seed, n=breadth.STREAM))
            errors.append(
                grade_game.verify_one(
                    t,
                    accent.RULE,
                    row,
                    None if coef is None else coef[0],
                    design,
                    runner=runner,
                )
            )
    require(len(errors) == 1000, "missing examples")
    return {"purchases": len(errors), "max_abs": max(errors)}


def fit(out, source, shard):
    from .. import field

    require(all(version(k) == v for k, v in release.STACK.items()), "different game")
    stock.fit_trials(
        out,
        shard,
        TAG,
        (job for job, _, _ in checked(source, shard)),
        fit=partial(field.fit, release=release.VERSION),
        prepare=demonstrate,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "fit", "verify"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == "plan":
        plan(a.out, a.source)
    elif a.stage == "verify":
        study.dump(a.out / "support-callbacks.json", verify(a.source))
    elif a.shard is None:
        p.error("need --shard")
    else:
        fit(a.out, a.source, a.shard)
