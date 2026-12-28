"""Forecast paid edits with two clean teaching examples and a direct check."""

import argparse
import csv
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .. import pixels, study
from ..archive import require
from ..policy import COUNT
from . import (
    breadth,
    changed,
    few_game,
    few_pairs,
    mode_game,
    recovery,
    recovery_game,
    release,
    retaught,
    simulate,
    sparse_game,
    staged_game,
    stock,
    teaching,
    units,
)

TAG = "product"
PLAN = TAG + "-plan.csv"
STRESS = TAG + "-stress.csv"
FROZEN = "741eeef21564567c263d2246b6e211f42b78a6615f6cb4e89ea2e15501e27300"
SECOND = "f537cf74bae5dc4c5cda88cb1a59d2f32fee83c4b95bb62bed77b2d05aaf1b07"
ARMS = ("eight", "ungraded")
PREFIX = "fixed_"
SIZE = len(ARMS) * few_game.N // 2
COLUMNS = [
    *sparse_game.COLUMNS,
    "clean",
    "product",
    "adaptive_clean",
    "adaptive_product",
    "adaptive_pilot",
    "adaptive_selection",
]
STRESS_COLUMNS = [*stock.HEAD, "direct", "pilot", "clean", "product"]


def calibrate(source, effects=pixels.EFFECTS):
    """Rerun the two seeds per requested edit and teaching method."""
    from .. import field

    require(all(version(k) == v for k, v in release.STACK.items()), "wrong release")
    design = teaching.locked(source)
    report = []
    for effect in effects:
        w = units.goal(effect)
        for fixed in (True, False):
            ids, scale = design.schedule(w, fixed)
            x = teaching.inputs(ids)
            for seed, error in zip(
                units.SEEDS, design.errors(effect, fixed), strict=True
            ):
                result = field.fit(
                    x * scale,
                    (x @ w) * scale,
                    seed=seed,
                    release=release.VERSION,
                    **stock.field_control.locked(),
                )
                require(np.array_equal(result - w, error), "changed calibration")
                report.append(
                    {"effect": effect, "fixed": fixed, "seed": seed, "identical": True}
                )
                print(effect, fixed, seed, flush=True)
    return report


def clean_hits(design, boards, effect, fixed):
    """The reference fit is never used to build or choose a purchased filter."""
    errors = design.errors(effect, fixed)
    require(len(errors) == 2, "need the two fixed calibration seeds")
    return sum(
        recovery.score(boards, effect, units.goal(effect) + err)[2] for err in errors
    )


def forecast(info, clean):
    """Return two counts out of two. A short purchase predicts zero for both."""
    direct = int(info["direct"])
    require(clean in (0, 1, 2) and direct in (0, 1), "invalid forecast")
    if int(info["teachers"]) != COUNT:
        require(not direct and int(info["pilot"]) == 0, "success on a short purchase")
        return ["0", "0"]
    return [str(clean), str(direct * clean)]


def jobs(source, shard=None):
    original = staged_game.earlier(source)
    rules = sparse_game.policies(source)
    design = teaching.locked(source)
    photos = mode_game.first(source)
    for c, e, seed in sparse_game.tasks(shard):
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        boards = (t.test, photos)
        reference = [clean_hits(design, boards, e, fixed) for fixed in (True, False)]
        previous = None
        for arm in ARMS:
            rule, kwargs = rules[arm]
            item = few_pairs.simulate_choice(t, rule, source=source, **kwargs)
            args = (boards, item, rule.count, rule.multiplier)
            # Rebuild both versions from a single purchased estimate.
            _, prior, _ = sparse_game.lesson(
                design, sparse_game.TAG, c, e, seed, arm, *args
            )
            trial = sparse_game.lesson(design, TAG, c, e, seed, PREFIX + arm, *args)
            job, meta, drawings = trial
            reuse = ""
            if (
                arm == "ungraded"
                and item.weight is not None
                and changed.identical(previous, trial)
            ):
                reuse = "eight"
            old = original[seed, arm]
            require(
                [*prior, reuse] == list(old.values()) and job[0].scale == 1,
                "changed purchase or demonstration",
            )
            fixed = dict(
                zip(
                    sparse_game.COLUMNS,
                    [*meta, PREFIX + reuse if reuse else ""],
                    strict=True,
                )
            )
            require(
                all(
                    old[k] == fixed[k]
                    for k in ("teachers", "direct", "targets_sha256", "multiplier")
                ),
                "different teaching input",
            )
            yield (
                job,
                [
                    *fixed.values(),
                    *forecast(fixed, reference[0]),
                    *forecast(old, reference[1]),
                    old["pilot"],
                    old["selection_sha256"],
                ],
                drawings,
            )
            previous = trial


def stress(source):
    design = teaching.locked(source)
    photos = mode_game.first(source)
    for (_, head, _, _), info, drawings in retaught.checked(source):
        clean = clean_hits(design, (drawings, photos), head[1], False)
        yield [*map(str, head), info["direct"], info["pilot"], *forecast(info, clean)]


def plan(out, source, secondary=False):
    rows = stress(source) if secondary else (row for _, row, _ in jobs(source))
    with (out / (STRESS if secondary else PLAN)).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(STRESS_COLUMNS if secondary else COLUMNS)
        writer.writerows(rows)


def checked(source, shard=None):
    return recovery_game.compare_plan(
        source / PLAN, FROZEN, COLUMNS, SIZE, shard, jobs(source, shard)
    )


def fit(out, source, shard):
    from .. import field

    require(all(version(k) == v for k, v in release.STACK.items()), "wrong release")
    trainer = sparse_game.Training(partial(field.fit, release=release.VERSION), PREFIX)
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
    p.add_argument("stage", choices=("plan", "stress", "fit", "calibrate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.stage in ("plan", "stress"):
        plan(a.out, a.source, a.stage == "stress")
    elif a.stage == "calibrate":
        study.dump(a.out / "product-calibration.json", calibrate(a.source))
    elif a.shard is None:
        p.error("need --shard")
    else:
        fit(a.out, a.source, a.shard)
