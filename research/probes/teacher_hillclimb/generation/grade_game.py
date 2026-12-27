"""Verify identical paid prefixes, then teach three filters at lower grade budgets."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from . import (
    breadth,
    collect,
    grade_search,
    graded,
    menu,
    mode_game,
    recovery_game,
    simulate,
    stock,
    strength_trial,
    teaching,
    votes,
)

TAG = "graded"
PLAN = TAG + "-plan.csv"
FROZEN = "86cb3cb62ac32c03dbef013724ca8080514cc566f6a0f695de49163de0956fd3"
ARMS = ("few", "none", "coarse")
COLUMNS = recovery_game.COLUMNS
SIZE = len(ARMS) * len(stock.CELLS) * strength_trial.N // stock.SHARDS


def rules(source):
    choices = grade_search.locked(source)
    require(
        replace(choices["few"], each=0) == choices["none"],
        "need a matched no-grade control",
    )
    return {**choices, "coarse": None}


def comparators(source):
    path = source / strength_trial.PLAN
    require(
        archive.digest(path.read_bytes()) == strength_trial.FROZEN,
        "changed price comparison",
    )
    return {
        int(row[2]): dict(zip(strength_trial.COLUMNS, row, strict=True))
        for row in votes.records(path, strength_trial.COLUMNS)
        if row[3] == "paid"
    }


def jobs(source, shard=None):
    photos = mode_game.first(source)
    design = teaching.locked(source)
    before = comparators(source)
    choices = rules(source)
    for c, e, seed in strength_trial.tasks(shard):
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        previous = before[seed]
        values = grade_search.estimates(t, [choices[a] for a in ARMS])
        chosen = None
        for a, item in zip(ARMS, values, strict=True):
            if a == "few":
                chosen = item.selected
            if a == "none":
                require(chosen == item.selected, "targeted grades affected the sixteen")
            job, meta, drawings = recovery_game.lesson(
                design, TAG, c, e, seed, a, item, (t.test, photos)
            )
            row = dict(zip(COLUMNS, meta, strict=True))
            require(
                all(
                    row[k] == previous[k]
                    for k in (
                        "seed",
                        "condition",
                        "effect",
                        "teachers",
                        "starts",
                        "renders",
                        "paid",
                    )
                )
                and len(row["votes"]) <= (4 if a == "few" else 0),
                "different purchase prefix or excessive targeted checks",
            )
            yield job, meta, drawings


def plan(out, source):
    require(
        grade_search.develop(source) == archive.read(source / grade_search.FILE),
        "different development winners",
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


def verify_one(t, rule, receipt, w, design, *, stop_order=None, floor=24, runner=None):
    """Reveal grades only on demand, with full pixels in place of stored products."""
    inputs = []
    orders = []
    queries = []

    def start(i):
        require(i == len(inputs), "skipped a start")
        x = pixels.drawing(0, t.menu.frame[i], t.indices[i])[1]
        inputs.append(x)
        return collect.Neutral(t.menu.frame[i], t.menu.off[i], -1, x)

    def edit(i, k):
        require(
            i < len(inputs) and (i, k) not in orders, "duplicate or invalid request"
        )
        orders.append((i, k))
        if not t.menu.valid[i, k]:
            return None
        return collect.Edit(
            t.menu.on[i, k],
            -1,
            t.menu.quality[i, k],
            t.menu.matched[i, k],
            inputs[i] @ t.coef[i, k],
        )

    def ask(i, k):
        require(
            (i, k) in orders and (i, k) not in queries and t.menu.valid[i, k],
            "invalid inspection",
        )
        queries.append((i, k))
        return int(2 * t.menu.review[i, k])

    def ids(rows):
        return " ".join(str(i * menu.ACTIONS + k) for i, k in rows)

    if runner is None:
        actual = graded.run(
            start, edit, ask, seed=t.seed, rule=rule, stop_order=stop_order, floor=floor
        )
    else:
        actual = runner(start, edit, ask, seed=t.seed, rule=rule)
    group = actual.collection
    all_grades = int(receipt["targeted_pairs"])
    if all_grades:
        matching = (
            len(queries) == all_grades
            and set(queries) == set(group.eligible)
            and all(v == int(2 * t.menu.review[k]) for k, v in actual.answers)
        )
    else:
        matching = (
            ids(queries) == receipt["inspections"]
            and "".join(str(v) for _, v in actual.answers) == receipt["votes"]
        )
    require(
        group.starts == len(inputs) == int(receipt["starts"])
        and group.renders == int(receipt["renders"])
        and group.bought == tuple(orders)
        and ids(sorted(orders)) == receipt["paid"]
        and ids(group.chosen) == receipt["selected"]
        and ids(group.direction) == receipt["direction"]
        and int(group.limited) == int(receipt["limited"])
        and queries == [key for key, _ in actual.answers]
        and matching,
        "callback purchase, selection or grading mismatch",
    )
    if w is None:
        require(group.common is None, "incomplete collection was used")
        return 0.0
    fields, scale = design.schedule(group.common, False)
    delta = float(np.max(np.abs(w - group.common)))
    require(
        delta < 1e-9
        and " ".join(map(str, fields)) == receipt["fields"]
        and abs(scale - float(receipt["scale"])) < 1e-9,
        "different demonstrations from live collection",
    )
    return delta


def verify(source):
    choices = rules(source)
    design = teaching.locked(source)
    errors = []
    for (task, head, _, w), row, _ in checked(source):
        c, e, seed, a = head[:4]
        require(seed == task.seed, "changed training seed")
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        errors.append(
            verify_one(t, choices[a], row, None if w is None else w[0], design)
        )
    return {"attempts": len(errors), "max_abs": max(errors)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "fit", "verify"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.stage == "plan":
        plan(a.out, a.source)
    elif a.stage == "verify":
        study.dump(a.out / (TAG + "-callbacks.json"), verify(a.source))
    elif a.shard is None:
        p.error("need --shard")
    else:
        recovery_game.train(a.out, a.shard, TAG, checked(a.source, a.shard))
