"""Paired, fixed-budget fallback trials on fresh synthetic image requests."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..policy import COUNT
from ..summarize import SCENES, paired
from . import agreement, breadth, menu, rescue, retry
from . import simulate as s

N = 256
CELLS = [(c, e) for c in ("scarce", "strong") for e in pixels.EFFECTS]
PLANS = ("balanced", "agreement")
KEYS = ("condition", "effect", "seed", "baseline")
HEAD = (
    *KEYS,
    "starts",
    "renders",
    "same_paid",
    "same_order",
    *(f"{arm}_{k}" for arm in ("before", "after") for k in s.METRICS),
)


def tasks():
    for i, (condition, effect) in enumerate(CELLS):
        for j in range(N):
            yield condition, effect, 790000 + 1000 * i + j


def stronger(t):
    """Restrict only the three scheduled actions on the first 32 starts."""
    rng = np.random.default_rng([t.seed, 790])
    flags = s.flags()
    sampled = flags[rng.integers(len(flags), size=32)]
    actions = retry.schedule(32, t.seed)[:, :3]
    valid = t.menu.valid.copy()
    valid[np.arange(32)[:, None], actions] &= rng.permuted(sampled, axis=1)
    return replace(t, menu=replace(t.menu, valid=valid))


def original(t, baseline, rule):
    """Use the original collector independently of the reservation logic."""
    if baseline == "balanced":
        table = breadth.prefix(t.menu, 24)
        ids, actions = menu.collect(table, "balanced", rule, t.seed)
        mask = np.zeros_like(table.valid)
        mask[np.arange(24)[:, None], actions] = True
    else:
        require(baseline == "agreement", "unknown plan")
        pairs = agreement.prepare(t, breadth.locked(), rule)
        ids = pairs.pick(agreement.ranks()[1])
        mask = np.zeros_like(t.menu.valid[:32])
        mask.flat[pairs.keys[pairs.keys >= 0]] = True
    return ids, mask


def check(t, ids, paid):
    """Every distinct valid paid scene can fill one slot, up to the cap."""
    n = len(paid)
    require(
        paid.shape == (n, menu.ACTIONS)
        and paid.dtype == bool
        and 24 <= n <= 32
        and paid.any(1).all()
        and n + paid.sum() == breadth.RENDERS,
        "wrong render budget",
    )
    valid = paid & t.menu.valid[:n]
    require(
        len(ids) == min(COUNT, int(valid.any(1).sum()))
        and (ids >= 0).all()
        and (ids < paid.size).all()
        and valid.ravel()[ids].all()
        and len(set(ids // menu.ACTIONS)) == len(ids),
        "unpaid, missing or duplicated teacher",
    )


def trial(t, condition, baseline, rule):
    old, scheduled = original(t, baseline, rule)
    ids, paid = rescue.select(t, baseline)
    check(t, old, scheduled)
    check(t, ids, paid)
    same_paid = np.array_equal(scheduled, paid)
    same_order = np.array_equal(old, ids)
    require(
        len(old) < COUNT or (same_paid and same_order),
        "fallback changed a complete request",
    )
    before = s.evaluate(t, *s.teachers(t, old))
    after = before if same_order else s.evaluate(t, *s.teachers(t, ids))
    row = (
        condition,
        t.effect,
        t.seed,
        baseline,
        len(paid),
        len(paid) + int(paid.sum()),
        int(same_paid),
        int(same_order),
        *before,
        *after,
    )
    return dict(zip(HEAD, row, strict=True))


def rows():
    rule = study.locked()[1]
    for condition, effect, seed in tasks():
        t = s.draw(effect, "scarce", seed, n=breadth.STREAM)
        if condition == "strong":
            t = stronger(t)
        for baseline in PLANS:
            yield trial(t, condition, baseline, rule)


def describe(data):
    full = data["before_teachers"] == COUNT
    complete = data["after_teachers"] == COUNT
    recovered = ~full & complete

    def totals(arm):
        fills = data[f"{arm}_teachers"]
        return {
            "complete": int((fills == COUNT).sum()),
            "mean_fill": float(fills.mean()),
            **{k: int(data[f"{arm}_{k}"].sum()) for k in s.METRICS},
        }

    return {
        "requests": full.size,
        "before": totals("before"),
        "after": totals("after"),
        "unexpected_changes": int(
            (full & ((data["same_paid"] == 0) | (data["same_order"] == 0))).sum()
        ),
        "rescued": int(recovered.sum()),
        "rescued_raw_pass": int(data["after_raw"][recovered].sum()),
        "rescued_raw_fail": int((data["after_raw"][recovered] == 0).sum()),
        "still_incomplete": int((~complete).sum()),
        "paired": {
            k: paired(data[f"after_{k}"] - data[f"before_{k}"])
            for k in ("raw", "calibrated")
        },
    }


def summarize(records):
    require(
        [(r["condition"], r["effect"], int(r["seed"]), r["baseline"]) for r in records]
        == [(*task, plan) for task in tasks() for plan in PLANS],
        "missing, duplicate or unordered request",
    )
    result = {}
    for plan in PLANS:
        group = [r for r in records if r["baseline"] == plan]
        data = {
            k: np.array([int(r[k]) for r in group]).reshape(len(CELLS), N)
            for k in HEAD[len(KEYS) :]
        }
        require(
            (data["renders"] == breadth.RENDERS).all()
            and np.isin(
                data["starts"], range(24 if plan == "balanced" else 32, 33)
            ).all()
            and np.isin(data["same_paid"], [0, 1]).all()
            and np.isin(data["same_order"], [0, 1]).all(),
            "invalid purchase record",
        )
        full = data["before_teachers"] == COUNT
        require(
            (data["same_paid"][full] & data["same_order"][full]).all()
            and (data["after_teachers"] >= data["before_teachers"]).all(),
            "changed a complete request or lost coverage",
        )
        same = data["same_order"] == 1
        for k in s.METRICS:
            require(
                (data[f"before_{k}"][same] == data[f"after_{k}"][same]).all(),
                "same teachers produced a different result",
            )
        for arm in ("before", "after"):
            size = data[f"{arm}_teachers"]
            good = data[f"{arm}_passing_pairs"]
            require(
                ((0 <= good) & (good <= size) & (size <= COUNT)).all(),
                "invalid teacher counts",
            )
            for key, hits in (("raw", "passing"), ("calibrated", "cal_passing")):
                ok, scenes = data[f"{arm}_{key}"], data[f"{arm}_{hits}"]
                require(
                    np.isin(ok, [0, 1]).all()
                    and ((0 <= scenes) & (scenes <= SCENES)).all()
                    and not (ok + scenes)[size < COUNT].any(),
                    "invalid or unearned pass",
                )
        result[plan] = {
            "overall": describe(data),
            "cells": {
                f"{c}/{e}": describe({k: v[i : i + 1] for k, v in data.items()})
                for i, (c, e) in enumerate(CELLS)
            },
        }
    return result


def replay(out):
    with (out / "rescue-toy.csv").open() as f:
        reader = csv.DictReader(f)
        require(tuple(reader.fieldnames) == HEAD, "wrong columns")
        return summarize(list(reader))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("test", "replay"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    path = args.out / "rescue-toy.json"
    if args.stage == "test":
        args.out.mkdir(exist_ok=True, parents=True)
        with (args.out / "rescue-toy.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=HEAD, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows())
        study.dump(path, replay(args.out))
    else:
        require(replay(args.out) == archive.read(path), "summary mismatch")
        print("Verified", path.name)
