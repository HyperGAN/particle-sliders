"""Vary only the persistence of the hidden ranking of the six prompt strategies."""

import argparse
import csv
from dataclasses import asdict, dataclass, replace
from functools import cache, lru_cache
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..policy import COUNT
from ..summarize import paired
from ..toy import works
from . import menu

DATA = Path(__file__).with_name("results")
CONDITIONS = {
    "scarce": (0.50, True, False),
    "unmasked": (0.75, False, False),
    "weak": (0.25, True, False),
    "null": (0.0, True, False),
    "reversal": (0.75, True, True),
}
DEV = 48
N = 128
ROWS = 24
ARMS = ("clean", "fixed", "balanced", "sham", "adaptive")
METRICS = ("teachers", "raw", "passing", "calibrated", "cal_passing", "passing_pairs")
GRID = {
    "reward": ("gain", "mixed", "grade", "clear"),
    "pilot": (2, 4, 6, 8, 12),
    "bonus": (0.0, 0.25, 0.5, 1.0, 2.0),
    "decay": (1.0, 0.75, 0.5, 0.25),
    "batch": (2, 4, 6),
}


@cache
def flags():
    """Historical availability only. No visual labels or private material."""
    rows = archive.load()
    require([r["option"] for r in rows] == [1, 2, 3] * 234, "incomplete triples")
    return np.array([r["valid"] for r in rows], dtype=bool).reshape(-1, 3)


@dataclass(frozen=True)
class Task:
    seed: int
    effect: str
    menu: menu.Menu
    gram: np.ndarray
    indices: np.ndarray
    coef: np.ndarray
    calibration: np.ndarray
    test: np.ndarray


def draw(effect, condition, seed, n=ROWS):
    require(n % 4 == 0 and 16 <= n <= 96, "need complete training blocks")
    probability, scarce, reverse = CONDITIONS[condition]
    rng = np.random.default_rng(seed)

    def panel(split, size):
        indices = np.hstack([rng.choice(96, size, replace=False) for _ in range(4)])
        return pixels.bank(split, np.repeat(np.arange(4), size), indices)[0]

    cal, test = panel(1, 6), panel(2, 16)
    frame = np.hstack([rng.permutation(4) for _ in range(n // 4)])
    indices = rng.choice(96, n, replace=False)
    gram, zones = pixels.bank(0, frame, indices)
    siblings = [pixels.proposals(rng, effect, zones) for _ in range(2)]
    coef = np.concatenate([a for a, _, _ in siblings], axis=1)
    off = siblings[0][1][0]
    on, quality, match = (np.hstack([b[k] for _, b, _ in siblings]) for k in (1, 2, 3))
    valid = (on > off[:, None]) & (quality >= 0.5)
    checks = np.hstack([c for _, _, c in siblings])

    if scarce:
        failed = rng.random(n) < 0.5
        copied = flags()[rng.integers(len(flags()), size=n)]
        masks = np.hstack([rng.permuted(copied, axis=1) for _ in range(2)])
        valid[failed] &= masks[failed]

    goal = pixels.filters(effect)[0]
    err = coef - goal
    sq_error = (err * (gram[:, None] @ err)).sum(axis=(2, 3))
    # Within a scene this has the same ordering as relative mean squared
    # pixel error. Use truth only to construct the latent treatment mapping.
    ranking = sq_error.argsort(axis=1)
    if reverse:
        ranking[12:] = ranking[12:, ::-1]
    order = rng.random(on.shape).argsort(axis=1)
    stable = rng.random(n) < probability
    order[stable] = ranking[stable][:, rng.permutation(menu.ACTIONS)]
    rows = np.arange(n)[:, None]
    table = menu.Menu(
        frame, off, *(x[rows, order] for x in (on, quality, match, valid, checks))
    )
    return Task(seed, effect, table, gram, indices, coef[rows, order], cal, test)


def tasks(dev):
    for i, condition in enumerate(CONDITIONS):
        if dev and i > 1:
            break
        for j, effect in enumerate(pixels.EFFECTS):
            start = (620000 if dev else 630000) + 1000 * (2 * i + j)
            for k in range(DEV if dev else N):
                yield condition, effect, start + k


def teachers(task, ids):
    goal = pixels.filters(task.effect)[0]
    if ids is None:
        return np.arange(COUNT), np.broadcast_to(goal, (COUNT, *goal.shape))
    scenes = ids // menu.ACTIONS
    require(
        len(set(scenes)) == len(ids) <= COUNT and task.menu.valid.ravel()[ids].all(),
        "invalid fit",
    )
    return scenes, task.coef.reshape(-1, *goal.shape)[ids]


def evaluate(task, scenes, coef, weight=None, *, dev=False):
    goal = pixels.filters(task.effect)[0]
    exact = int(pixels.passing(*pixels.readings(task.gram[scenes], coef, goal)).sum())
    if len(scenes) < COUNT:
        return (0, 0) if dev else (len(scenes), 0, 0, 0, 0, exact)
    if weight is None:
        weight = pixels.fit(task.gram[scenes], coef)
    ok = pixels.passing(*pixels.readings(task.test, weight, goal))
    raw = (int(works(ok)), int(ok.sum()))
    if dev:
        return raw
    calibrated = pixels.score(task.calibration, task.test, weight, goal)
    return (COUNT, *raw, *calibrated[:2], exact)


def develop():
    rule = study.locked()[1]
    samples = [draw(effect, c, seed) for c, effect, seed in tasks(True)]
    trace = []

    @lru_cache(None)
    def score(plan):
        passes = scenes = 0
        for task in samples:
            ids = menu.collect(task.menu, plan, rule, task.seed)[0]
            a, b = evaluate(task, *teachers(task, ids), dev=True)
            passes += a
            scenes += b
        trace.append({"plan": asdict(plan), "working": passes, "passing": scenes})
        return passes, scenes

    path = [menu.Plan()]
    while True:
        plan = path[-1]
        options = [
            replace(plan, **{key: value})
            for key, values in GRID.items()
            for value in values
        ]
        winner = max([plan, *options], key=score)
        if winner == plan:
            return {
                "requests": len(samples),
                "plan": asdict(plan),
                "steps": [asdict(k) for k in path],
                "trace": trace,
            }
        path.append(winner)


def locked():
    return menu.Plan(**archive.read(DATA / "feedback.json")["plan"])


def collect(task, plan, rule):
    result = {"clean": None}
    for arm in ARMS[1:]:
        setting = {"fixed": menu.SUFFIX, "balanced": "balanced"}.get(arm, plan)
        result[arm] = menu.collect(
            task.menu, setting, rule, task.seed, sham=arm == "sham"
        )[0]
    return result


def summarize(rows, *, arms=ARMS, expected=None, subsets=None, reference="balanced"):
    if expected is None:
        expected = tasks(False)
    if subsets is None:
        subsets = {"primary": slice(6), "null": slice(6, 8), "reversal": slice(8, 10)}
    cells = [(c, e) for c in CONDITIONS for e in pixels.EFFECTS]
    require(
        [(r["condition"], r["effect"], int(r["seed"]), r["arm"]) for r in rows]
        == [(*t, arm) for t in expected for arm in arms],
        "missing, duplicate or unordered trial",
    )
    data = {
        a: {
            k: np.array([int(r[k]) for r in rows if r["arm"] == a]).reshape(
                len(cells), N
            )
            for k in METRICS
        }
        for a in arms
    }
    for arm in data.values():
        incomplete = arm["teachers"] < COUNT
        for field in ("raw", "calibrated"):
            require(
                np.isin(arm[field], [0, 1]).all() and not arm[field][incomplete].any(),
                "invalid or unearned pass",
            )
    panel = {
        f"{c}/{e}": {
            a: {
                **{k: int(v[i].sum()) for k, v in measures.items()},
                "incomplete": int((measures["teachers"][i] < COUNT).sum()),
            }
            for a, measures in data.items()
        }
        for i, (c, e) in enumerate(cells)
    }

    def difference(other, field):
        return data[arms[-1]][field] - data[other][field]

    tests = {}
    for subset, indices in subsets.items():
        tests[subset] = {
            field: {arm: paired(difference(arm, field)[indices]) for arm in arms[1:-1]}
            for field in ("raw", "calibrated")
        }
    diff = difference(reference, "raw")[subsets["primary"]]
    gate = (
        data["clean"]["raw"].mean(axis=1).min() >= 0.95
        and diff.mean() >= 0.05
        and tests["primary"]["raw"][reference]["interval_pp"][0] > 0
        and diff.mean(axis=1).min() >= -0.05
    )
    return {"gate": bool(gate), "per_cell": N, "cells": panel, "tests": tests}


def confirm(out):
    rule = study.locked()[1]
    plan = locked()
    rows = []
    columns = ["condition", "effect", "seed", "arm", *METRICS]
    for c, effect, seed in tasks(False):
        t = draw(effect, c, seed)
        for name, ids in collect(t, plan, rule).items():
            record = [c, effect, seed, name, *evaluate(t, *teachers(t, ids))]
            rows.append(dict(zip(columns, record, strict=True)))
    with (out / "feedback-test.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    study.dump(out / "feedback-test.json", summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["dev", "test"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "dev":
        study.dump(args.out / "feedback.json", develop())
    else:
        confirm(args.out)
