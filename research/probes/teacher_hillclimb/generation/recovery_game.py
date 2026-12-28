"""Lock the training inputs and two-seed forecasts before the new game fits."""

import argparse
import csv
from dataclasses import dataclass
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .. import archive
from ..archive import require
from ..policy import COUNT
from . import (
    mode_game,
    region_game,
    relative,
    release,
    simulate,
    stock,
    teaching,
    votes,
)
from . import recovery as r

PLAN = r.TAG + "-plan.csv"
FROZEN = "90286b234fd6ae6c266d1ca2e8a9d9a7c288d070e377a039345661ee30af1984"
COLUMNS = [
    *stock.HEAD,
    "panel",
    "starts",
    "renders",
    "paid",
    "selected",
    "direction",
    "inspections",
    "votes",
    "limited",
    "targeted_pairs",
    "targets_sha256",
    "fields",
    "scale",
    "direct",
    "pilot",
]


@dataclass(frozen=True)
class Lesson:
    seed: int
    gram: np.ndarray
    fields: tuple
    scale: float


def demonstration(task, scenes, coef):
    require(
        np.array_equal(scenes, np.arange(COUNT)) and np.all(coef == coef[0]),
        "expected a single supplied filter",
    )
    x = teaching.inputs(task.fields)
    require(
        np.allclose(
            task.gram, (x.transpose(0, 2, 1) @ x) * task.scale**2, rtol=1e-12, atol=1e-9
        ),
        "changed presentation",
    )
    return x * task.scale, (x @ coef) * task.scale


def predict(boards, e, w, errors):
    if w is None:
        return [0, 0]
    direct = r.score(boards, e, w)[2]
    simulated = sum(r.score(boards, e, w + err)[2] for err in errors)
    return [direct, simulated]


def lesson(methods, tag, c, e, seed, arm, entry, boards):
    """Plan one game from an estimate. Both predictors see only the earlier banks."""
    w = entry.weight
    n = COUNT if w is not None else len(entry.selected)
    old = arm.startswith("fixed_")
    info = entry.record()
    ids = ()
    scale = 1.0
    gram = np.empty((0, 13, 13))
    coef = None
    if w is not None:
        ids, scale = methods.schedule(w, old)
        gram = methods.gram(ids) * scale**2
        coef = np.broadcast_to(w, (COUNT, *w.shape))
    key = archive.digest(repr((tag, seed, info, ids, scale)).encode())
    head = [c, e, seed, arm, n, key]
    task = Lesson(seed, gram, ids, scale)
    prediction = predict(boards, e, w, methods.errors(e, old))
    meta = [*head, tag, *info, region_game.encode(ids), scale, *prediction]
    return (task, head, np.arange(n), coef), list(map(str, meta)), boards[0]


def jobs(source, shard=None):
    # The fresh photos are deliberately unavailable to these predictions.
    photos = mode_game.first(source)
    methods = teaching.locked(source)
    for tag, c, e, seed in r.tasks(shard):
        g, options = r.collect(source, tag, c, e, seed)
        for arm in r.ARMS[tag]:
            yield lesson(methods, tag, c, e, seed, arm, options[arm], (g, photos))


def plan(out, source):
    # Rebuild the choice, then independently require all four additional seeds.
    choice = relative.design(source)
    require(choice == archive.read(source / relative.LOCK), "changed rule")
    validation = relative.summarize(
        source,
        *relative.winner(source),
        archive.read(source / relative.CHECK),
        relative.EXTRA,
    )
    require(
        validation == archive.read(source / "relative-validation.json"),
        "incorrect preflight",
    )
    with (out / PLAN).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for _, meta, _ in jobs(source):
            writer.writerow(meta)


def compare_plan(path, digest, columns, shard_size, shard, trials):
    require(archive.digest(path.read_bytes()) == digest, "different recovery plan")
    rows = list(votes.records(path, columns))
    require(len(rows) == shard_size * stock.SHARDS, "partial plan")
    if shard is not None:
        rows = rows[shard * shard_size : (shard + 1) * shard_size]
    for (job, meta, drawings), row in zip(trials, rows, strict=True):
        require(row == meta, "different training inputs or prediction")
        yield job, dict(zip(columns, row, strict=True)), drawings


def checked(source, shard=None):
    return compare_plan(
        source / PLAN, FROZEN, COLUMNS, r.SHARD_SIZE, shard, jobs(source, shard)
    )


def train(out, shard, tag, trials):
    from .. import field

    require(all(version(k) == v for k, v in release.STACK.items()), "wrong release")
    stock.fit_trials(
        out,
        shard,
        tag,
        (job for job, _, _ in trials),
        fit=partial(field.fit, release=release.VERSION),
        prepare=demonstration,
    )


def fit(out, source, shard):
    train(out, shard, r.TAG, checked(source, shard))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "fit"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "plan":
        plan(args.out, args.source)
    elif args.shard is None:
        p.error("need --shard")
    else:
        fit(args.out, args.source, args.shard)
