"""Teach the original selections using the same adaptive fields as the finalists."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..policy import COUNT
from . import (
    combined,
    few_game,
    mode_game,
    recovery,
    recovery_game,
    simulate,
    stock,
    teaching,
    votes,
)

TAG = "retaught"
ARM_NAMES = combined.ARMS[1:]
PLAN = TAG + "-plan.csv"
COLUMNS = [*recovery_game.COLUMNS, "original_selection"]
SIZE = few_game.N * len(ARM_NAMES) // 2
FROZEN = "8ffb39114acb5653b52b954c943f67385d05c905d3d357d4c3376a6c87dc7eb9"


def ridge(features, changes):
    """One estimated filter from the complete 16 pairs in the original order."""
    x, y = (np.asarray(a, dtype=float) for a in (features, changes))
    require(
        x.shape == (COUNT, pixels.SIDE**2, 13)
        and y.shape == (COUNT, pixels.SIDE**2, 3)
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "need 16 complete neutral features and their RGB changes",
    )
    left = x.transpose(0, 2, 1)
    return np.linalg.solve((left @ x).sum(0) + 0.001 * np.eye(13), (left @ y).sum(0))


def ordered(source, shard=None):
    path = source / combined.PLAN
    require(
        archive.digest(path.read_bytes()) == combined.DIGEST, "changed original panel"
    )
    records = list(votes.records(path, combined.COLUMNS))
    require(len(records) == stock.SHARDS * combined.SIZE, "incomplete panel")
    if shard is not None:
        records = records[shard * combined.SIZE : (shard + 1) * combined.SIZE]
    original = combined.candidates(few_game.tasks(shard))
    for (job, ids, mask), previous in zip(original, records, strict=True):
        t, head, scenes, coef = job
        require(list(map(str, head)) == previous[:6], "different ordered selection")
        if head[3] == "clean":
            continue
        values = list(map(int, previous[8].split()))
        require(
            np.array_equal(ids, values)
            and int(previous[6]) == len(mask) + mask.sum() == 96,
            "different purchases",
        )
        w = pixels.fit(t.gram[scenes], coef) if len(scenes) == COUNT else None
        entry = recovery.estimate(t, mask, ids, ids, w, False, targeted=True)
        require(
            entry.targeted_pairs == int(previous[7]), "different number of judgments"
        )
        yield job, entry, int(previous[-1])


def jobs(source, shard=None):
    recipes = teaching.locked(source)
    photos = mode_game.first(source)
    for (t, head, _, _), entry, fast in ordered(source, shard):
        job, row, images = recovery_game.lesson(
            recipes, TAG, *head[:4], entry, (t.test, photos)
        )
        require(int(row[-2]) == fast and job[1][4] == head[4], "changed ridge result")
        yield job, [*row, head[5]], images


def plan(out, source):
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
    path = source / PLAN
    require(archive.digest(path.read_bytes()) == FROZEN, "changed retaught plan")
    rows = votes.records(path, COLUMNS)
    complete = short = 0
    worst = 0.0
    for (job, entry, _), row in zip(ordered(source), rows, strict=True):
        t, head, scenes, coef = job
        require(
            head[5] == row[-1] and list(map(str, entry.record())) == row[7:17],
            "different filter",
        )
        if entry.weight is None:
            short += 1
            continue
        x, y = stock.training(t, scenes, coef)
        neutral = x[:, :, 1:2]
        w = ridge(x, (neutral + y) - neutral)
        error = float(np.abs(w - entry.weight).max())
        require(error < 1e-9, "different filter with full RGB")
        worst = max(worst, error)
        complete += 1
    return {"verified": complete, "short": short, "max_abs": worst}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "verify", "fit"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == "plan":
        plan(a.out, a.source)
    elif a.stage == "verify":
        study.dump(a.out / "retaught-rgb.json", verify(a.source))
    elif a.shard is not None:
        recovery_game.train(a.out, a.shard, TAG, checked(a.source, a.shard))
    else:
        p.error("fit needs a shard")
