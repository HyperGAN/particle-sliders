"""Keep the 128-step training horizon. Predict from just the first updates."""

import argparse
import csv
from importlib.metadata import version
from itertools import islice
from pathlib import Path

import numpy as np

from .. import archive, field_control, study
from ..archive import require
from ..policy import COUNT
from . import minimum_game as base
from . import mode_game, recovery_game, release, simulate, stock, teaching, votes

EARLY = (8, 16, 32)
HORIZON = 128
OLD = "prefix-dev"
NEW = "prefix"
LOCK = "prefix-choice.json"
DIGEST = "eef6f430907461f84e0ca038715e6675c8d5d27e87859c56d09a6473b201d48b"
COLUMNS = [*stock.HEAD, "step"]
WEIGHTS = [*stock.WEIGHTS, "step"]
SHARDS = {OLD: 4, NEW: stock.SHARDS}
ROWS = {OLD: 144, NEW: 72}


def choice(source):
    path = source / LOCK
    require(archive.digest(path.read_bytes()) == DIGEST, "different prefix choice")
    record = archive.read(path)
    require(record["step"] in EARLY, "unexpected step")
    return record


def steps(tag, source):
    return (*EARLY, HORIZON) if tag == OLD else (choice(source)["step"],)


def schedule(tag, source):
    """One line per snapshot. Use only the frozen input schedules."""
    path = source / (base.SAMPLE if tag == OLD else base.PLAN)
    digest = base.SAMPLE_SHA if tag == OLD else base.FROZEN
    require(archive.digest(path.read_bytes()) == digest, "different inputs")
    positions = steps(tag, source)
    for row in votes.records(path, stock.WEIGHTS if tag == OLD else base.COLUMNS):
        if row[3] == "clean":
            continue
        require(row[3] in (*base.PAID, "later") and int(row[4]) == COUNT, "bad request")
        for step in positions:
            yield [*row[: len(stock.HEAD)], str(step)]


def plan(tag, out, source):
    rows = list(schedule(tag, source))
    require(len(rows) == SHARDS[tag] * ROWS[tag], "partial prefix plan")
    with (out / f"{tag}-plan.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        w.writerows(rows)


def tasks(tag, source, shard=None):
    if tag == OLD:
        rows = base.old_jobs(source, teaching.locked(source), mode_game.first(source))
        if shard is None:
            yield from rows
        else:
            length = ROWS[tag] // (len(EARLY) + 1)
            yield from islice(rows, shard * length, (shard + 1) * length)
    else:
        for job, _, g in base.checked(source, shard):
            if job[1][3] != "clean":
                yield job, g


def fit(tag, out, source, shard):
    from .. import field

    require(0 <= shard < SHARDS[tag], "unknown shard")
    require(all(version(k) == v for k, v in release.STACK.items()), "wrong game")
    config = field_control.locked()
    require(config["steps"] == HORIZON, "changed horizon")
    positions = steps(tag, source)
    n = ROWS[tag]
    expected = list(schedule(tag, source))[shard * n : (shard + 1) * n]
    with (out / f"{tag}-{shard}.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(WEIGHTS)
        j = 0
        for (t, head, ids, w), _ in tasks(tag, source, shard):
            require(len(ids) == COUNT and head[2] == t.seed, "missing fit")
            path = field.trajectory(
                *recovery_game.demonstration(t, ids, w),
                positions,
                seed=t.seed,
                release=release.VERSION,
                **config,
            )
            for step, matrix in path.items():
                require(
                    np.isfinite(matrix).all()
                    and matrix.shape == (13, 3)
                    and expected[j] == list(map(str, [*head, step])),
                    "unexpected checkpoint",
                )
                writer.writerow([*head, *matrix.ravel().tolist(), step])
                j += 1
            f.flush()
    require(j == len(expected) == n, "short trajectory export")


def read(path):
    yield from votes.records(path, WEIGHTS)


def collect(tag, out, source, parts=None):
    files = (
        [source / f"{tag}-weights.csv"]
        if parts is None
        else [parts / f"{tag}-{i}.csv" for i in range(SHARDS[tag])]
    )
    row = (x for f in files for x in read(f))
    expected = list(schedule(tag, source))
    require(len(expected) == SHARDS[tag] * ROWS[tag], "partial schedule")
    records = []
    for reference, actual in zip(expected, row, strict=True):
        head = len(stock.HEAD)
        require(
            actual[:head] + actual[-1:] == reference
            and len(actual) == len(WEIGHTS)
            and np.isfinite(np.asarray(actual[head:-1], float)).all(),
            "incorrect checkpoint export",
        )
        records.append(actual)
    if tag == OLD:
        earlier = list(votes.records(source / base.SAMPLE, stock.WEIGHTS))
        full = [row[:-1] for row in records if int(row[-1]) == HORIZON]
        require(earlier == full, "trajectory did not reproduce history")
    with (out / f"{tag}-weights.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(WEIGHTS)
        writer.writerows(records)
    return iter(records)


def trials(tag, out, source, parts=None):
    rows = collect(tag, out, source, parts)
    positions = steps(tag, source)
    for job, g in tasks(tag, source):
        _, head, _, _ = job
        snapshots = {}
        for step in positions:
            row = next(rows)
            require(
                row[: len(head)] == list(map(str, head)) and int(row[-1]) == step,
                "different request or training step",
            )
            snapshots[step] = np.asarray(row[len(head) : -1], float).reshape(13, 3)
        yield job, g, snapshots
    require(next(rows, None) is None, "extra snapshots")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "fit", "choose", "predict"))
    p.add_argument("tag", choices=(OLD, NEW))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int)
    p.add_argument("--parts", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == "plan":
        plan(a.tag, a.out, a.source)
    elif a.stage == "fit":
        if a.shard is None:
            p.error("need --shard")
        fit(a.tag, a.out, a.source, a.shard)
    else:
        from . import prefix_search

        if a.stage == "choose" and a.tag == OLD:
            study.dump(a.out / LOCK, prefix_search.develop(a.out, a.source, a.parts))
        elif a.stage == "predict" and a.tag == NEW:
            prefix_search.predict(a.out, a.source, a.parts)
        else:
            p.error("choose on prefix-dev and predict on prefix")
