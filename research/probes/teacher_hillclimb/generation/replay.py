"""Bounded replay on the earlier five collections. No choice is tuned here."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import active, archive, study, transfer
from ..archive import require
from ..policy import COUNT, TREATMENTS, Pool

REPEATS = 512


def budget(rows, frames, a):
    pool, review = transfer.pool_for(rows, "valid", a)
    position = np.array([r["scene"] - 1 for r in rows[::TREATMENTS]])
    require(
        np.array_equal(np.asarray(frames)[position], pool.frame), "framing mismatch"
    )
    skipped = np.ones(len(frames), dtype=bool)
    skipped[position] = False

    def fill(x):
        padded = np.zeros((len(frames), *x.shape[1:]), dtype=x.dtype)
        padded[position] = x
        return padded

    table = Pool(
        np.asarray(frames),
        *(fill(x) for x in (pool.off, pool.on, pool.quality, pool.matched, pool.valid)),
    )
    return table, fill(review), skipped, 3 * (len(frames) + len(rows)) // 4


def run():
    rows = archive.load()
    a, b, c = [transfer.ratings(k, rows) for k in "abc"]
    rule = study.locked()[1]
    record = {}
    for vibe, frames in archive.read(study.DATA / "frames.json").items():
        local = [r for r in rows if r["vibe"] == vibe]
        table, grades, rejected, cost = budget(local, frames, a)
        results = {"three": [], "two": []}
        for seed in range(REPEATS):
            order = (
                np.random.default_rng(seed).random(table.valid.shape).argsort(axis=1)
            )
            for name, limit in (("three", 3), ("two", 2)):
                ids, (renders, starts, checks) = active.collect(
                    table,
                    order,
                    rule,
                    replace(active.DEFAULT, limit=limit),
                    review=grades,
                    rejected=rejected,
                    budget=cost,
                )
                require(renders == cost, "unequal budget")
                keys = [(vibe, i // TREATMENTS + 1, i % TREATMENTS + 1) for i in ids]
                good = sum(
                    transfer.clear(b, key) and transfer.clear(c, key) for key in keys
                )
                results[name].append((starts, checks, len(ids), good))
        record[vibe] = {"renders": cost}
        for name, values in results.items():
            starts, checks, teachers, clear = np.asarray(values).T
            record[vibe][name] = {
                "mean_starts": float(starts.mean()),
                "mean_checks": float(checks.mean()),
                "mean_slots": float(teachers.mean()),
                "mean_clear": float(clear.mean()),
                "filled": int((teachers == COUNT).sum()),
            }
    return {"orders": REPEATS, "pools": record}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    study.dump(args.out / "replay.json", run())
