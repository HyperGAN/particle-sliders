"""Measure paired gains using only fits whose training inputs changed."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from . import geometry, grade_game, minimum_game, recovery_game, simulate, stock, votes
from . import recovery as r
from . import recovery_readout as rr

PANELS = {
    grade_game.TAG: (grade_game, ("few", "none")),
    minimum_game.TAG: (minimum_game, ("paid", "later")),
}


def identical(left, right):
    """For a fixed deterministic trainer and seed, check both complete lessons."""
    (x, a, i, u), _, g = left
    (y, b, j, v), _, h = right
    require(
        a[:3] == b[:3] and x.seed == y.seed == a[2] and np.array_equal(g, h),
        "different requests, evaluation drawings or seeds",
    )
    if u is None or v is None:
        return u is None and v is None
    return (
        x.fields == y.fields
        and x.scale == y.scale
        and np.array_equal(i, j)
        and u.shape == v.shape
        and u.dtype == v.dtype
        and u.tobytes() == v.tobytes()
    )


def pairs(source, tag):
    module, arms = PANELS[tag]
    rows = iter(module.checked(source))
    for group in zip(*[rows] * len(module.ARMS), strict=True):
        require(
            tuple(trial[0][1][3] for trial in group) == module.ARMS, "different arms"
        )
        by_arm = dict(zip(module.ARMS, group, strict=True))
        first, second = (by_arm[a] for a in arms)
        key = r.REGULAR if tag == grade_game.TAG else first[1]["panel"]
        yield key, (first, second), identical(first, second)


def changed(source, tag):
    for _, group, same in pairs(source, tag):
        if not same:
            yield from group


def fit(out, source, tag):
    recovery_game.train(out, 0, tag + "-changed", changed(source, tag))


def score(row, trial, photos):
    job, _, g = trial
    ((_, head, weights),) = stock.fitted([row], [job])
    return r.score((g, photos), head[1], weights["stock"])


def lookup(rows, arms):
    result = {}
    for row in rows:
        if row[3] in arms:
            k = tuple(row[: len(stock.HEAD)])
            require(k not in result, "duplicate export")
            result[k] = row
    return result


def measure(source, tag, *, partial=None, audit=False):
    """Without audit, request only the changed exports and no full game results."""
    photos = geometry.bank(
        archive.read(source / rr.FILE),
        rr.FOLD,
        archive.read(source / "subjects-test.json")["source"],
    )
    module, arms = PANELS[tag]
    keys = (r.REGULAR,) if module is grade_game else r.PANELS
    if audit:
        full = lookup(stock.read_exports(source, False, tag), arms)
        results = lookup(
            votes.records(source / f"{tag}.csv", [*stock.HEAD, *rr.METRICS]), arms
        )
    if partial is None:
        require(audit, "supply changed exports")
    else:
        partial = iter(partial)
    totals = {
        k: {"requests": 0, "unchanged": 0, "known_failures": 0, "fits": 0} for k in keys
    }
    deltas = {k: [] for k in keys}
    for key, group, same in pairs(source, tag):
        entry = totals[key]
        entry["requests"] += 1
        entry["unchanged"] += int(same)
        complete = sum(t[0][1][4] == COUNT for t in group)
        entry["known_failures"] += 2 - complete
        names = [tuple(map(str, t[0][1])) for t in group]
        if audit:
            reference = [full.pop(name) for name in names]
            expected = np.array(
                [results.pop(name)[len(stock.HEAD) :] for name in names], int
            )
        if same:
            delta = np.zeros(len(rr.METRICS), int)
            if audit:
                require(
                    reference[0][len(stock.HEAD) :] == reference[1][len(stock.HEAD) :]
                    and np.array_equal(*expected),
                    "replayed tie did not match",
                )
        else:
            entry["fits"] += complete
            rows = reference if partial is None else [next(partial), next(partial)]
            scores = np.array(
                [score(row, t, photos) for row, t in zip(rows, group, strict=True)]
            )
            if audit:
                require(
                    rows == reference and np.array_equal(scores, expected),
                    "changed games did not reproduce",
                )
            delta = scores[0] - scores[1]
        deltas[key].append(delta)
    require(not audit or (not full and not results), "extra full exports")
    require(partial is None or next(partial, None) is None, "extra changed exports")
    for k, counts in totals.items():
        shape = (len(r.CELLS[k]), r.N[k], len(rr.METRICS))
        require(counts["requests"] == shape[0] * shape[1], "partial comparison")
        delta = np.asarray(deltas[k]).reshape(shape)
        counts["differences"] = rr.contrast(delta, np.zeros_like(delta), k)
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "evaluate", "check"))
    p.add_argument("tag", choices=tuple(PANELS))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "fit":
        fit(args.out, args.source, args.tag)
    else:
        if args.stage == "evaluate" and args.parts is None:
            p.error("need --parts for a standalone comparison")
        selected = (
            None
            if args.parts is None
            else votes.records(args.parts / f"{args.tag}-changed-0.csv", stock.WEIGHTS)
        )
        result = measure(
            args.source, args.tag, partial=selected, audit=args.stage == "check"
        )
        study.dump(args.out / f"{args.tag}-changed.json", result)
        for key, table in result.items():
            joint = table["differences"]["metrics"]["joint"]
            print(key, table["fits"], "fits", joint["difference_pp"], "points")
