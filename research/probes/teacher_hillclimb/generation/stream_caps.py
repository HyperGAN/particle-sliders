"""Cost to find 16 distinct eligible scenes under hard archive budgets."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .. import archive, study, transfer
from ..archive import require
from ..policy import COUNT
from . import anima, replay, simulate, stream_archive


def until_full(admit, acquire, order, limit):
    """Read eligibility only when buying an edit. Never retry a success."""
    require(limit in (1, 2, 3) and order.shape[1] == 3, "bad attempt limit")
    paid = np.zeros_like(order, dtype=bool)
    filled = set()

    def attempt(i, turn):
        k = order[i, turn]
        require(i not in filled and not paid[i, k], "repeated purchase")
        paid[i, k] = True
        if acquire(i, k):
            filled.add(i)
            return True
        return False

    for i in range(len(order)):
        if admit(i):
            for turn in range(limit):
                if attempt(i, turn):
                    break
        if len(filled) == COUNT:
            return paid[: i + 1]

    for turn in range(limit, 3):
        for i in np.flatnonzero(paid.any(axis=1)):
            if i not in filled and attempt(i, turn) and len(filled) == COUNT:
                return paid
    return paid


def purchases(admitted, valid, order):
    # Exactly the previous extension. It stops before considering any approval.
    for name, mask in stream_archive.decisions(
        admitted, order, valid, np.zeros_like(valid)
    ):
        if name == "fill":
            yield name, mask
            break
    for limit in (1, 2, 3):
        yield (
            str(limit),
            until_full(lambda i: admitted[i], lambda i, k: valid[i, k], order, limit),
        )


def count(rows, caps):
    cost = np.array([x[0] for x in rows])
    panels = np.array([x[1:] for x in rows])
    bins = np.bincount(cost)

    def score(cap):
        ok = cost <= cap
        first, second = panels[ok].sum(0)
        return {
            "cap": cap,
            "complete": int(ok.sum()),
            "valid": int(first),
            "all": int(second),
        }

    return {
        "histogram": {str(i): int(bins[i]) for i in np.flatnonzero(bins)},
        "total": int(cost.sum()),
        "unlimited": score(int(cost.max())),
        "budgets": {k: score(v) for k, v in caps.items()},
    }


def pooled(records, cap):
    """Count all combinations of the five observed order distributions exactly."""
    total = np.array([1], dtype=np.int64)
    for record in records:
        hist = record["histogram"]
        cost = np.zeros(max(map(int, hist)) + 1, dtype=np.int64)
        for k, n in hist.items():
            cost[int(k)] = n
        total = np.convolve(total, cost)
    return {
        "orders": int(total.sum()),
        "within": int(total[: cap + 1].sum()),
        "cap": cap,
    }


def evaluate(source):
    rows = archive.load()
    grades = transfer.ratings("a", rows)
    frames = archive.read(study.DATA / "frames.json")
    panels = stream_archive.panels(rows, source)
    prices = archive.read(source / "rescue-anima-lock.json")["pools"]
    locked = archive.read(source / "stream-archive.json")
    policies = defaultdict(dict)
    for v, batch in anima.pools(rows):
        pool, _, rejected, _ = replay.budget(batch, frames[v], grades)
        caps = {"fixed": 96, **{k: r["renders"] for k, r in prices[v].items()}}
        runs = defaultdict(list)
        for seed in range(replay.REPEATS):
            order = np.random.default_rng(seed).random(pool.valid.shape).argsort(axis=1)
            for name, mask in purchases(~rejected, pool.valid, order):
                n = len(mask)
                require(np.array_equal(mask.any(1), ~rejected[:n]), "missing charges")
                i, k = np.nonzero(mask & pool.valid[:n])
                require(len(set(i)) == len(i) == COUNT, "need exactly 16 winners")
                keys = {(v, a + 1, b + 1) for a, b in zip(i, k, strict=True)}
                runs[name].append(
                    (
                        n + int(mask.sum()),
                        len(keys & panels["valid"]),
                        len(keys & panels["all"]),
                    )
                )
        sums = locked[v]["policies"]["fill"]["sums"]
        require(
            np.array_equal(
                np.sum(runs["fill"], 0),
                [sums["renders"], sums["valid/chosen"], sums["all/chosen"]],
            ),
            "changed cost or votes for the earlier extension",
        )
        for name, values in runs.items():
            policies[name][v] = count(values, caps)

    shared = sum(v["two"]["renders"] for v in prices.values())
    return {
        "orders": replay.REPEATS,
        "costs": policies,
        "shared": {k: pooled(v.values(), shared) for k, v in policies.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    study.dump(args.out / "stream-caps.json", evaluate(args.source))
