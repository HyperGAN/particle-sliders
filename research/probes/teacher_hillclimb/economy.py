"""Exact replay with fewer individual image grades. No thresholds are fitted."""

import argparse
from functools import cache
from pathlib import Path

from . import archive, replace, transfer
from .policy import COUNT
from .study import dump


def lazy(rows, grade):
    """Read ON before OFF, reuse OFF, skip already covered scenes, stop when full."""
    archive.require(
        len({r["scene"] for r in rows if r["kept"]}) == COUNT,
        "need a complete incumbent",
    )
    read = cache(grade)
    priority = sorted(rows, key=lambda r: (r["kept"], r["boss"]), reverse=True)
    kept = {}
    for r in priority:
        if r["scene"] in kept:
            continue
        item = transfer.key(r)
        if read(item) == 2 and 0 <= read(transfer.key(r, True)) < 2:
            kept[r["scene"]] = item
            if len(kept) == COUNT:
                break
    # Every remaining slot has an incumbent. Their tie-break is still ON score.
    for r in priority:
        if len(kept) == COUNT:
            break
        if r["kept"]:
            kept.setdefault(r["scene"], transfer.key(r))
    return set(kept.values())


def evaluate():
    rows = archive.load()
    results = {}
    for reader in "abc":
        grades = transfer.ratings(reader, rows)
        costs = {}
        for vibe in sorted({r["vibe"] for r in rows}):
            pool = [r for r in rows if r["vibe"] == vibe and r["valid"]]
            used = []

            def grade(item, used=used, grades=grades):
                used.append(item)
                return grades[item]

            result = lazy(pool, grade)
            archive.require(result == replace.repair(pool, grades), "choices changed")
            archive.require(len(set(used)) == len(used), "repeated reading")
            costs[vibe] = {
                "full": len(pool) + len({r["scene"] for r in pool}),
                "on": sum(x[2] != 0 for x in used),
                "off": sum(x[2] == 0 for x in used),
                "lazy": len(used),
            }
        results[reader] = costs
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    dump(args.out / "economy.json", evaluate())
