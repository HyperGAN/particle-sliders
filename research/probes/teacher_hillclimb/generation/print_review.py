"""Replay the frozen paired inspection policy on two SD-Turbo print menus."""

import argparse
from dataclasses import dataclass
from pathlib import Path

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from . import limited, palette, prints, retry, simulate, votes

ARMS = ("agreement", "visual_agreement")
MAIN = ARMS[1]
READER = ("d",)


@dataclass(frozen=True)
class Pool:
    original: tuple
    paid: frozenset
    priority: dict


def panels(source):
    prints.verify(source)
    groups = votes.choices(source)
    orders = archive.read(source / "print-paid.json")
    measures = palette.read(source / "print-measures.csv")
    rule = study.locked()[1]
    result = {}
    for block, effect in votes.CELLS:
        scenes = prints.indices(block)
        table, _ = prints.wide_table(measures, block, effect)
        score = retry.rank(table, table.off[:, None], rule)
        for arm in ARMS:
            name = f"{block}/{effect}/{arm}"
            original = tuple((i, effect, k) for i, k in groups[block, effect, arm])
            paid, priority = set(), {}
            for j, row in enumerate(orders[name]):
                for k in row:
                    key = scenes[j], effect, k
                    paid.add(key)
                    if table.valid[j, k]:
                        priority[key] = float(score[j, k]), -j, -k
            require(
                len(paid) == 64
                and set(original) <= priority.keys()
                and len(original) == min(COUNT, len({i for i, _, _ in priority})),
                "incorrect paid pool",
            )
            result[name] = Pool(original, frozenset(paid), priority)
    return result


def union(pools, *, valid):
    return {key for p in pools.values() for key in (p.priority if valid else p.paid)}


def candidates(pool):
    return [
        {
            "vibe": e,
            "scene": i,
            "option": k,
            "kept": key in pool.original,
            "valid": True,
            "boss": pool.priority[key],
        }
        for key in (*pool.original, *sorted(pool.priority.keys() - set(pool.original)))
        for i, e, k in (key,)
    ]


def review(pool, read, limit):
    """Keep original order. A short collection stays short and costs no reviews."""
    if len(pool.original) < COUNT:
        return pool.original, ()
    rows = candidates(pool)

    def item(key):
        e, i, k = key
        return i, e, k

    selected, checks = limited.select(rows, lambda k: read(item(k)), limit)
    return tuple(map(item, selected)), tuple(map(item, checks))


def lock(pools, source):
    grades = votes.readings(
        source / "review-reader.csv", union(pools, valid=True), readers=READER
    )

    def read(k):
        return grades[k]["d"]["useful"]

    frozen = {}
    for name, pool in pools.items():
        final, all_checks = review(pool, read, None)
        groups = {}
        for limit in limited.LIMITS:
            selected, checks = review(pool, read, limit)
            require(
                checks == all_checks[:limit]
                and (len(checks) < len(all_checks) or selected == final),
                "inconsistent inspection order",
            )
            groups["full" if limit is None else str(limit)] = {
                "selected": list(map(list, selected)),
                "checked": list(map(list, checks)),
            }
        require(
            groups["0"]["selected"] == list(map(list, pool.original)),
            "changed original",
        )
        frozen[name] = groups
    return frozen


def verified(pools, source):
    choices = lock(pools, source)
    require(
        choices == archive.read(source / "review-lock.json"), "changed print reviews"
    )
    return choices


def count(pool, groups, good):
    original = set(pool.original)

    def ceiling(keys):
        return min(COUNT, len({i for i, _, _ in good.intersection(keys)}))

    def record(group):
        selected = set(map(tuple, group["selected"]))
        return {
            "slots": COUNT,
            "selected": len(selected),
            "checks": len(group["checked"]),
            "useful": len(selected & good),
            "changed": len(selected - original),
            "gained": len((selected - original) & good),
            "lost": len((original - selected) & good),
            "net": len(selected & good) - len(original & good),
            "eligible_ceiling": ceiling(pool.priority),
            "paid_ceiling": ceiling(pool.paid),
        }

    return {k: record(v) for k, v in groups.items()}


def evaluate(source):
    pools = panels(source)
    frozen = verified(pools, source)
    return summarize(source, pools, frozen)


def summarize(source, pools, frozen):
    grades = votes.readings(source / "review-votes.csv", union(pools, valid=False))
    useful = {k for k, g in grades.items() if sum(r["useful"] for r in g.values()) >= 2}
    records = {name: count(p, frozen[name], useful) for name, p in pools.items()}

    def report(arm):
        def subtotal(blocks, styles):
            rows = [records[f"{b}/{e}/{arm}"] for b in blocks for e in styles]
            return {
                limit: {k: sum(row[limit][k] for row in rows) for k in d}
                for limit, d in rows[0].items()
            }

        styles = {e: subtotal(prints.BLOCKS, [e]) for e in palette.PRINTS}
        blocks = {b: subtotal([b], palette.PRINTS) for b in prints.BLOCKS}
        total = subtotal(prints.BLOCKS, palette.PRINTS)
        return {
            "total": total,
            "styles": styles,
            "blocks": blocks,
            "passes": total["16"]["net"] >= 5
            and min(x["16"]["net"] for x in styles.values()) >= -2,
        }

    return {
        "cells": records,
        "arms": {a: report(a) for a in ARMS},
        "primary": MAIN,
        "selector_pairs": len(union(pools, valid=True)),
        "reference_pairs": len(grades),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "evaluate"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "select":
        study.dump(
            args.out / "review-lock.json", lock(panels(args.source), args.source)
        )
    else:
        study.dump(args.out / "review.json", evaluate(args.source))
