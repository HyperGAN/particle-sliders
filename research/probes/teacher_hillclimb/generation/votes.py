"""Audit the frozen SD-Turbo choices without images or fitting a slider.

Visible, match, intact and useful count pairs passing at least two readings.
Individual and unanimous counts refer to useful pairs. Disagreement is a split
useful vote, and unknowns counts readings with at least one unreadable grade.
"""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

from ..archive import require
from ..policy import COUNT
from ..study import dump
from . import menu, palette, prints, simulate

READERS = ("a", "b", "c")
HEAD = ("scene", "effect", "action", "reader", "off", "on", "match", "intact")
CELLS = tuple(product(prints.BLOCKS, palette.PRINTS))
PRIMARY = (("adaptive", "fixed"), ("agreement", "balanced"))
CONTRASTS = (
    *PRIMARY,
    ("wide", "balanced"),
    ("agreement", "wide"),
    ("agreement", "ablation"),
    ("visual", "wide"),
    ("visual_agreement", "agreement"),
    ("visual_agreement", "visual"),
    *((a, "agreement") for a in prints.DISCOUNTED),
    *prints.FALLBACKS.items(),
)


def records(path, header):
    with path.open(newline="") as file:
        reader = csv.reader(file, strict=True)
        require(next(reader, []) == list(header), "wrong columns")
        for row in reader:
            require(len(row) == len(header), "wrong number of fields")
            yield row


def distinct(items):
    data = dict(items)
    require(len(items) == len(data), "duplicate paid group")
    return data


def choices(source: Path):
    """Retain the saved slot order, including any short or empty groups."""
    groups = {(b, e, arm): [] for b, e in CELLS for arm in prints.ARMS}
    paid = json.loads(
        (source / "print-paid.json").read_text(), object_pairs_hook=distinct
    )
    require(
        isinstance(paid, dict) and paid.keys() == {"/".join(k) for k in groups},
        "missing or extra paid groups",
    )
    allowed = {}
    for b, e, arm in groups:
        orders = paid[f"{b}/{e}/{arm}"]
        discount = arm in prints.DISCOUNTED
        wide = discount or arm in prints.WIDE + prints.VISUAL
        fallback = arm in prints.FALLBACKS
        require(isinstance(orders, list), "invalid paid scenes")
        n = len(orders)
        if arm == "balanced_rescue":
            require(24 <= n <= 32, "invalid fallback count")
        else:
            require(n == (32 if wide or fallback else 24), "invalid paid scenes")
        for order in orders:
            require(
                isinstance(order, list)
                and order
                and all(type(a) is int and 0 <= a < menu.ACTIONS for a in order)
                and order == sorted(set(order))
                and (
                    arm == "retry"
                    or (fallback and len(order) <= 3)
                    or len(order) == (2 if wide else 3)
                    or (discount and len(order) == 1)
                ),
                "invalid paid actions",
            )
        cost = n + sum(map(len, orders))
        require(64 <= cost <= 96 if discount else cost == 96, "invalid budget")
        if fallback:
            schedule = paid[f"{b}/{e}/balanced"] + paid[f"{b}/{e}/wide"][24:]
            require(
                all(
                    set(cur) <= set(ref)
                    for cur, ref in zip(orders, schedule[:n], strict=True)
                ),
                "unavailable fallback action",
            )
        if discount:
            full = paid[f"{b}/{e}/wide"]
            require(
                all(
                    set(row) <= set(whole)
                    for row, whole in zip(orders, full, strict=True)
                ),
                "extra purchases",
            )
        if arm in prints.VISUAL:
            require(orders == [list(prints.DESCRIPTIONS)] * n, "different descriptions")
        if arm in prints.WIDE:
            require(orders == paid[f"{b}/{e}/wide"], "different wide purchases")
        allowed[b, e, arm] = dict(zip(prints.indices(b)[:n], orders, strict=True))

    for b, e, arm, slot, scene, action in records(
        source / "print-choices.csv", prints.HEAD
    ):
        key = b, e, arm
        require(key in groups, "unknown selection group")
        chosen = groups[key]
        require(int(slot) == len(chosen) + 1 <= COUNT, "invalid slot order")
        i, k = int(scene), int(action)
        require(k in allowed[key].get(i, ()), "unknown scene or unpaid action")
        require(all(j != i for j, _ in chosen), "duplicate scene")
        chosen.append((i, k))
    for b, e in CELLS:
        for arm, base in prints.FALLBACKS.items():
            original = groups[b, e, base]
            fallback = groups[b, e, arm]
            require(
                len(fallback) >= len(original)
                and (
                    len(original) < COUNT
                    or (
                        paid[f"{b}/{e}/{arm}"] == paid[f"{b}/{e}/{base}"]
                        and original == fallback
                    )
                ),
                "lost a teacher or changed a complete request",
            )
    return groups


def readings(path, union, *, readers=READERS):
    """Combine checks inside each reading before counting useful votes."""
    votes = {k: {} for k in union}
    for scene, effect, action, reader, *grades in records(path, HEAD):
        k = int(scene), effect, int(action)
        require(k in votes, "vote outside selection union")
        require(
            reader in readers and reader not in votes[k], "invalid or duplicate reader"
        )
        off, on, match, intact = map(int, grades)
        require(
            -1 <= off <= 2 and -1 <= on <= 2 and -1 <= match <= 1 and -1 <= intact <= 1,
            "invalid grade",
        )
        visible = 0 <= off < 2 and on == 2
        votes[k][reader] = {
            "visible": visible,
            "match": match == 1,
            "intact": intact == 1,
            "useful": visible and match == intact == 1,
            "unknown": min(off, on, match, intact) < 0,
        }
    require(all(set(v) == set(readers) for v in votes.values()), "incomplete votes")
    return votes


def summarize(sets, votes, slots):
    """Each item has one vote per reader regardless of how many arms selected it."""
    union = set.union(*sets.values())
    counts = {
        k: {
            f: sum(r[f] for r in votes[k].values())
            for f in ("useful", "visible", "match", "intact", "unknown")
        }
        for k in union
    }
    good = {k for k in union if counts[k]["useful"] >= 2}

    def audit(items):
        return {
            "selected": len(items),
            "useful": len(items & good),
            **{
                f: sum(counts[k][f] >= 2 for k in items)
                for f in ("visible", "match", "intact")
            },
            "individual": {
                r: sum(votes[k][r]["useful"] for k in items) for r in READERS
            },
            "unanimous": sum(counts[k]["useful"] == 3 for k in items),
            "disagreement": sum(0 < counts[k]["useful"] < 3 for k in items),
            "unknowns": sum(counts[k]["unknown"] for k in items),
        }

    comparisons = {}
    for new, old in CONTRASTS:
        added = sets[new] - sets[old]
        removed = sets[old] - sets[new]
        gains, losses = len(added & good), len(removed & good)
        comparisons[f"{new}_vs_{old}"] = {
            "added": len(added),
            "removed": len(removed),
            "gained": gains,
            "lost": losses,
            "delta": gains - losses,
        }
    return {
        "arms": {k: {"slots": slots, **audit(v)} for k, v in sets.items()},
        "union": audit(union),
        "comparisons": comparisons,
    }


def evaluate(source: Path):
    prints.verify(source)
    return tally(source)


def tally(source: Path):
    groups = choices(source)
    votes = readings(
        source / "print-votes.csv",
        {(i, e, k) for (_, e, _), pairs in groups.items() for i, k in pairs},
    )

    def report(cells):
        sets = {
            arm: {(i, e, k) for b, e in cells for i, k in groups[b, e, arm]}
            for arm in prints.ARMS
        }
        return summarize(sets, votes, COUNT * len(cells))

    overall = report(CELLS)
    styles = {e: report([(b, e) for b in prints.BLOCKS]) for e in palette.PRINTS}
    screens = {}
    for new, old in PRIMARY:
        name = f"{new}_vs_{old}"
        delta = overall["comparisons"][name]["delta"]
        by_style = {e: t["comparisons"][name]["delta"] for e, t in styles.items()}
        screens[name] = {
            "delta": delta,
            "by_style": by_style,
            "passes": delta >= 5 and min(by_style.values()) >= -2,
        }
    return {
        "overall": overall,
        "styles": styles,
        "blocks": {b: report([(b, e) for e in palette.PRINTS]) for b in prints.BLOCKS},
        "cells": {f"{b}/{e}": report([(b, e)]) for b, e in CELLS},
        "screens": screens,
        "renders": {
            k: len(orders) + sum(map(len, orders))
            for k, orders in json.loads(
                (source / "print-paid.json").read_text()
            ).items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    dump(args.out / "print-audit.json", evaluate(args.source))
