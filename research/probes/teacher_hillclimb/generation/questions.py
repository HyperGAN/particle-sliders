"""Ask about the paid pair whose answer has the largest expected value."""

import argparse
import math
from pathlib import Path

import numpy as np

from .. import archive, paired, study
from ..archive import require
from ..policy import COUNT
from . import (
    anima,
    inspect_pairs,
    limited,
    print_review,
    prints,
    simulate,
    supply,
    votes,
)

MODES = ("none", "active", "initial", "random", "all")


def best(order, value, size=COUNT):
    """Pick one per scene, breaking ties by initial priority."""
    chosen = {}
    for key in sorted(order, key=value.get, reverse=True):
        chosen.setdefault(key[1], key)
        if len(chosen) == size:
            break
    require(len(chosen) == size, "not enough scenes")
    return tuple(chosen.values())


def question(order, value, unseen, size=COUNT):
    """Exactly solve both hypothetical selection problems for each possible query."""

    before = math.fsum(value[k] for k in best(order, value, size))

    def utility(key):
        def total(answer):
            v = {**value, key: answer}
            return math.fsum(v[k] for k in best(order, v, size))

        p = value[key]
        return round(p * total(1) + (1 - p) * total(0) - before, 12)

    return max(unseen, key=utility)


def inspect(rows, read, mode, seed):
    """Each call to read consumes one inspection. Only paid, eligible rows enter."""
    require(mode in MODES, "unknown review")
    original, order = inspect_pairs.order(rows)
    n = len(order)
    value = {k: (n - i - 0.5) / n for i, k in enumerate(order)}
    unseen = order.copy()
    checked = []
    count = {"none": 0, "all": n}.get(mode, COUNT)
    if mode == "random":
        rng = np.random.default_rng([seed, 20261226])
        unseen = [order[i] for i in rng.permutation(n)]
    for _ in range(count):
        key = question(order, value, unseen) if mode == "active" else unseen[0]
        answer = read(key)
        require(isinstance(answer, bool), "expected one useful vote")
        value[key] = int(answer)
        unseen.remove(key)
        checked.append(key)
    keep = set(best(order, value))
    additions = iter(k for k in order if k in keep and k not in original)
    return [k if k in keep else next(additions) for k in original], checked


def freeze(source):
    pools = print_review.panels(source)
    prior = print_review.verified(pools, source)
    grades = votes.readings(
        source / "review-reader.csv",
        print_review.union(pools, valid=True),
        readers=print_review.READER,
    )

    def swap(k):
        a, b, c = k
        return b, a, c

    def read(key):
        return grades[swap(key)]["d"]["useful"]

    result = {}
    for name, pool in pools.items():
        block, effect, _ = name.split("/")
        seed = prints.seed(block, effect)
        groups = {k: prior[name][k] for k in ("0", "16", "full")}
        for mode in MODES:
            if len(pool.original) < COUNT:
                selected, checks = pool.original, ()
            else:
                chosen, seen = inspect(print_review.candidates(pool), read, mode, seed)
                selected, checks = map(swap, chosen), map(swap, seen)
            groups[mode] = {
                "selected": list(map(list, selected)),
                "checked": list(map(list, checks)),
            }
        require(groups["none"] == groups["0"], "different unchecked selection")
        result[name] = groups
    return result


def overlap(group):
    return len(
        set(map(tuple, group["all"]["selected"]))
        - set(map(tuple, group["full"]["selected"]))
    )


def retrospective(source):
    valid = [row for row in archive.load() if row["valid"]]
    selected = limited.freeze(source)
    keys = supply.sets(archive.load())
    labels = paired.load(keys["valid"], source / "anima-selector.csv", readers=("s",))[
        "s"
    ]

    def read(key):
        return labels[key]["useful"]

    for seed, (name, rows) in enumerate(anima.pools(valid)):
        for mode in MODES:
            items, checks = inspect(rows, read, mode, seed)
            selected[name][mode] = {
                "selected": [list(k[1:]) for k in items],
                "checked": [list(k[1:]) for k in checks],
            }
        require(selected[name]["none"] == selected[name]["0"], "changed Anima choices")
    test = paired.load(keys["all"], source / "supply-votes.csv", readers=supply.ROLES)
    report = limited.summarize(selected, anima.approved(test))
    return {
        "total": report["total"],
        "concepts": report["concepts"],
        "different_full": sum(map(overlap, selected.values())),
    }


def compare(summary, other):
    def diff(group):
        return group["active"]["useful"] - group[other]["useful"]

    total = diff(summary["total"])
    styles = {e: diff(x) for e, x in summary["styles"].items()}
    return {
        "delta": total,
        "styles": styles,
        "passes": total >= 5 and min(styles.values()) >= -2,
    }


def verified(source):
    plans = freeze(source)
    require(
        plans == archive.read(source / "questions-lock.json"), "changed inspection plan"
    )
    return plans


def evaluate(source):
    plans = verified(source)
    report = print_review.summarize(source, print_review.panels(source), plans)
    report["different_full"] = sum(map(overlap, plans.values()))
    for row in report["arms"].values():
        row["protected_passes"] = row.pop("passes")
        row["vs"] = {
            mode: compare(row, mode) for mode in ("0", "16", "initial", "random")
        }
        row["passes"] = all(row["vs"][k]["passes"] for k in ("0", "16"))
        row["ordering_passes"] = all(
            row["vs"][k]["passes"] for k in ("initial", "random")
        )
    report["anima"] = retrospective(source)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "evaluate"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "select":
        study.dump(args.out / "questions-lock.json", freeze(args.source))
    else:
        study.dump(args.out / "questions.json", evaluate(args.source))
