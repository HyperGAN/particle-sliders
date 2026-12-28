"""Compare 24 × 3 against 32 × 2 on ink, using one separate selection reader."""

import argparse
import csv
import json
from pathlib import Path

from ..archive import require
from ..policy import COUNT
from ..study import dump
from . import menu, prints, render, retry, simulate, votes

ARMS = ("balanced", "wide")


def schedules(block):
    seed = 710003 + 1000 * prints.BLOCKS.index(block)
    balanced = menu.schedule(24, seed)[0].tolist()
    wide = [sorted(row) for row in retry.schedule(32, seed)[:, :2].tolist()]
    require(
        all(set(w) <= set(b) for b, w in zip(balanced, wide[:24], strict=True)),
        "different shared schedules",
    )
    return {"balanced": balanced, "wide": wide}


def pairs(block, orders):
    return {
        (i, "ink", k)
        for i, row in zip(prints.indices(block)[: len(orders)], orders, strict=True)
        for k in row
    }


def jobs(block):
    """Only the new positives. The 32 neutral renders exist in the print cache."""
    plan = schedules(block)
    yield from sorted(pairs(block, plan["balanced"]) | pairs(block, plan["wide"]))


def reader(source):
    grades = {}
    for scene, effect, action, name, *values in votes.records(
        source / "ink-reader.csv", votes.HEAD
    ):
        item = int(scene), effect, int(action)
        require(
            name == "d" and item not in grades, "wrong or duplicate selection reader"
        )
        off, on, match, intact = map(int, values)
        require(
            -1 <= off <= 2 and -1 <= on <= 2 and -1 <= match <= 1 and -1 <= intact <= 1,
            "invalid selection grade",
        )
        grades[item] = off, on, match, intact
    require(
        grades.keys() == {k for b in prints.BLOCKS for k in jobs(b)},
        "selection coverage mismatch",
    )
    return grades


def choose(paid, grades):
    """Filter paid options, then prefer a clear positive and larger improvement."""
    candidates = []
    for item in paid:
        off, on, match, intact = grades[item]
        if 0 <= off < on and match == intact == 1:
            candidates.append((on != 2, off - on, item))
    chosen = {}
    for _, _, item in sorted(candidates):
        chosen.setdefault(item[0], item)
        if len(chosen) == COUNT:
            break
    return list(chosen.values())


def lock(grades):
    orders, choices = {}, []
    for b in prints.BLOCKS:
        for arm, rows in schedules(b).items():
            orders[f"{b}/ink/{arm}"] = rows
            chosen = choose(pairs(b, rows), grades)
            for slot, (i, e, k) in enumerate(chosen, 1):
                choices.append((b, e, arm, slot, i, k))
    return orders, choices


def select(out, source, cache=None):
    """Do not read the other sessions' ballots at selection time."""
    grades = reader(source)
    orders, choices = lock(grades)
    if cache:
        neutral = [(i, "off", 0) for b in prints.BLOCKS for i in prints.indices(b)]
        dump(out / "ink-source.json", render.verify_cache(cache, [*neutral, *grades]))
    dump(out / "ink-paid.json", orders)
    with (out / "ink-choices.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(prints.HEAD)
        writer.writerows(choices)


def evaluate(source):
    grades = reader(source)
    orders, choices = lock(grades)
    paid = json.loads(
        (source / "ink-paid.json").read_text(), object_pairs_hook=votes.distinct
    )
    require(paid == orders, "purchases changed")
    saved = list(votes.records(source / "ink-choices.csv", prints.HEAD))
    require(saved == [list(map(str, row)) for row in choices], "choices changed")

    # The evaluation covers all purchases, even if the selector rejected them.
    labels = votes.readings(source / "ink-votes.csv", grades.keys())
    counts = {
        i: sum(row["useful"] for row in table.values()) for i, table in labels.items()
    }
    good = {i for i, n in counts.items() if n >= 2}
    clear = {
        k
        for k, (off, on, m, t) in grades.items()
        if 0 <= off < 2 and on == 2 and m == t == 1
    }

    def audit(items):
        return {
            "useful": len(items & good),
            "individual": {
                r: sum(labels[k][r]["useful"] for k in items) for r in votes.READERS
            },
            "unanimous": sum(counts[k] == 3 for k in items),
            "disagreement": sum(0 < counts[k] < 3 for k in items),
            "unknowns": sum(v["unknown"] for k in items for v in labels[k].values()),
            "selection_unknowns": sum(min(grades[k]) < 0 for k in items),
            "selection_disagreement": len(items & (clear ^ good)),
        }

    def report(blocks):
        shared = {i for b in blocks for i in prints.indices(b)[:24]}
        selected = {
            arm: {(i, e, k) for b, e, a, _, i, k in choices if b in blocks and a == arm}
            for arm in ARMS
        }
        union = set()
        arms = {}
        for arm, kept in selected.items():
            pool = {k for b in blocks for k in pairs(b, orders[f"{b}/ink/{arm}"])}
            union.update(pool)
            opportunities = {i for i, _, _ in pool & good}
            arms[arm] = {
                "slots": COUNT * len(blocks),
                "selected": len(kept),
                **audit(kept),
                "paid": len(pool),
                "paid_useful": len(pool & good),
                "opportunities": {
                    "total": len(opportunities),
                    "shared": len(opportunities & shared),
                    "extension": len(opportunities - shared),
                },
            }
        old, new = selected["balanced"] & good, selected["wide"] & good
        return {
            "arms": arms,
            "union": {"pairs": len(union), **audit(union)},
            "delta": len(new) - len(old),
            "gained": len(new - old),
            "lost": len(old - new),
        }

    panels = {b: report([b]) for b in prints.BLOCKS}
    return {
        "blocks": panels,
        "overall": report(prints.BLOCKS),
        "supports_breadth": all(p["delta"] > 0 for p in panels.values()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("render", "select", "evaluate"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args(argv)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "render":
        if not args.model or not args.cache:
            parser.error("supply --model and --cache for rendering")
        render.verify_model(args.model)
        render.collect(
            args.model, args.cache, [k for b in prints.BLOCKS for k in jobs(b)]
        )
    elif args.stage == "select":
        select(args.out, args.source, args.cache)
    else:
        dump(args.out / "ink.json", evaluate(args.source))


if __name__ == "__main__":
    main()
