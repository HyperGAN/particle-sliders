"""Check the frozen seven replacements with a paired preservation inspection."""

import argparse
import csv
from pathlib import Path

from . import archive, replace, transfer
from .study import DATA, dump

READERS = ("d", "e", "f")
FIELDS = ("off", "on", "match", "intact")


def arms():
    rows = archive.load()
    a = transfer.ratings("a", rows)
    original = {transfer.key(r) for r in rows if r["kept"]}
    revised = set()
    for vibe in sorted({r["vibe"] for r in rows}):
        pool = [r for r in rows if r["vibe"] == vibe and r["valid"]]
        revised.update(replace.repair(pool, a))
    archive.require(len(original) == len(revised) == 80, "incomplete selection")
    archive.require(len(revised - original) == 7, "replacement set changed")
    return original, revised


def load(required, path=DATA / "paired-grades.csv", *, readers=READERS):
    labels = {name: {} for name in readers}
    with path.open() as file:
        for row in csv.DictReader(file):
            item = transfer.key(row)
            name = row["reader"]
            archive.require(
                name in labels and item not in labels[name],
                "unexpected or duplicate reader",
            )
            off, on, match, intact = (int(row[k]) for k in FIELDS)
            archive.require(-1 <= off <= 2 and -1 <= on <= 2, "bad effect grade")
            archive.require(
                -1 <= match <= 1 and -1 <= intact <= 1, "bad preservation grade"
            )
            effect = 0 <= off < 2 and on == 2
            labels[name][item] = {
                "effect": effect,
                "match": match == 1,
                "intact": intact == 1,
                "useful": effect and match == intact == 1,
                "unknown": min(off, on, match, intact) < 0,
            }
    for table in labels.values():
        archive.require(table.keys() == required, "missing or extra pairs")
    return labels


def assess(labels, original, revised):
    union = original | revised

    def count(item, field):
        return sum(table[item][field] for table in labels.values())

    def compare(good):
        return {
            "original": len(original & good),
            "revised": len(revised & good),
            "gained": len((revised - original) & good),
            "lost": len((original - revised) & good),
        }

    return {
        "swaps": len(revised - original),
        "majority": {
            field: compare({i for i in union if count(i, field) >= 2})
            for field in ("effect", "match", "intact", "useful")
        },
        "unanimous_useful": compare({i for i in union if count(i, "useful") == 3}),
        "readers": {
            name: compare({i for i in union if table[i]["useful"]})
            for name, table in labels.items()
        },
        "readings_with_unknowns": sum(count(i, "unknown") for i in union),
    }


def evaluate():
    original, revised = arms()
    labels = load(original | revised)
    return {
        "total": assess(labels, original, revised),
        "effects": {
            vibe: assess(
                labels,
                {i for i in original if i[0] == vibe},
                {i for i in revised if i[0] == vibe},
            )
            for vibe in sorted({i[0] for i in original})
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    dump(args.out / "paired.json", evaluate())
