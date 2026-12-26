"""Frozen selection on archived Anima proposals, then join two withheld readings."""

import argparse
import csv
import io
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np

from . import archive
from .policy import CASE, COUNT, STRENGTH, Pool, Rule, choose, evidence
from .study import DATA, dump, locked


def key(row, neutral=False):
    return row["vibe"], int(row["scene"]), 0 if neutral else int(row["option"])


def ratings(reader, rows):
    required = {key(r, side) for r in rows if r["valid"] for side in (False, True)}
    with (DATA / f"reader-{reader}.csv").open() as f:
        table = {}
        for row in csv.DictReader(f):
            item = key(row)
            grade = int(row["grade"])
            archive.require(
                item not in table and -1 <= grade <= 2, "duplicate or invalid grade"
            )
            table[item] = grade
    archive.require(required == table.keys(), "blind cohort changed")
    return table


def pool_for(rows, gate, grades):
    """All three treatments were measured for every passing start."""

    def matrix(field):
        return np.array([r[field] for r in rows]).reshape(-1, 3)

    p = Pool(
        matrix("framing")[:, 0],
        matrix("original")[:, 0],
        matrix("boss"),
        matrix("quality"),
        matrix("matched"),
        matrix(gate).astype(bool),
    )
    review = np.zeros(p.valid.shape)
    for i in np.flatnonzero(p.valid):
        r = rows[i]
        review.flat[i] = evidence(grades[key(r, True)], grades[key(r)])
    return p, review


def select():
    """Uses A only. B and C need not exist to reproduce the choices."""
    rows = archive.load()
    a = ratings("a", rows)
    free, review = locked()
    rules = {
        "strength": STRENGTH,
        "case": CASE,
        "free": free,
        "review": review,
        "review_only": Rule(review=4.0),
    }
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(["gate", "arm", "vibe", "scene", "option"])
    for _, group in groupby(rows, key=lambda r: r["vibe"]):
        group = list(group)
        for gate in ("valid", "eligible"):
            pool, checks = pool_for(group, gate, a)
            chosen = {"original": [i for i, r in enumerate(group) if r["kept"]]}
            for name, rule in rules.items():
                chosen[name] = choose(pool, rule, checks if rule.review else None)
            for arm, ids in chosen.items():
                archive.require(
                    len({group[i]["scene"] for i in ids}) == len(ids) == COUNT,
                    "unfilled or duplicate scenes",
                )
                for i in ids:
                    archive.require(group[i][gate], "invalid scene")
                    writer.writerow([gate, arm, *key(group[i])])
    return text.getvalue()


def clear(table, item):
    off = table[item[:2] + (0,)]
    return table[item] == 2 and 0 <= off < 2


def evaluate():
    text = (DATA / "choices.csv").read_text()
    archive.require(text == select(), "archived choices do not reproduce")
    choices = list(csv.DictReader(io.StringIO(text)))
    rows = archive.load()
    b, c = [ratings(name, rows) for name in ("b", "c")]
    result = {}
    for gate in ("valid", "eligible"):
        stats = {}
        for vibe in sorted({r["vibe"] for r in rows}):
            items = [key(r) for r in rows if r["vibe"] == vibe and r[gate]]
            successes = {x for x in items if clear(b, x) and clear(c, x)}
            arms = {}
            original = {key(r) for r in rows if r["kept"] and r["vibe"] == vibe}
            for arm, group in groupby(
                [r for r in choices if r["vibe"] == vibe and r["gate"] == gate],
                key=lambda r: r["arm"],
            ):
                ids = {key(r) for r in group}
                arms[arm] = {
                    "both": len(ids & successes),
                    "b": sum(clear(b, x) for x in ids),
                    "c": sum(clear(c, x) for x in ids),
                    "changed": len(ids - original),
                    "gained": len((ids - original) & successes),
                    "lost": len((original - ids) & successes),
                }
            stats[vibe] = {
                "options": len(items),
                "distinct": len({x[1] for x in items}),
                "eligible_successes": len(successes),
                "ceiling": min(COUNT, len({x[1] for x in successes})),
                "disagree": sum(clear(b, x) != clear(c, x) for x in items),
                "arms": arms,
            }
        result[gate] = stats
    result["grade_counts"] = {
        n: dict(Counter(t.values())) for n, t in (("b", b), ("c", c))
    }
    result["grade_agreement"] = sum(b[k] == c[k] for k in b)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "evaluate"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.phase == "select":
        (args.out / "choices.csv").write_text(select())
    else:
        dump(args.out / "transfer.json", evaluate())
