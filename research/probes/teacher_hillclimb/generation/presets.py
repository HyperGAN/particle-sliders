"""What if we kept the first existing 32-render filter for each print?"""

import argparse
from pathlib import Path

from .. import archive, study
from ..archive import require
from . import (
    chroma_readout,
    confirm,
    decoder,
    positive_readout,
    readout,
    simulate,
    subjects,
    votes,
)

METHODS = {"direct": subjects.SHORT, "stock": subjects.CHART}
FILE = "presets.json"


def filters(source, block="set1"):
    """Return the same two filters used on the second bank, without selecting anew."""
    chosen = {
        (c.effect, k): w
        for c, _, _, w in subjects.table(source)
        for k, name in METHODS.items()
        if subjects.method(c) == name and c.block == block
    }
    require(
        set(chosen) == {(e, k) for b, e in confirm.CELLS if b == block for k in METHODS}
        and len(chosen) == 4,
        "missing preset",
    )
    return chosen


def panel(design, source):
    scores, tests = readout.scored(None, source, design=design)
    published = votes.records(source / f"{design.name}.csv", readout.OUTCOMES)
    indexed = {}
    for entry, row in zip(scores, published, strict=True):
        require([str(entry[k]) for k in readout.OUTCOMES] == row, "different scores")
        key = tuple(row[: len(decoder.HEAD)])
        require(key not in indexed, "duplicate print")
        indexed[key] = entry
    return indexed, {
        e: all(doses[str(v)]["working"] == (v == 1.0) for v in readout.DOSES)
        for e, doses in tests.items()
    }


def earlier(source):
    """The first filter for each method is fixed independently of its score."""
    previous = {
        "direct": panel(positive_readout.DESIGN, source),
        "stock": panel(chroma_readout.PANEL, source),
    }
    recent, ceiling = panel(subjects.DESIGN, source)
    history = []
    for case, kind, seed, w in subjects.table(source):
        name = subjects.method(case)
        if name not in METHODS.values():
            continue
        method = next(k for k, v in METHODS.items() if name == v)
        key = tuple(case.head(kind, seed))
        old, controls = previous[method]
        a, b = old[key], recent[key]
        e = case.effect
        doses = controls[e] and ceiling[e]
        hits = int(a["visible"]) + int(b["visible"])
        wrong = a["other"] + b["other"]
        history.append(
            {
                "effect": e,
                "block": case.block,
                "method": method,
                "seed": seed,
                "renders": 32,
                "filter": None
                if w is None
                else archive.digest(w.astype("<f8").tobytes()),
                "heldout": a["passing"],
                "subjects": b["passing"],
                "visible": hits == 2,
                "wrong": wrong,
                "dose_checks": doses,
                "reusable": w is not None and doses and hits == 2 and wrong == 0,
            }
        )
    expected = {(b, e, k) for b, e in confirm.CELLS for k in METHODS}
    require(
        len(expected) == len(history)
        and {(r["block"], r["effect"], r["method"]) for r in history} == expected,
        "wrong cohort",
    )
    return {"fixed": "set1", "history": history}


def locked(source):
    frozen = archive.read(source / FILE)
    require(frozen["fixed"] == "set1", "cannot select a new preset")
    maps = filters(source)
    for (e, method), w in maps.items():
        (row,) = [
            r
            for r in frozen["history"]
            if (r["effect"], r["block"], r["method"]) == (e, "set1", method)
        ]
        require(
            w is not None
            and row["filter"] == archive.digest(w.astype("<f8").tobytes()),
            "different old print filter",
        )
    return maps


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    study.dump(args.out / FILE, earlier(args.source))
