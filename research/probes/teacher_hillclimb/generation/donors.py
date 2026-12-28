"""Estimate a print from selected donors. No reference color enters a training pair."""

import argparse
import csv
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np

from .. import archive, paired, pixels, study, transfer
from ..archive import require
from ..policy import COUNT
from . import anima, color, decoder, moonprint, prints, simulate, standards

SOURCE = "donors-source.json"
PLAN = "donors-plan.json"
PARAMETERS = "donors-parameters.csv"
TARGETS = ("approved", "all", "neutral")
SELECTOR = "7deae00485e1c9500bc9e2d951b48c87a39e3702e5cdbed1ca8315bd33d36f39"


def approved(source, pairs):
    path = source / "anima-selector.csv"
    require(archive.digest(path.read_bytes()) == SELECTOR, "different selector")
    required = {transfer.key(r) for r in archive.load() if r["valid"]}
    labels = paired.load(required, path, readers=(anima.ROLE,))[anima.ROLE]
    ids = [j for j, (i, k) in enumerate(pairs) if labels["cyanotype", i, k]["useful"]]
    require(len(ids) == 6, "different number of donors")
    return ids


def extract(root, source):
    plan, load = moonprint.private(root, source)
    pairs = plan["training"]
    rows = []
    for i, k in pairs:
        rows.append(
            {
                "neutral": color.bands(load("cyanotype", i)),
                "positive": color.bands(load("cyanotype", i, k)),
            }
        )
    return {"training": pairs, "sources": plan["sources"], "bands": rows}


def estimate(samples):
    """Use equal weight per donor in each band. Missing bands never turn into gray."""
    knots, counts = [], []
    for j in range(len(color.KNOTS)):
        values = [r[j] for r in samples if r[j] is not None]
        require(
            not values
            or (
                np.shape(values) == (len(values), 3)
                and np.isfinite(values).all()
                and np.max(np.abs(values)) <= 1.0
            ),
            "unexpected chroma",
        )
        counts.append(len(values))
        if len(values) >= 3:
            knots.append(color.chroma(np.median(values, axis=0)).tolist())
    weight = color.curve(knots).tolist() if len(knots) == 2 else None
    return {"measurements": counts, "weight": weight}


def plan(source):
    original = moonprint.checked(source)
    data = archive.read(source / SOURCE)
    rows = data["bands"]
    require(
        archive.digest((source / SOURCE).read_bytes())
        == "4693e425f20014c7f03ba058646c65240399839c45629944347851685be7353f"
        and all(data[k] == original[k] for k in ("sources", "training"))
        and len(rows) == COUNT,
        "different collection",
    )
    ids = approved(source, original["training"])
    return {
        "selector": SELECTOR,
        "source": archive.digest((source / SOURCE).read_bytes()),
        "donor_indices": ids,
        "curves": {
            "approved": estimate([rows[i]["positive"] for i in ids]),
            "all": estimate([r["positive"] for r in rows]),
            "neutral": estimate([rows[i]["neutral"] for i in ids]),
        },
    }


def design(source):
    locked = plan(source)
    require(locked == archive.read(source / PLAN), "changed donor choice or curve")
    original = next(moonprint.design(source))
    for t in TARGETS:
        w = locked["curves"][t]["weight"]
        yield (
            replace(
                original,
                arm="bands",
                target=t,
                choices=original.choices if w is not None else (),
            ),
            None if w is None else np.array(w),
        )


def table(source):
    """The exact and earlier shared fits stay tied to their original parameters."""
    rows = decoder.validated([source / PARAMETERS], (c for c, _ in design(source)))
    return rows + [
        r for r in moonprint.table(source) if r[0].target in ("exact", "shared")
    ]


def fit(out, source, root):
    from ..field import fit as game

    meta, load = moonprint.private(root, source)
    config = standards.locked(source)["config"]
    require(config == {"steps": 192, "lr": 0.005}, "changed game settings")
    off = np.stack([prints.area(load("cyanotype", i)) for i, _ in meta["training"]])
    x = color.inputs(off)
    with (out / PARAMETERS).open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(decoder.COLUMNS)
        for case, weight in design(source):
            for learner, seed in case.attempts():
                values = [""] * len(decoder.WEIGHT)
                if weight is not None:
                    y = x @ weight
                    w = (
                        color.linear(x, y)
                        if learner == "fast"
                        else game(x, y, width=4, seed=seed, release="0.20.0", **config)
                    )
                    require(w.shape == (4, 3) and np.isfinite(w).all(), "invalid fit")
                    values = w.ravel()
                writer.writerow([*case.head(learner, seed), *values])
                file.flush()


def alternatives(source):
    """Every set of six. No ranking, grading, ground truth or game training here."""
    selected = plan(source)["donor_indices"]
    rows = [r["positive"] for r in archive.read(source / SOURCE)["bands"]]
    weights = []
    sets = list(combinations(range(COUNT), len(selected)))
    for ids in sets:
        w = estimate([rows[i] for i in ids])["weight"]
        weights.append(w)
    complete = np.array([w is not None for w in weights])
    return (
        sets.index(tuple(selected)),
        complete,
        np.array([w for w in weights if w is not None]),
    )


def rank(gram, goal, collection):
    """Count strictly better and tied sets separately. Never select on these scores."""
    index, complete, weights = collection
    count = np.zeros(len(complete), dtype=int)
    if complete.any():
        count[complete] = pixels.passing(
            *pixels.readings(gram, weights[:, None], goal)
        ).sum(-1)
    actual = int(count[index])
    return {
        "sets": len(count),
        "complete": int(complete.sum()),
        "approved_scenes": actual,
        "better": int((count > actual).sum()),
        "tied": int((count == actual).sum()),
        "counts": np.bincount(count, minlength=len(gram) + 1).tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("extract", "plan", "fit"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--inputs", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "plan":
        study.dump(args.out / PLAN, plan(args.source))
    elif not args.inputs:
        p.error("set --inputs to the archived Anima runs")
    elif args.stage == "extract":
        study.dump(args.out / SOURCE, extract(args.inputs, args.source))
    else:
        fit(args.out, args.source, args.inputs)
