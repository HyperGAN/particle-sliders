"""Keep the requested shade, the selection rule and the price separate."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from . import collection_search as search
from . import (
    decoder,
    equalize,
    positive,
    presets,
    render,
    simulate,
    subjects,
)

NAMES = tuple(render.SHADES)
ARMS = ("specific", "all", "crossed")
PAID = "paid"
CONTROL = "control"
FILES = {
    PAID: ("shade-inputs.json", "shade-plan.json", "shade-parameters.csv"),
    CONTROL: ("shade-reference.json", "shade-controls.json", "shade-ceiling.csv"),
}
PLAN_SHA = {
    PAID: "ab5263f2bc9d0084a91f5aec8f22bd8d72493cb75fa0cf9791730c2f5fce4e40",
    CONTROL: "d06c45ff7155597bb156fdae1244a01cdc24ea17afd3fac07e29fc4714cc4b1e",
}


def family(name):
    return "sepia" if NAMES.index(name) < 4 else "cyan"


def other(name):
    return NAMES[NAMES.index(name) ^ 1]


def jobs(split):
    subjects = render.FOLDS["shades"]
    ids = subjects[:COUNT] if split == PAID else subjects[COUNT:]
    return [(i, e, 0) for i in ids for e in NAMES]


def extract(cache, split):
    batch = jobs(split)
    return {
        "source": render.verify_cache(cache, batch),
        "rows": [
            [i, e, k, positive.read_one(render.load(cache, i, e, k), family(e))]
            for i, e, k in batch
        ],
    }


def proposals(data, split, rule):
    rows = data["rows"]
    require(
        [tuple(row[:3]) for row in rows] == jobs(split)
        and data["source"]["renders"] == COUNT * len(NAMES)
        and all(data["source"][k] == v for k, v in render.settings().items()),
        "different render jobs",
    )
    items = {e: [q[3] for q in rows if q[1] == e] for e in NAMES}
    for index, e in enumerate(NAMES):
        for method in ARMS if split == PAID else ("exact",):
            donor = other(e) if method == "crossed" else e
            group = items[donor]
            kept = [
                i for i, r in enumerate(group) if method == "all" or r["grade"] == 2
            ]
            if method == "all":
                # Preserve every color measurement, including weak or non-prints.
                group = [dict(r, grade=2) for r in group]
            result = search.estimate(group, rule)
            yield {
                "effect": e,
                "donor": donor,
                "arm": method,
                "eligible": kept,
                "measurements": list(result.measurements),
                "seed": 1950000 + index,
                "weight": None if result.weight is None else result.weight.tolist(),
            }


def plan(source, split):
    path = source / FILES[split][0]
    rule = search.locked(source) if split == PAID else search.ORIGINAL
    rule = replace(rule, cost=COUNT)
    require(rule.keep == 1, "unexpected adjustment")
    return {
        "inputs": archive.digest(path.read_bytes()),
        "method": rule.statistic,
        "level": equalize.locked(source),
        "config": equalize.budget(source),
        "rows": list(proposals(archive.read(path), split, rule)),
    }


def locked(source, split):
    path = source / FILES[split][1]
    record = plan(source, split)
    require(
        archive.digest(path.read_bytes()) == PLAN_SHA[split]
        and archive.read(path) == record,
        "different shade plan",
    )
    return record


class Case(decoder.Case):
    def attempts(self):
        yield "direct", None
        yield "stock", 1950000 + NAMES.index(self.effect)


def design(plan):
    for row in plan["rows"]:
        e = row["effect"]
        w, examples = None, ()
        if row["weight"] is not None:
            w = np.asarray(row["weight"], dtype=np.float64)
            key = archive.digest(w.astype("<f8").tobytes())
            examples = tuple(
                (i, f"balanced/{plan['level']}", key) for i in range(COUNT)
            )
        case = Case("shade", e, "balanced", row["arm"], examples)
        require(list(case.attempts())[1][1] == row["seed"], "different training seed")
        yield case, w


def fit(out, source, split):
    train_plan(out / FILES[split][2], locked(source, split))


def train_plan(path, record, *, fields=equalize.fields):
    from ..field import fit as train

    rows = []
    for case, w in design(record):
        for method, seed in case.attempts():
            result = w
            if w is not None and method == "stock":
                x = fields(w, record["level"])
                result = train(
                    x, x @ w, seed=seed, width=4, release="0.20.0", **record["config"]
                )
            rows.append((case, method, seed, result))
    path.write_bytes(subjects.parameters(rows))


def fitted(source, split):
    return read_plan(source / FILES[split][2], locked(source, split))


def read_plan(path, record):
    expected = list(design(record))
    table = decoder.validated([path], (c for c, _ in expected))
    for (_, w), direct in zip(expected, table[::2], strict=True):
        require(np.array_equal(w, direct[3]), "different supplied filter")
    return {(c.effect, c.target, k): w for c, k, _, w in table}


def paid(source):
    """Do not read reference images or controls for visual comparisons."""
    maps = presets.locked(source)
    result = fitted(source, PAID)
    for e in NAMES:
        for k in presets.METHODS:
            result[e, "preset", k] = maps[family(e), k]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("extract", "plan", "fit"))
    p.add_argument("split", choices=FILES)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--cache", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    inputs, planned, _ = FILES[a.split]
    if a.operation == "extract" and a.cache:
        study.dump(a.out / inputs, extract(a.cache, a.split))
    elif a.operation == "plan":
        study.dump(a.out / planned, plan(a.source, a.split))
    elif a.operation == "fit":
        fit(a.out, a.source, a.split)
    else:
        p.error("extract needs --cache")
