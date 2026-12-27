"""Freeze and fit a median, a trimmed mean and a reference on fresh print sets."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from . import collection_search as search
from . import (
    decoder,
    equalize,
    marginal,
    positive,
    render,
    simulate,
    standards,
    subjects,
)

BANDS = "collections-bands.json"
PLAN = "collections-plan.json"
PARAMETERS = "collections-parameters.csv"
BLOCKS = tuple(f"batch{i}" for i in range(1, 9))
CELLS = tuple(product(BLOCKS, marginal.TINTS))
METHODS = ("exact", "median", "trim25")


def jobs(block, effect):
    start = 32 * BLOCKS.index(block)
    return [(i, effect, 2) for i in render.FOLDS["collections"][start : start + 32]]


def extract(cache):
    """Publish measurements and a receipt. Keep the images private."""
    batch = list(render.requests("collections", marginal.TINTS))
    return {
        "source": render.verify_cache(cache, batch),
        "rows": [
            [i, e, k, positive.read_one(render.load(cache, i, e, k), e)]
            for i, e, k in batch
        ],
    }


def proposals(pool, block, e, challenger, reference):
    yield "exact", [], [], reference
    for name, rule in zip(METHODS[1:], (search.ORIGINAL, challenger), strict=True):
        purchases = jobs(block, e)[: rule.cost]
        items = [pool[k] for k in purchases]
        result = search.estimate(items, rule)
        clear = [k[0] for k, r in zip(purchases, items, strict=True) if r["grade"] == 2]
        yield name, clear, list(result.measurements), result.weight


def plan(source):
    """Forecast before fitting. Only the exact control gets the standard as a teacher."""
    data = archive.read(source / BANDS)
    expected = list(render.requests("collections", marginal.TINTS))
    require(
        [tuple(r[:3]) for r in data["rows"]] == expected
        and data["source"]["renders"] == len(expected) == 512
        and all(data["source"][k] == v for k, v in render.settings().items()),
        "different set of render jobs",
    )
    pool = {(i, e, k): r for i, e, k, r in data["rows"]}
    challenger = search.locked(source)
    gram = standards.bank(archive.read(source / "color-test.json"), "test")
    goals = standards.standards(source)
    rows = []
    for j, (b, e) in enumerate(CELLS):
        for label, clear, counts, w in proposals(pool, b, e, challenger, goals[e]):
            ok, wrong, scenes = search.fast_scores(gram, goals, e, [w])
            rows.append(
                {
                    "block": b,
                    "effect": e,
                    "target": label,
                    "seed": 1680000 + j,
                    "clear": clear,
                    "counts": counts,
                    "weight": None if w is None else w.tolist(),
                    "forecast": bool(ok[0]),
                    "other": bool(wrong[0]),
                    "passing": int(scenes[0]),
                }
            )
    return {
        "source": archive.digest((source / BANDS).read_bytes()),
        "rule": search.DIGEST,
        "level": equalize.locked(source),
        "config": equalize.budget(source),
        "rows": rows,
    }


class Case(decoder.Case):
    def attempts(self):
        yield "direct", None
        yield "stock", 1680000 + CELLS.index((self.block, self.effect))


def design(record, shard=None, *, cells=CELLS, case_type=Case):
    for row in record["rows"]:
        b, e = row["block"], row["effect"]
        if shard is not None and cells[shard] != (b, e):
            continue
        w, examples = None, ()
        if row["weight"] is not None:
            w = np.array(row["weight"])
            key = archive.digest(w.astype("<f8").tobytes())
            examples = tuple(
                (i, f"balanced/{record['level']}", key) for i in range(COUNT)
            )
        yield case_type(b, e, "balanced", row["target"], examples), w


def locked(source):
    record = plan(source)
    require(record == archive.read(source / PLAN), "changed print predictions")
    return record


def fit(out, source, shard):
    record = locked(source)
    train_cases(out, record, shard, design(record, shard))


def train_cases(out, record, shard, cases):
    from ..field import fit as train

    rows = []
    for case, w in cases:
        for learner, seed in case.attempts():
            result = w
            if learner == "stock" and w is not None:
                x = equalize.fields(w, record["level"])
                result = train(
                    x, x @ w, seed=seed, width=4, release="0.20.0", **record["config"]
                )
            rows.append((case, learner, seed, result))
    (out / f"fits-{shard}.csv").write_bytes(subjects.parameters(rows))


def table(source, parts=None):
    return checked(source, parts, PARAMETERS, CELLS, list(design(locked(source))))


def checked(source, parts, filename, cells, cases):
    paths = (
        [source / filename]
        if parts is None
        else [parts / f"fits-{i}.csv" for i in range(len(cells))]
    )
    rows = decoder.validated(paths, (case for case, _ in cases))
    for (_, w), direct in zip(cases, rows[::2], strict=True):
        require(np.array_equal(direct[3], w), "different direct prediction")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("extract", "plan", "fit", "combine"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--cache", type=Path)
    p.add_argument("--parts", type=Path)
    p.add_argument("--shard", type=int, choices=range(len(CELLS)))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == "extract" and a.cache:
        study.dump(a.out / BANDS, extract(a.cache))
    elif a.stage == "plan":
        study.dump(a.out / PLAN, plan(a.source))
    elif a.stage == "fit" and a.shard is not None:
        fit(a.out, a.source, a.shard)
    elif a.stage == "combine":
        (a.out / PARAMETERS).write_bytes(subjects.parameters(table(a.source, a.parts)))
    else:
        p.error("extract needs --cache. fit needs --shard")
