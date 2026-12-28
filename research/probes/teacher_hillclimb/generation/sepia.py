"""Test the sepia correction on new subjects with fixed render budgets."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import collection_search as search
from . import collections_trial as earlier
from . import color, decoder, equalize, positive, render, simulate, standards, subjects

BLOCKS = tuple(f"sepia{i + 1}" for i in range(16))
CELLS = tuple((b, "sepia") for b in BLOCKS)
RULES = {
    "median": (32, "median", 1.0),
    "trim": (32, "trim10", 1.0),
    "blue": (32, "median", 1.05),
    "corrected": (32, "trim10", 1.05),
    "short_median": (24, "median", 1.0),
    "short_corrected": (24, "trim10", 1.05),
}
BANDS = "sepia-bands.json"
PLAN = "sepia-plan.json"
PARAMETERS = "sepia-parameters.csv"
DEV = "sepia-search.json"
FROZEN = "eed7e458ceda134df10388f70691b217c634fe4427edc459200ddebc4e1941a7"


def adjust(knots, amount, *, both=True):
    if knots is None:
        return None
    points = np.array(knots, dtype=float, copy=True)
    require(
        points.shape == (2, 3) and np.isfinite(points).all() and 1 <= amount <= 1.25,
        "invalid chroma or adjustment",
    )
    points[0 if both else 1 :, 2] *= amount
    return color.curve(points)


def estimate(items, method="corrected"):
    n, stat, factor = RULES[method]
    require(len(items) == n, "wrong number of paid examples")
    bands = search.bands([r for r in items if r is not None])
    w = adjust(search.knots(bands, stat), factor)
    return positive.Print(n, tuple(map(len, bands)), w)


def collect(render_one, method="corrected"):
    """A fresh positive per call. A failed attempt returns None and still counts."""
    items = []
    for i in range(RULES[method][0]):
        rgb = render_one(i)
        items.append(None if rgb is None else positive.read_one(rgb, "sepia"))
    return estimate(items, method)


def previous(source):
    for dev in (True, False):
        for b, e, lookup in positive.catalog(source, dev):
            if e == "sepia":
                yield [lookup[k] for k in positive.jobs(b, e, "suffix")]
    data = archive.read(source / earlier.BANDS)
    pool = {(i, e, k): r for i, e, k, r in data["rows"]}
    for b in earlier.BLOCKS:
        yield [pool[k] for k in earlier.jobs(b, "sepia")]


def sweep(source):
    """Development includes all old test banks. Fit no additional games here."""
    sets = list(previous(source))
    require(
        len(sets) == 14 and all(len(x) == 32 for x in sets), "missing earlier donors"
    )
    grams = [
        standards.bank(archive.read(source / (name + ".json")), fold)
        for name, fold in (
            ("color-test", "test"),
            ("confirm-test", "heldout"),
            ("subjects-test", "subjects"),
        )
    ]
    goals = standards.standards(source)
    rng = np.random.default_rng(1)
    rows = []
    for n in (32, 24, 16, 12, 8):
        samples = [
            search.bands([q[i] for i in rng.permutation(32)[:n]])
            for _ in range(1 if n == 32 else 16)
            for q in sets
        ]
        for stat in ("median", "trim25", "trim10", "mean"):
            raw = [search.knots(v, stat) for v in samples]
            for amount in (1, 1.05, 1.1, 1.15, 1.2, 1.25):
                for both in (False, True):
                    if amount == 1 and both:
                        continue
                    w = [adjust(x, amount, both=both) for x in raw]
                    scores = [search.fast_scores(g, goals, "sepia", w) for g in grams]
                    first, left, right = scores
                    rows.append(
                        {
                            "n": n,
                            "statistic": stat,
                            "factor": amount,
                            "both": both,
                            "attempts": len(samples),
                            "first": int(first[0].sum()),
                            "joint": int((left[0] & right[0]).sum()),
                            "wrong": int((first[1] | left[1] | right[1]).sum()),
                            "scenes": [int(s[2].sum()) for s in scores],
                        }
                    )
    best = max(
        (r for r in rows if r["n"] == 32 and r["joint"] == 14 and not r["wrong"]),
        key=lambda r: r["scenes"][0],
    )
    require(
        best["both"] and (32, best["statistic"], best["factor"]) == RULES["corrected"],
        "different correction selected",
    )
    return {"collections": len(sets), "best": best, "rows": rows}


def extract(cache, fold="sepia"):
    jobs = list(render.requests(fold, ("sepia",)))
    return {
        "source": render.verify_cache(cache, jobs),
        "rows": [
            [i, e, k, positive.read_one(render.load(cache, i, e, k), e)]
            for i, e, k in jobs
        ],
    }


def inputs(source):
    path = source / BANDS
    require(archive.digest(path.read_bytes()) == FROZEN, "changed print measurements")
    data = archive.read(path)
    require(
        [tuple(x[:3]) for x in data["rows"]]
        == list(render.requests("sepia", ("sepia",)))
        and data["source"]["renders"] == 512
        and all(data["source"][k] == v for k, v in render.settings().items()),
        "changed renders",
    )
    return data["rows"]


def plan(source):
    return purchases(source, inputs(source), CELLS, RULES, 32, 2320000, FROZEN)


def purchases(source, donors, cells, methods, width, first_seed, digest):
    """Buy only the paid prefix from each collection and record first-bank predictions."""
    require(
        len(donors) == len(cells) * width
        and all(RULES[k][0] <= width for k in methods),
        "invalid purchase size",
    )
    rows = []
    goals = standards.standards(source)
    bank = standards.bank(archive.read(source / "color-test.json"), "test")
    for j, (block, e) in enumerate(cells):
        for method in ("exact", *methods):
            count = 0
            w = goals[e]
            observed = ()
            if method != "exact":
                count = RULES[method][0]
                entries = [r[3] for r in donors[j * width : j * width + count]]
                item = estimate(entries, method)
                observed, w = item.measurements, item.weight
            good, wrong, passing = search.fast_scores(bank, goals, e, [w])
            rows.append(
                {
                    "block": block,
                    "effect": e,
                    "target": method,
                    "seed": first_seed + j,
                    "renders": count,
                    "measurements": list(observed),
                    "weight": None if w is None else w.tolist(),
                    "forecast": bool(good[0]),
                    "wrong": bool(wrong[0]),
                    "scenes": int(passing[0]),
                }
            )
    return {
        "bands": digest,
        "level": equalize.locked(source),
        "config": equalize.budget(source),
        "rows": rows,
    }


class Case(decoder.Case):
    def attempts(self):
        yield "direct", None
        yield "stock", 2320000 + BLOCKS.index(self.block)


def locked(source):
    saved = archive.read(source / PLAN)
    require(saved == plan(source), "changed plan or forecasts")
    return saved


def design(record, shard=None):
    return earlier.design(record, shard, cells=CELLS, case_type=Case)


def table(source, parts=None):
    return earlier.checked(
        source, parts, PARAMETERS, CELLS, list(design(locked(source)))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("sweep", "extract", "plan", "fit", "combine"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--cache", type=Path)
    p.add_argument("--parts", type=Path)
    p.add_argument("--shard", type=int, choices=range(len(CELLS)))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.stage == "sweep":
        study.dump(a.out / DEV, sweep(a.source))
    elif a.stage == "extract" and a.cache:
        study.dump(a.out / BANDS, extract(a.cache))
    elif a.stage == "plan":
        study.dump(a.out / PLAN, plan(a.source))
    elif a.stage == "fit" and a.shard is not None:
        record = locked(a.source)
        earlier.train_cases(a.out, record, a.shard, design(record, a.shard))
    elif a.stage == "combine" and a.parts:
        (a.out / PARAMETERS).write_bytes(subjects.parameters(table(a.source, a.parts)))
    else:
        p.error("need --cache for extract, --shard for fit, --parts for combine")
