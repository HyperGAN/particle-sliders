"""Count predictions on subsets of the 30 previous sepia collections."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import collection_search as search
from . import sepia, simulate, standards


def evaluate(source):
    sets = list(sepia.previous(source))
    earlier = sepia.inputs(source)
    sets.extend(
        [[a[3] for a in earlier[j : j + 32]] for j in range(0, len(earlier), 32)]
    )
    require(
        len(sets) == 30 and all(len(x) == 32 for x in sets),
        "missing earlier collection",
    )
    goals = standards.standards(source)
    grams = [
        standards.bank(archive.read(source / (k + ".json")), b)
        for k, b in (
            ("color-test", "test"),
            ("confirm-test", "heldout"),
            ("subjects-test", "subjects"),
        )
    ]
    rows = []
    for n in (32, 24, 20, 16, 12, 8):
        rng = np.random.default_rng(808)
        samples = [
            search.bands([k[i] for i in rng.permutation(32)[:n]])
            for _ in range(1 if n == 32 else 16)
            for k in sets
        ]
        for name in ("median", "trim10", "mean", "trim25"):
            raw = [search.knots(z, name) for z in samples]
            for factor in (1.0, 1.05, 1.10):
                for keep in (1.0, 0.75, 0.5) if name == "trim10" else (1.0,):
                    weights = []
                    for x in raw:
                        if x is None:
                            weights.append(None)
                            continue
                        points = x if keep == 1 else x.mean(0) + keep * (x - x.mean(0))
                        weights.append(sepia.adjust(points, factor))
                    a, b, c = [
                        search.fast_scores(g, goals, "sepia", weights)[0] for g in grams
                    ]
                    rows.append(
                        {
                            "price": n,
                            "statistic": name,
                            "factor": factor,
                            "keep": keep,
                            "total": len(samples),
                            "first": int(a.sum()),
                            "joint": int((b & c).sum()),
                        }
                    )
    return {"collections": len(sets), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    study.dump(args.out / "capped-sweep.json", evaluate(args.source))
