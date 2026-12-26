"""Compute paired comparisons on whole requests. Fail closed on missing arms."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .archive import require
from .policy import COUNT
from .study import ARMS, EXTRA, dump, seeds
from .toy import CAP, FAMILIES, N_GROUP

SAMPLES = 10000
SCENES = 16 * N_GROUP


def paired(delta, *, quantiles=(0.025, 0.975)):
    """Independent requests within each family, fixed equal family weights."""
    rng = np.random.default_rng(20261226)
    draws = np.zeros(SAMPLES)
    for group in delta:
        take = rng.integers(len(group), size=(SAMPLES, len(group)))
        draws += group[take].mean(1) / len(delta)
    lo, hi = np.quantile(draws, quantiles)
    return {
        "difference_pp": round(float(delta.mean() * 100), 3),
        "interval_pp": [round(float(x * 100), 3) for x in (lo, hi)],
        "wins": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
        "ties": int((delta == 0).sum()),
    }


def summary(panel):
    fitted = [row for row in panel if row["teachers"] == COUNT]

    def rate(k, n=1, rows=panel):
        return (
            round(100 * sum(r[k] for r in rows) / (n * len(rows)), 3) if rows else None
        )

    return {
        "attempts": len(panel),
        "working": sum(r["working"] for r in panel),
        "working_pct": rate("working"),
        "scene_pct": rate("scenes", SCENES),
        "damage_pct_fitted": rate("damage", SCENES, fitted),
        "nominal_pct": rate("nominal"),
        "underfilled": len(panel) - len(fitted),
    }


def report(directory, stage, subset=False):
    arms = (*ARMS, *EXTRA) if stage == "test" else ARMS
    data = {arm: [] for arm in arms}
    within = {}
    spent = []
    for i, family in enumerate(FAMILIES):
        path = directory / f"{stage}-{family.name}.csv"
        with path.open() as file:
            rows = list(csv.DictReader(file))
        expected = [(s, arm) for s in seeds(i, stage) for arm in arms]
        require(
            [(int(r["seed"]), r["arm"]) for r in rows] == expected,
            "missing or duplicate request",
        )
        local = {arm: [] for arm in arms}
        for record in rows:
            arm = record.pop("arm")
            alpha = float(record.pop("alpha"))
            r = {k: int(v) for k, v in record.items()}
            require(
                0 <= r["teachers"] <= COUNT and 0 <= r["spent"] <= CAP, "invalid budget"
            )
            require(r["nominal"] in (0, 1) and r["working"] in (0, 1), "invalid pass")
            require(
                0 <= r["scenes"] <= SCENES and 0 <= r["damage"] <= SCENES - r["scenes"],
                "bad counts",
            )
            if r["teachers"] < COUNT:
                require(
                    alpha == r["scenes"] == r["working"] == r["nominal"] == 0,
                    "credited missing fit",
                )
            if subset and r["seed"] not in seeds(i, "stock"):
                continue
            local[arm].append(r)
        for group in zip(*list(local.values())[1:], strict=True):
            require(len({r["spent"] for r in group}) == 1, "unequal collection")
            spent.append(group[0]["spent"])
        within[family.name] = {a: summary(v) for a, v in local.items()}
        for arm in arms:
            data[arm].extend(local[arm])
    matrix = {
        a: np.array([r["working"] for r in rows]).reshape(len(FAMILIES), -1)
        for a, rows in data.items()
    }
    compare = {
        f"{a}-{b}": paired(matrix[a] - matrix[b])
        for a, b in [
            ("case", "sequential"),
            ("free", "sequential"),
            ("free", "case"),
            ("review", "sequential"),
            ("review", "case"),
            ("review", "free"),
        ]
    }
    ceilings = matrix["clean"].mean(1)
    free_ok = (
        compare["free-sequential"]["difference_pp"] >= 5
        and min(compare[c]["interval_pp"][0] for c in ("free-sequential", "free-case"))
        > 0
        and (matrix["free"] - matrix["sequential"]).mean(1).min() >= -0.05
        and np.min(ceilings) >= 0.95
    )
    return {
        "scenes_generated": sum(spent),
        "renders": sum(spent) * 4,
        "primary_gate": bool(free_ok) if stage == "test" and not subset else None,
        "clean_floor_by_family": dict(
            zip(within, (ceilings >= 0.95).tolist(), strict=True)
        ),
        "overall": {a: summary(rows) for a, rows in data.items()},
        "paired": compare,
        "families": within,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("test", "stock"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = report(args.directory, args.stage)
    if args.stage == "stock":
        result["same_seeds_fast"] = report(args.directory, "test", subset=True)
    dump(args.directory / f"{args.stage}.json", result)
    print(result["overall"], result["paired"])
