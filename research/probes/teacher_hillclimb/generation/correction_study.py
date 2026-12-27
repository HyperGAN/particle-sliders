"""Freeze individual inspection orders before training and check them on completed panels."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from . import corrections, simulate, stock, units, votes
from . import length_forecast as lf
from . import recovery as r
from . import recovery_readout as rr

FILE = "corrections-plan.json"
RULES = ("calibration", "direct", "none")


def forecasts(source):
    require(
        archive.digest((source / lf.FILE).read_bytes()) == lf.FROZEN, "new forecast"
    )
    data = {k: {a: [] for a in r.ARMS[k]} for k in r.PANELS}
    for x, y in zip(
        lf.plan(source), votes.records(source / lf.FILE, lf.COLUMNS), strict=True
    ):
        require([x[c] for c in stock.HEAD] == y[:-2], "wrong forecast")
        agree = int(x["pilot"]) + int(y[-2]) + int(y[-1])
        data[x["panel"]][x["arm"]].append(
            {
                "calibration": 0 if agree == 0 else 1 if agree == 4 else -1,
                "direct": int(x["direct"]),
                "none": 0,
                "complete": int(x["teachers"]) == COUNT,
                "seed": int(x["seed"]),
            }
        )
    return data


def schedule(source):
    info = forecasts(source)
    for i, panel in enumerate(r.PANELS):
        other = [
            arm for arm in r.ARMS[panel] if not arm.endswith("clean") and arm != "paid"
        ]
        n = r.N[panel] * len(r.CELLS[panel])
        effects = len({e for _, e in r.CELLS[panel]})
        for j, arm in enumerate(other):
            seed = 1240000 + 100 * i + 10 * j
            rows = [info[panel][a] for a in ("paid", arm)]

            def values(key, rows=rows):
                return np.array([[x[key] for x in batch] for batch in rows])

            keys = values("seed")
            require(
                keys.shape == (2, n)
                and np.array_equal(*keys)
                and len(set(keys[0])) == n,
                "unpaired",
            )
            mask = values("complete")
            for method in RULES:
                selection = corrections.design(values(method), seed=seed, complete=mask)
                raw = asdict(selection)
                raw["predictions"] = raw["predictions"].tolist()
                record = {
                    "requests": n,
                    "seed": seed,
                    "available": int(mask.sum()),
                    "priority": len(selection.priority),
                    "groups": [len(g) for g in selection.groups],
                    "calibration": len(units.SEEDS)
                    * effects
                    * (1 + int(arm == "fixed_paid"))
                    if method == "calibration"
                    else 0,
                    "sha256": archive.digest(repr(raw).encode()),
                }
                yield f"{panel}/{arm}/{method}", record, selection


def plan(out, source):
    study.dump(out / FILE, {k: v for k, v, _ in schedule(source)})


def evaluate(out, source):
    jobs = list(schedule(source))
    require(
        {k: v for k, v, _ in jobs} == archive.read(source / FILE),
        "different audit orders",
    )
    actual = {k: {a: [] for a in r.ARMS[k]} for k in r.PANELS}
    rows = votes.records(source / "recovery.csv", [*stock.HEAD, *rr.METRICS])
    for info, row in zip(lf.plan(source), rows, strict=True):
        require(
            [info[k] for k in stock.HEAD] == row[: len(stock.HEAD)], "different fit"
        )
        actual[info["panel"]][info["arm"]].append(
            int(row[len(stock.HEAD) + rr.METRICS.index("joint")])
        )
    results = {}
    for key, counts, selection in jobs:
        panel, arm, _ = key.split("/")
        observed = [actual[panel][a] for a in ("paid", arm)]
        result = corrections.run(
            selection, lambda a, i, observed=observed: observed[a][i]
        )
        full = 100 * (sum(observed[0]) - sum(observed[1])) / counts["requests"]
        total = result["fits"] + counts["calibration"]
        error = result["estimate_pp"] - full
        available = counts["available"]
        results[key] = {
            **result,
            "with_calibration": total,
            "complete_cost": available,
            "actual_pp": full,
            "error_pp": error,
            "covered": result["interval_pp"][0] <= full <= result["interval_pp"][1],
            "inexpensive": 4 * total <= 3 * available and abs(error) <= 5,
        }
    study.dump(out / "corrections.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (plan if args.stage == "plan" else evaluate)(args.out, args.source)
