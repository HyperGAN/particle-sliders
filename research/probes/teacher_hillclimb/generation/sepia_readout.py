"""Evaluate each new sepia collection once, with paired first fits."""

import argparse
from math import comb
from pathlib import Path

import numpy as np

from .. import study
from ..archive import require
from ..summarize import paired
from . import collections_review as earlier
from . import readout, sepia, simulate
from .stream_readout import loss_bound

PANELS = {
    k: readout.Panel(f"sepia-{k}", k, sepia.CELLS, sepia.table) for k in earlier.FOLDS
}
PAIRS = (
    ("corrected", "median"),
    ("short_corrected", "median"),
    ("short_corrected", "corrected"),
    ("trim", "median"),
    ("blue", "median"),
    ("corrected", "trim"),
    ("corrected", "blue"),
    ("short_corrected", "short_median"),
)


def improvement(a, b, *, minimum=12, net=4):
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    diff = paired((a - b)[None, :])
    n = diff["wins"] + diff["losses"]
    p = sum(comb(n, i) for i in range(diff["wins"], n + 1)) / 2**n
    return {
        **diff,
        "one_sided": p,
        "loss_upper_pp": loss_bound(diff["losses"], len(a)),
        "improved": bool(a.sum() >= minimum and a.sum() - b.sum() >= net and p <= 0.05),
    }


def screen(proposed, baseline, a, b, *, tolerance=1, minimum=15):
    predicted = int(proposed.sum() - baseline.sum())
    gain = int(a.sum() - b.sum())
    correct = [int((x == y).sum()) for x, y in ((proposed, a), (baseline, b))]
    return {
        "gain": predicted,
        "correct": correct,
        "matched": predicted > 0
        and abs(predicted - gain) <= tolerance
        and min(correct) >= minimum,
    }


def joint(grouped, metric):
    return np.min(
        np.array([[r[metric] for r in group] for group in grouped], dtype=int),
        axis=0,
    )


def by_method(records, plan, method, blocks=sepia.BLOCKS):
    inputs = [r for r in plan["rows"] if r["target"] == method]
    require(tuple(r["block"] for r in inputs) == blocks, "unexpected forecast order")
    trial = {"fast": np.array([r["forecast"] for r in inputs], dtype=int)}
    result = {
        "renders": sum(r["renders"] for r in inputs),
        "missing": sum(r["weight"] is None for r in inputs),
        "fast": int(trial["fast"].sum()),
    }
    for learner in ("direct", "stock"):
        grouped = []
        for rows in records.values():
            subset = [
                r for r in rows if r["target"] == method and r["learner"] == learner
            ]
            require(
                tuple(r["block"] for r in subset) == blocks
                and all(
                    r["seed"] == ("" if learner == "direct" else str(x["seed"]))
                    for r, x in zip(subset, inputs, strict=True)
                ),
                "unpaired outcome",
            )
            grouped.append(subset)

        passed = joint(grouped, "visible")
        continuous = joint(grouped, "continuous")
        trial[learner] = passed
        result[learner] = {
            "banks": {
                k: earlier.measure(v) for k, v in zip(records, grouped, strict=True)
            },
            "joint": int(passed.sum()),
            "continuous": int(continuous.sum()),
            "wrong": sum(int(x["other"] > 0) for g in grouped for x in g),
            "fast_errors": int((passed != trial["fast"]).sum()),
            "flips_on_display": int((passed != continuous).sum()),
        }
        if learner == "direct":
            trial["continuous"] = continuous
    result["direct_errors"] = int((trial["direct"] != trial["stock"]).sum())
    result["continuous_errors"] = int((trial["continuous"] != trial["stock"]).sum())
    return result, trial


def decisions(table, counts, doses, learner):
    exact = counts["exact"][learner]
    controls = doses and exact["joint"] == len(sepia.BLOCKS) and not exact["wrong"]
    tests = {}
    for a, b in PAIRS:
        x, y = table[a][learner], table[b][learner]
        tests[a + "/" + b] = {
            **improvement(x, y),
            "controls": controls
            and not counts[a][learner]["wrong"]
            and not counts[b][learner]["wrong"],
            "screen": screen(table[a]["fast"], table[b]["fast"], x, y),
        }
    standard, short = (tests[a + "/median"] for a in ("corrected", "short_corrected"))
    win = standard["improved"] and standard["controls"]
    saved = (
        win
        and short["improved"]
        and short["controls"]
        and 4 * counts["short_corrected"]["renders"] <= 3 * counts["median"]["renders"]
    )
    return {
        "tests": tests,
        "fixed_price": win,
        "fewer": saved,
        "forecast_fixed": win and standard["screen"]["matched"],
        "forecast_fewer": saved and short["screen"]["matched"],
    }


def evaluate(out, source, parts=None):
    plan = sepia.locked(source)
    records, checks = earlier.score_banks(out, source, parts, PANELS)
    doses = all(
        report["sepia"][str(k)]["working"] == (k == 1)
        for report in checks.values()
        for k in readout.DOSES
    )
    counts, table = {}, {}
    for method in ("exact", *sepia.RULES):
        counts[method], table[method] = by_method(records, plan, method)
    return {
        "counts": counts,
        "doses": doses,
        **{k: decisions(table, counts, doses, k) for k in ("direct", "stock")},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("measure", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--fold", choices=PANELS)
    p.add_argument("--shard", type=int, choices=range(len(sepia.CELLS)))
    a = p.parse_args()
    if a.stage == "evaluate":
        a.out.mkdir(parents=True, exist_ok=True)
        report = evaluate(a.out, a.source, a.parts)
        study.dump(a.out / "sepia.json", report)
        for m, v in report["counts"].items():
            print(m, v["fast"], v["direct"]["joint"], v["stock"]["joint"])
    elif a.fold and a.cache and a.shard is not None:
        folder = a.out / a.fold
        folder.mkdir(parents=True, exist_ok=True)
        readout.measure(folder, a.source, a.cache, a.shard, design=PANELS[a.fold])
    else:
        p.error("measure requires --cache, --fold, --shard")
