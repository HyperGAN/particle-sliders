"""Exploratory ridge-only replay of cross-scene print transfer at raw strength."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive
from ..archive import require
from ..policy import COUNT
from ..study import dump
from . import color, decoder, prints, readout, render, simulate, standards

TINTS = ("sepia", "cyan")
CELLS = tuple((b, e) for b in prints.BLOCKS for e in TINTS)
OLD = ("palette", "rotate")
NEW = ("mean", "mean_neutral", "shared")
TEST = "marginal-test.json"


def average(off, examples):
    """Cap the residual ratio separately for each donor before averaging."""
    require(off.shape == examples.shape and len(off) == COUNT, "need 16 pairs")
    return np.stack(
        [
            np.mean(
                [color.transport(x, y) for j, y in enumerate(examples) if j != i],
                axis=0,
            )
            for i, x in enumerate(off)
        ]
    )


def controls(source):
    """Verify the original fit order and all published pixel receipts."""
    goals = standards.standards(source)
    rows = decoder.table(source)
    panel, values = readout.collect(source, rows, goals)
    choices, old = {}, {}
    for i, (case, learner, _, w) in enumerate(rows):
        key = case.block, case.effect
        if (
            key in CELLS
            and learner == "fast"
            and case.arm == "visual_agreement"
            and case.target in OLD
        ):
            require(
                case.complete and choices.setdefault(key, case.choices) == case.choices,
                "different teachers",
            )
            old[*key, case.target] = w, values[str(i)]
    require(len(old) == len(CELLS) * len(OLD), "missing controls")
    return goals, panel, choices, old


def linkage(source):
    return {
        f: archive.digest((source / f).read_bytes())
        for f in (
            "print-source.json",
            "print-choices.csv",
            "color-test.json",
            "color-parameters.csv",
        )
    }


def measure(out, source, cache):
    prints.verify(source)
    jobs = [j for b in prints.BLOCKS for j in prints.jobs(b)]
    require(
        render.verify_cache(cache, jobs) == archive.read(source / "print-source.json"),
        "different training images",
    )
    goals, panel, choices, old = controls(source)
    exports = {}
    for b, e in CELLS:
        pairs = choices[b, e]
        off = color.area_fields(cache, [(i, "off", 0) for i, _ in pairs])
        on = color.area_fields(cache, [(i, e, k) for i, k in pairs])
        x = color.inputs(off)
        for t in OLD:
            check = color.linear(x, color.targets(off, on, t))
            require(
                np.allclose(check, old[b, e, t][0], atol=1e-10, rtol=1e-10),
                "different control fit",
            )
        for t, y in (
            ("mean", average(off, on)),
            ("mean_neutral", average(off, off)),
            ("shared", color.shared(off, on)),
        ):
            exports[f"{b}/{e}/{t}"] = e, color.linear(x, y)
    observed, values = standards.observe(cache, "test", goals, exports)
    require(
        observed == {k: v for k, v in panel.items() if k != "receipts"},
        "different test bank",
    )
    dump(
        out / TEST,
        {
            "source": linkage(source),
            "weights": {k: w.tolist() for k, (_, w) in exports.items()},
            "moments": values,
            "receipt": readout.receipt(exports, goals, values, panel),
        },
    )


def report(cells):
    def totals(keys):
        result = {}
        for t in (*OLD, *NEW):
            scores = [cells[k][t] for k in keys]
            result[t] = {
                "fits": len(scores),
                "working": sum(r["working"] for r in scores),
                "passing": sum(r["passing"] for r in scores),
                "other": sum(len(r["wrong"]) for r in scores),
            }
        return result

    all_fits = totals(cells)
    styles = {e: totals([f"{b}/{e}" for b in prints.BLOCKS]) for e in TINTS}
    m = all_fits["mean"]
    checks = {
        "three_of_four": m["working"] >= 3,
        "both_tints": all(s["mean"]["working"] > 0 for s in styles.values()),
        "more_fits": all(
            m["working"] > all_fits[t]["working"] for t in (*OLD, "mean_neutral")
        ),
        "more_scenes": all(m["passing"] > all_fits[t]["passing"] for t in OLD),
        "beats_neutral_each_tint": all(
            s["mean"]["passing"] > s["mean_neutral"]["passing"] for s in styles.values()
        ),
        "no_wrong_style": m["other"] == 0,
    }
    return {
        "cells": cells,
        "styles": styles,
        "overall": all_fits,
        "checks": checks,
        "passes": all(checks.values()),
    }


def evaluate(source, measurement=None):
    goals, panel, _, trials = controls(source)
    gram = standards.bank(panel, "test")
    data = archive.read(measurement or source / TEST)
    require(data["source"] == linkage(source), "different source")
    exports = {}
    for b, e in CELLS:
        for t in NEW:
            k = f"{b}/{e}/{t}"
            w = np.asarray(data["weights"][k], dtype=float)
            values = np.asarray(data["moments"][k])
            require(w.shape == (4, 3) and np.isfinite(w).all(), "invalid fit")
            require(
                values.shape == (64, 2) and np.issubdtype(values.dtype, np.integer),
                "invalid moments",
            )
            exports[k] = e, w
            trials[b, e, t] = w, values
    require(
        exports.keys() == data["weights"].keys() == data["moments"].keys()
        and readout.receipt(exports, goals, data["moments"], panel) == data["receipt"],
        "stale measurements",
    )
    cells = {}
    for (b, e, t), (w, v) in trials.items():
        cells.setdefault(f"{b}/{e}", {})[t] = {
            **standards.visible(panel, e, v),
            "wrong": standards.wrong(gram, goals, e, w),
        }
    return report(cells)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("measure", "evaluate"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--measurement", type=Path)
    args = parser.parse_args(argv)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "measure":
        if not args.cache:
            parser.error("provide --cache")
        measure(args.out, args.source, args.cache)
    else:
        dump(args.out / "marginal.json", evaluate(args.source, args.measurement))


if __name__ == "__main__":
    main()
