"""Separate faithful recovery of a teacher from fidelity to the requested print."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from . import chroma_chart as chart
from . import color, confirm, equalize, readout, simulate, standards, votes

PANEL = readout.Panel("chroma", "heldout", confirm.CELLS, chart.table)
ARMS = chart.FIT + chart.CHEAP


def faithful(gram, w, goal):
    if w is None or goal is None:
        return {"working": False, "passing": 0, "mse": None}
    gain, spill = pixels.readings(gram, w, goal)
    return {
        **color.summary(pixels.passing(gain, spill)),
        "mse": float(np.mean((gain - 1) ** 2 + spill**2)),
    }


def inspect(source, rows, gram):
    """Match every external-reference score with the map actually taught."""
    goals = chart.targets(source)
    direct = {
        (r[0], r[1], r[3]): r[len(chart.decoder.HEAD) :]
        for r in votes.records(source / "positive.csv", readout.OUTCOMES)
        if r[2] == "positive"
    }
    residuals = []
    for (case, kind, seed, w), r in zip(chart.table(source), rows, strict=True):
        key = case.block, case.effect, case.target
        require(
            case.head(kind, seed) == [r[k] for k in chart.decoder.HEAD],
            "different fitted curve",
        )
        if case.arm == "direct" and case.target != "exact":
            require(
                [str(r[k]) for k in readout.MEASURES] == direct[key],
                "different result for the same direct map",
            )
        residuals.append(faithful(gram, w, goals[key]))
    return residuals


def report(rows, residuals):
    groups = {}
    for t in chart.TARGETS:
        scores = {}
        for arm in ARMS:
            pairs = [
                (r, f)
                for r, f in zip(rows, residuals, strict=True)
                if (r["arm"], r["target"]) == (arm, t)
            ]
            require(len(pairs) == 12, "incomplete chart fits")
            errors = [f["mse"] for _, f in pairs if f["mse"] is not None]
            scores[arm] = {
                **readout.totals([r for r, _ in pairs]),
                "faithful": sum(int(f["working"]) for _, f in pairs),
                "mean_mse": float(np.mean(errors)) if errors else None,
            }
            if arm == "direct":
                unique = {}
                for r, _ in pairs:
                    passed = r["visible"]
                    require(
                        unique.setdefault(r["block"], passed) == passed,
                        "direct result changed across matched seeds",
                    )
                require(len(unique) == len(confirm.BLOCKS), "missing direct collection")
                scores[arm]["collections"] = len(unique)
                scores[arm]["collections_passing"] = sum(unique.values())
        groups[t] = {
            "scores": scores,
            "balanced_against": {
                a: readout.compare(rows, ("balanced", t), (a, t))
                for a in ("original", *chart.CHEAP)
            },
        }
    diff = [g["balanced_against"]["transfer"] for g in groups.values()]
    wins, losses = (sum(d[k] for d in diff) for k in ("wins", "losses"))
    wrong = sum(
        g["scores"][a]["other"]
        for g in groups.values()
        for a in ("balanced", "transfer")
    )
    n = sum(g["scores"]["balanced"]["requests"] for g in groups.values())
    return {
        "targets": groups,
        "forecast": {
            "comparisons": n,
            "balanced_only": wins,
            "transfer_only": losses,
            "wrong": wrong,
            "passes": 10 * (wins + losses) <= n
            and 20 * abs(wins - losses) <= n
            and not wrong,
        },
    }


def decision(styles, controls):
    require(set(styles) == set(controls) == set(PANEL.styles), "compare both tints")
    repaired = reproduced = requested = True
    for e, data in styles.items():
        targets = data["targets"]
        exact = targets["exact"]["scores"]
        balanced = exact["balanced"]
        repaired &= (
            balanced["visible"] >= 11
            and balanced["visible"] - exact["original"]["visible"]
            >= (4 if e == "sepia" else -1)
            and not balanced["other"]
            and all(controls[e][str(d)]["working"] == (d == 1.0) for d in readout.DOSES)
        )
        for t in chart.positive_game.GRADED:
            measured = targets[t]["scores"]["balanced"]
            reproduced &= measured["faithful"] >= 11
            requested &= measured["visible"] >= 10 and not measured["other"]
    return {
        "exact_repaired": repaired,
        "reproduced_estimates": reproduced,
        "matched_reference": requested,
        "silver_predicts": all(s["forecast"]["passes"] for s in styles.values()),
    }


def evaluate(out, source, parts=None):
    rows, controls = readout.scored(out, source, parts, PANEL)
    panel = archive.read((out if parts is not None else source) / "chroma-test.json")
    readout.same_photographs(panel, source)
    tests = inspect(source, rows, standards.bank(panel, PANEL.fold))
    styles = {}
    for e in PANEL.styles:
        pairs = [(r, f) for r, f in zip(rows, tests, strict=True) if r["effect"] == e]
        styles[e] = report(*zip(*pairs, strict=True))
    data = {
        "strength": equalize.locked(source),
        "controls": controls,
        "styles": styles,
        "decision": decision(styles, controls),
        "faithful_by_row": tests,
    }
    if out is not None:
        study.dump(out / "chroma.json", data)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("measure", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(len(PANEL.cells)))
    p.add_argument("--cache", type=Path)
    p.add_argument("--parts", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "evaluate":
        evaluate(args.out, args.source, args.parts)
    elif args.shard is not None and args.cache:
        readout.measure(args.out, args.source, args.cache, args.shard, PANEL)
    else:
        p.error("measure requires --shard and --cache")
