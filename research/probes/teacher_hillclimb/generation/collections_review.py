"""Do the same new print teachers pass on two fixed sets of 64 photographs?"""

import argparse
from pathlib import Path

from .. import archive, study
from ..archive import require
from . import collections_trial as trial
from . import marginal, readout, simulate, standards
from .stream_readout import loss_bound

FOLDS = {"heldout": "confirm-test.json", "subjects": "subjects-test.json"}
PANELS = {
    k: readout.Panel(f"collections-{k}", k, trial.CELLS, trial.table) for k in FOLDS
}
REPORT = "collections.json"


def paired(first, second):
    """Upgrades and regressions on the same requests, counting all attempts."""
    pairs = list(zip(first, second, strict=True))
    return {
        "gained": sum(1 for a, b in pairs if b and not a),
        "lost": sum(1 for a, b in pairs if a and not b),
    }


def measure(rows):
    return {
        "passed": sum(r["visible"] for r in rows),
        "scenes": sum(r["passing"] for r in rows),
        "failed_by_group": [sum(16 - r[f"g{j}"] for r in rows) for j in range(4)],
        "wrong": sum(r["other"] for r in rows),
    }


def results(records, checks, forecasts, effect):
    doses = all(
        check[effect][str(d)]["working"] == (d == 1)
        for check in checks.values()
        for d in readout.DOSES
    )
    methods = {}
    joint = {}
    for method in trial.METHODS:
        scores = {}
        fast = [forecasts[b, e, method] for b, e in trial.CELLS if e == effect]
        for learner in ("direct", "stock"):
            groups = {
                fold: [
                    r
                    for r in records[fold]
                    if (r["effect"], r["target"], r["learner"])
                    == (effect, method, learner)
                ]
                for fold in FOLDS
            }
            require(
                all(
                    tuple(x["block"] for x in rows) == trial.BLOCKS
                    for rows in groups.values()
                ),
                "missing or reordered collection outcomes",
            )
            a, b = [[r["visible"] for r in rows] for rows in groups.values()]
            both = [i and j for i, j in zip(a, b, strict=True)]
            joint[method, learner] = both
            summary = {k: measure(v) for k, v in groups.items()}
            scores[learner] = {
                "banks": summary,
                "both": sum(both),
                "bank_change": paired(a, b),
                "passes": doses
                and sum(both) >= 6
                and all(v["wrong"] == 0 for v in summary.values()),
            }
        learned = joint[method, "stock"]
        direct = joint[method, "direct"]
        methods[method] = {
            **scores,
            "fast": sum(fast),
            "fast_to_game": paired(fast, learned),
            "direct_to_game": paired(direct, learned),
        }
    change = {}
    for learner in ("direct", "stock"):
        diff = paired(joint["median", learner], joint["trim25", learner])
        change[learner] = {
            **diff,
            "loss_upper_pp": loss_bound(diff["lost"], len(trial.BLOCKS)),
        }
    return {"doses": doses, "methods": methods, "change": change}


def decision(tints, learner, cost):
    require(tuple(tints) == marginal.TINTS, "missing tint")
    checks = all(
        v["methods"][m][learner]["passes"]
        for v in tints.values()
        for m in ("exact", "trim25")
    )
    pairs = [v["change"][learner] for v in tints.values()]
    wins = sum(r["gained"] for r in pairs)
    losses = sum(r["lost"] for r in pairs)
    return {
        "checks": checks,
        "wins": wins,
        "losses": losses,
        "cheaper": checks and cost <= 24 and losses == 0,
        "stronger": checks
        and wins - losses >= 2
        and all(r["gained"] >= r["lost"] for r in pairs),
    }


def score_banks(out, source, parts, panels):
    records, checks = {}, {}
    for fold, panel in panels.items():
        inputs = parts / fold if parts is not None else None
        records[fold], checks[fold] = readout.scored(out, source, inputs, design=panel)
        saved = out if parts is not None else source
        current = archive.read(saved / f"{panel.name}-test.json")
        earlier = archive.read(source / FOLDS[fold])
        require(
            all(current[k] == earlier[k] for k in ("source", "rows")),
            "different evaluation photographs or measurements",
        )
    require(standards.locked(source)["qualified"], "unqualified original print test")
    return records, checks


def evaluate(out, source, parts=None):
    plan = trial.locked(source)
    forecasts = {
        (r["block"], r["effect"], r["target"]): r["forecast"] for r in plan["rows"]
    }
    records, checks = score_banks(out, source, parts, PANELS)
    tints = {e: results(records, checks, forecasts, e) for e in marginal.TINTS}
    cost = trial.search.locked(source).cost
    report = {
        "styles": tints,
        "decision": {k: decision(tints, k, cost) for k in ("direct", "stock")},
    }
    if out is not None:
        study.dump(out / REPORT, report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("measure", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--cache", type=Path)
    p.add_argument("--parts", type=Path)
    p.add_argument("--shard", type=int, choices=range(len(trial.CELLS)))
    p.add_argument("--fold", choices=FOLDS)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == "evaluate":
        summary = evaluate(a.out, a.source, a.parts)
        print("Tint       Rule         Fast  Direct  Game")
        for e, tint in summary["styles"].items():
            for m, numbers in tint["methods"].items():
                print(
                    f"{e:10} {m:11} {numbers['fast']:5} {numbers['direct']['both']:7}"
                    f" {numbers['stock']['both']:5}"
                )
        print("Game decisions", summary["decision"]["stock"])
    elif a.cache and a.fold and a.shard is not None:
        folder = a.out / a.fold
        folder.mkdir(exist_ok=True)
        readout.measure(folder, a.source, a.cache, a.shard, design=PANELS[a.fold])
    else:
        p.error("measure needs --cache, --fold and --shard")
