"""Does giving the game examples of the named shade improve its first attempt?"""

import argparse
from pathlib import Path

from .. import archive, study
from ..archive import require
from . import presets, simulate, standards
from . import shade_measure as measurement
from . import shade_trial as trial

GROUPS = ("sepia", "cyan")
REPORT = "shade.json"


def decision(outcomes, ready):
    result = {}
    for k in presets.METHODS:

        def row(e, a, k=k):
            return outcomes[e][a][k]

        def ok(e, a):
            return row(e, a)["joint"]

        totals = {}
        for arm in measurement.METHODS:
            by_family = {
                g: sum(ok(e, arm) for e in trial.NAMES if trial.family(e) == g)
                for g in GROUPS
            }
            wrong = sum(bool(row(e, arm)["wrong"]) for e in trial.NAMES)
            totals[arm] = {
                "by_family": by_family,
                "both": sum(by_family.values()),
                "wrong": wrong,
                "passes": ready and not wrong and min(by_family.values()) >= 3,
            }

        preferred = totals["specific"]
        comparisons = {}
        for arm in ("preset", "crossed", "all"):
            old = totals[arm]
            gain = preferred["both"] - old["both"]
            comparisons[arm] = {
                "gained": [
                    e for e in trial.NAMES if ok(e, "specific") and not ok(e, arm)
                ],
                "lost": [
                    e for e in trial.NAMES if ok(e, arm) and not ok(e, "specific")
                ],
                "net": gain,
                "enough": gain >= 2
                and all(
                    preferred["by_family"][g] >= old["by_family"][g] for g in GROUPS
                ),
            }
        qualified = preferred["passes"] and totals["exact"]["passes"]
        result[k] = {
            "totals": totals,
            "pairs": comparisons,
            "specific": qualified
            and all(comparisons[a]["enough"] for a in ("preset", "crossed")),
            "selection": qualified and comparisons["all"]["enough"],
        }
    return result


def forecasts(outcomes, predicted):
    result = {}
    for a in trial.ARMS:
        ready = [e for e in trial.NAMES if predicted[e][a] is not None]
        rows = {
            k: [e for e in ready if outcomes[e][a][k]["joint"]] for k in presets.METHODS
        }
        rows["fast"] = [e for e in ready if predicted[e][a]["working"]]
        result[a] = {
            "scored": ready,
            "missing": [e for e in trial.NAMES if e not in ready],
            "passes": rows,
            "disagreements": {
                k: [e for e in ready if (e in rows[k]) != (e in rows["stock"])]
                for k in ("fast", "direct")
            },
        }
    return result


def score(source):
    return summarize(source, measurement.exports(source), "shade")


def summarize(source, data, name):
    predicted = measurement.fast(source)
    require(
        predicted == archive.read(source / measurement.FORECAST), "different forecast"
    )
    weights, goals, selected = data
    panels = {
        f: measurement.replay(source, f, goals, selected, name)
        for f in measurement.FOLDS
    }
    prints = standards.standards(source)

    def displayed(e, name):
        if f"{e}/{name}" not in selected:
            return None
        return {f: tests[f"{e}/{name}"] for f, (_, tests) in panels.items()}

    def verdict(e, arm, k):
        w = weights[e, arm, k]
        shown = displayed(e, f"{arm}/{k}")
        require(
            (shown is not None) == (w is not None and e in goals),
            "incorrect missing shade",
        )
        wrong = (
            {
                f: standards.wrong(gram, prints, trial.family(e), w)
                for f, (gram, _) in panels.items()
            }
            if w is not None
            else {}
        )
        return {
            "available": w is not None,
            "banks": shown,
            "joint": shown is not None and all(v["working"] for v in shown.values()),
            "wrong": {f: values for f, values in wrong.items() if values},
        }

    outcomes, controls = {}, {}
    for e in trial.NAMES:
        outcomes[e] = {
            a: {k: verdict(e, a, k) for k in presets.METHODS}
            for a in measurement.METHODS
        }
        crossed = displayed(e, "crossed_reference")
        doses = {str(d): displayed(e, f"dose/{d}") for d in measurement.DOSES}
        controls[e] = {
            "measurable": e in goals,
            "doses": doses,
            "valid": e in goals
            and all(
                v["working"] == (d == 1)
                for d in measurement.DOSES
                for v in doses[str(d)].values()
            ),
            "crossed": crossed,
            "crossed_pass": crossed is not None
            and all(v["working"] for v in crossed.values()),
        }
    return {
        "outcomes": outcomes,
        "controls": controls,
        "decision": decision(outcomes, all(d["valid"] for d in controls.values())),
        "predictions": forecasts(outcomes, predicted),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    study.dump(a.out / REPORT, score(a.source))
