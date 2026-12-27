"""Check the zero- and four-grade rules against both fully graded strengths."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .. import study
from ..archive import require
from . import grade_game as g
from . import recovery as r
from . import recovery_readout as readout
from . import simulate, stock, strength_trial

BASE = ("clean", "paid", "paid95")
ARMS = (*BASE, *g.ARMS)
TESTS = (
    *((a, b) for a in ("few", "none") for b in ("paid", "paid95", "coarse")),
    ("few", "none"),
)
SHAPE = len(stock.CELLS), strength_trial.N, len(readout.METRICS)


def controls(source):
    """Independently replay the previously bought games and their supplied maps."""
    tag = strength_trial.TAG
    with TemporaryDirectory() as folder:
        path = Path(folder)
        tables = readout.replay(
            path,
            source,
            None,
            tag,
            {tag: strength_trial.ARMS},
            strength_trial.checked(source),
        )
        for suffix in (".csv", "-weights.csv", "-estimates.csv"):
            name = tag + suffix
            require(
                (path / name).read_bytes() == (source / name).read_bytes(),
                "different matched games",
            )
    return [{a: t[tag][a] for a in BASE} for t in tables]


def decision(counts, tests, clean):
    result = {}
    for arm in ("few", "none"):
        price = counts[arm]
        ready = clean and not price["wrong"]
        result[arm] = {
            "saves_grades": ready
            and price["max_grades"] <= 4
            and all(
                price["grades"] * 4 <= counts[b]["grades"]
                and not counts[b]["wrong"]
                and tests[f"{arm}/{b}"]["preserved"]
                for b in ("paid", "paid95")
            ),
            "gains_over_coarse": ready
            and not counts["coarse"]["wrong"]
            and tests[f"{arm}/coarse"]["gain"],
        }
    result["questions_help"] = (
        clean
        and all(not counts[k]["wrong"] for k in ("few", "none"))
        and tests["few/none"]["gain"]
    )
    return result


def summarize(data, ledger, *, forecasts):
    counts = readout.tally(ARMS, stock.CELLS, strength_trial.N, data, ledger)
    for a, table in counts.items():
        # Strip the two mutually exclusive review categories from the earlier test.
        for key in (
            "location_checks",
            "mean_location_checks",
            "max_location_checks",
            "targeted_pairs",
            "mean_targeted",
        ):
            table.pop(key)
        checks = [int(row["targeted_pairs"]) + len(row["votes"]) for row in ledger[a]]
        table.update(
            grades=sum(checks),
            max_grades=max(checks),
            mean_grades=sum(checks) / len(checks),
        )
    comparisons = {
        f"{a}/{b}": readout.contrast(data[a], data[b], r.REGULAR) for a, b in TESTS
    }
    clean = readout.passed_clean(data["clean"])
    record = {
        "counts": counts,
        "contrasts": comparisons,
        "clean": clean,
        "decision": decision(counts, comparisons, clean),
    }
    if forecasts:
        estimate = {
            a: np.array([int(row["pilot"]) for row in ledger[a]]).reshape(SHAPE[:2]) / 2
            for a in ARMS
        }
        require(
            all(np.isin(arr, [0, 0.5, 1]).all() for arr in estimate.values()),
            "invalid forecast",
        )
        record["pilot"] = {
            "totals": {a: float(z.sum()) for a, z in estimate.items()},
            "errors": {
                f"{a}/{b}": readout.miss(
                    data[a][..., 2] - data[b][..., 2], estimate[a] - estimate[b]
                )
                for a, b in TESTS
            },
        }
    return record


def evaluate(out, source, parts=None):
    scores = readout.replay(
        out, source, parts, g.TAG, {g.TAG: g.ARMS}, g.checked(source)
    )
    data, ledger, direct = [
        {**a, **b[g.TAG]} for a, b in zip(controls(source), scores, strict=True)
    ]
    for records in zip(*(ledger[a] for a in ARMS), strict=True):
        for key in ("condition", "effect", "seed"):
            require(len({row[key] for row in records}) == 1, "unmatched request")
        for key in ("starts", "renders", "paid", "teachers"):
            require(len({row[key] for row in records[1:]}) == 1, "unmatched purchase")
    result = {}
    for key, table in (("game", data), ("direct", direct)):
        shaped = {a: np.asarray(table[a]).reshape(SHAPE) for a in ARMS}
        result[key] = summarize(shaped, ledger, forecasts=key == "game")
    study.dump(out / (g.TAG + ".json"), result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    results = evaluate(a.out, a.source, a.parts)
    print("Method         Renders  Grades  Direct  Game  Wrong")
    for name in ARMS:
        values = results["game"]["counts"][name]
        applied = results["direct"]["counts"][name]["joint"]
        print(
            f"{name:14} {values['renders']:7} {values['grades']:7} {applied:7}"
            f" {values['joint']:5} {values['wrong']:6}"
        )
    print("Game decisions", results["game"]["decision"])
