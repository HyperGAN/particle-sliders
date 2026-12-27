"""Check placement errors and the price of stopping with two strong options."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .. import study
from ..archive import require
from . import placement_game as game
from . import precision, region, simulate
from . import recovery as r
from . import recovery_readout as rr
from .stream_readout import loss_bound

PRIMARY = ("sixteen", "earlier")
COMPARISONS = (*PRIMARY, "eight", "fixed_both")
FORECASTS = {"direct": 1, "pilot": 2, "clean": 2, "product": 2}
SHAPE = (len(region.CELLS), game.N)


def review_and_price(cost, comparator, wrong_increase, total):
    """Report both the risk of a new error and the observed absolute rates."""
    upper = loss_bound(wrong_increase, total)
    require(0 < cost["renders"] and 0 < comparator["renders"], "missing purchase cost")
    saves = 5 * cost["renders"] <= 3 * comparator["renders"]
    vote = cost["location_checks"] <= 4 * total and cost["max_location_checks"] <= 9
    risk = 100 * max(cost["wrong"], comparator["wrong"]) <= total and upper < 1
    return {
        "render_saving_percent": 100 * (1 - cost["renders"] / comparator["renders"]),
        "cost_ok": saves,
        "votes_ok": vote,
        "new_wrong_upper_pp": upper,
        "wrong_ok": risk,
    }


def mixture(counts):
    """Interpolate expectation only. The test does not pick a price after seeing outcomes."""
    a, b, c = (counts[x] for x in ("eight", "sixteen", "both"))
    if not a["renders"] <= c["renders"] <= b["renders"] or a["renders"] == b["renders"]:
        return None
    p = (c["renders"] - a["renders"]) / (b["renders"] - a["renders"])
    return {
        "sixteen_fraction": p,
        "expected": {
            k: (1 - p) * a[k] + p * b[k]
            for k in (*rr.METRICS, "location_checks", "renders")
        },
    }


def results(data, rows):
    require(set(data) == set(rows) == set(game.ARMS), "missing treatment")
    counts = rr.tally(game.ARMS, region.CELLS, game.N, data, rows)
    clean = rr.passed_clean(data["clean"])
    trials = {}
    for key in COMPARISONS:
        a, b = data["both"], data[key]
        comparison = rr.contrast(a, b, r.LOCATION)
        comparison["quantiles"] = precision.compare(a, b, comparison)
        if key in PRIMARY:
            pricing = review_and_price(
                counts["both"],
                counts[key],
                comparison["metrics"]["wrong"]["wins"],
                a[..., 0].size,
            )
            comparison.update(pricing)
            comparison["accepted"] = bool(
                clean
                and comparison["preserved"]
                and all(pricing[k] for k in ("cost_ok", "votes_ok", "wrong_ok"))
            )
        trials[key] = comparison
    return {
        "counts": counts,
        "control_passes": clean,
        "both_vs": trials,
        "price_passes": all(trials[k]["accepted"] for k in PRIMARY),
        "mixture": mixture(counts),
    }


def forecast(data, rows):
    actual = {k: x[..., 2] for k, x in data.items()}
    gain = actual["both"] - actual["fixed_both"]
    typical = rr.paired(gain)
    material = typical["difference_pp"] >= 5 and typical["interval_pp"][0] > 0
    methods = {}
    for name, divisor in FORECASTS.items():
        predicted = {
            k: np.array([int(x[name]) for x in v]).reshape(SHAPE) / divisor
            for k, v in rows.items()
        }
        require(
            all(np.isin(v, [0, 0.5, 1]).all() for v in predicted.values()),
            "bad forecast",
        )
        changes = {}
        for other in COMPARISONS:
            truth = actual["both"] - actual[other]
            estimate = predicted["both"] - predicted[other]
            detail = rr.miss(truth, estimate)
            detail["by_effect"] = {}
            for e in region.EFFECTS:
                idx = [label == e for _, label in region.CELLS]
                detail["by_effect"][e] = {
                    "game_pp": float(100 * truth[idx].mean()),
                    "forecast_pp": float(100 * estimate[idx].mean()),
                }
            changes[other] = detail
        methods[name] = {
            "totals": {k: float(x.sum()) for k, x in predicted.items()},
            "mean_squared_error": {
                k: float(np.mean((x - actual[k]) ** 2)) for k, x in predicted.items()
            },
            "both_vs": changes,
            "teaching_passes": material and changes["fixed_both"]["within_five_points"],
        }
    return methods


def evaluate(out, source, parts=None):
    arms = {game.TAG: game.ARMS}
    full, ledger, estimates = rr.replay(
        out, source, parts, game.TAG, arms, game.checked(source)
    )
    data, direct = (
        {
            a: np.asarray(v).reshape(*SHAPE, len(rr.METRICS))
            for a, v in group[game.TAG].items()
        }
        for group in (full, estimates)
    )
    rows = ledger[game.TAG]
    require(np.array_equal(direct["both"], direct["fixed_both"]), "changed estimate")
    return {
        "game": results(data, rows),
        "direct": results(direct, rows),
        "stopping": {
            k: dict(Counter(row["stages"] for row in rows[k]))
            for k in ("eight", "both")
        },
        "forecast": forecast(data, rows),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    study.dump(a.out / "placement.json", evaluate(a.out, a.source, a.parts))
