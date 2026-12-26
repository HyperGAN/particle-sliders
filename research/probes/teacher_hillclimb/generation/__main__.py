"""Refit the cheap toy and replay the saved full RGB fits on identical teachers."""

import argparse
from itertools import chain

import numpy as np

from .. import pixels
from ..archive import require
from . import consensus_game, forecast, middle_game, release, stock
from .simulate import DATA, works


def compare(trials, tasks, plans):
    """Score at 1x only. Detailed calibration and checks live in stock.replay."""
    keys = list(tasks)
    rows = {arm: [] for arm in plans}
    for task, head, weights in trials:
        c, e, seed, arm = head[:4]
        if arm not in plans:
            continue
        goal = pixels.filters(e)[0]
        values = []
        for model in forecast.LEARNERS:
            w = weights[model]
            ok = w is not None and works(
                pixels.passing(*pixels.readings(task.test, w, goal))
            )
            values.append(int(ok))
        rows[arm].append(((c, e, seed), values))
    scores = {}
    for arm, records in rows.items():
        require([key for key, _ in records] == keys, "missing or reordered request")
        for model, column in zip(
            forecast.LEARNERS, np.array([v for _, v in records]).T, strict=True
        ):
            scores[model, arm] = column.reshape(len(stock.CELLS), -1)
    first, *_, last = plans
    change = forecast.matrix(
        *(scores[m, last] - scores[m, first] for m in forecast.LEARNERS)
    )
    return scores, change


def show(scores, change, plans):
    print("Raw 1x passes on", change["requests"], "requests including incomplete fits")
    print(f"{'Plan':36} {'Fast':>6} {'Game':>6}")
    for arm, name in plans.items():
        a, b = (scores[m, arm].sum() for m in forecast.LEARNERS)
        print(f"{name:36} {a:6} {b:6}")
    print("Last plan minus first in percentage points with paired 95% intervals")
    for key, label in (
        ("fast", "Fast"),
        ("stock", "Game"),
        ("stock_minus_fast", "Game minus fast"),
    ):
        row = change[key]
        lo, hi = row["interval_pp"]
        print(f"{label:16} {row['difference_pp']:+6.2f}  [{lo:+.2f}, {hi:+.2f}]")
    print(
        "Discrepancy interval inside +/-5 points?",
        "yes" if change["within_five_points"] else "no",
    )


def run(prices, version="0.20.0"):
    def trial(tag, panel):
        return stock.fitted(stock.read_exports(DATA, False, tag), panel)

    if prices:
        plans = {
            "agreement": "Full, direct",
            "balanced": "24 x 3, original",
            "minimum": "Minimum, direct",
            "common": "Minimum, median",
            "full_common": "Full, median",
            "middle": "Ten retries, median",
        }
        tasks = list(consensus_game.tasks())
    else:
        plans = {
            "balanced": "24 x 3, original",
            "breadth": "32 x 2, original",
            "scores": "32 x 2, new scores",
            "agreement": "32 x 2, new rank",
        }
        tasks = list(stock.tasks())

    if version == release.VERSION:
        # The patch replication covers both panels but omits the scores-only arm.
        plans.pop("scores", None)
        keys = set(tasks)
        data = (
            row
            for row in trial(release.TAG, release.panel())
            if tuple(row[1][:3]) in keys
        )
    elif prices:
        data = chain(
            trial(consensus_game.TRIALS, consensus_game.panel()),
            trial(middle_game.TRIALS, middle_game.panel()),
        )
    else:
        data = chain(
            trial("game", stock.panel()), trial("ranking", stock.panel(supplement=True))
        )
    show(*compare(data, tasks, plans), plans)


def strength():
    """Check the public paired answer against a fresh replay of both filters."""
    from .. import archive
    from . import amplitude, strength_forecast

    plans = {
        "middle": "Ten retries, median strength",
        "agreement": "Full, direct",
        "full_common": "Full, median strength",
        "full_upper": "Full, upper quartile",
        "minimum_upper": "Minimum, upper quartile",
        "upper": "Ten retries, upper quartile",
    }
    stored = stock.read_exports(DATA, False, amplitude.TAG)
    scores, change = compare(
        stock.fitted(stored, amplitude.panel()), amplitude.tasks(), plans
    )
    report = strength_forecast.evaluate(DATA)
    require(report["game"] == change["stock"], "stored and replayed gains disagree")
    recorded = archive.read(DATA / "amplitude.json")["targeted"]["stock"]
    require(
        all(recorded["raw"][a] == int(scores["stock", a].sum()) for a in plans),
        "stored and replayed game counts disagree",
    )
    show(scores, change, plans)
    print("Ordered tests on the 320 targeted requests")
    for baseline, _ in amplitude.GATES:
        status = "passed" if recorded["ordered_passes"][baseline] else "no credit"
        print(f"Against {plans[baseline]:<36} {status}")
    print("Earlier training errors matched by strength")
    model = report["models"]["matched"]
    gap = model["game_minus_estimate"]
    lo, hi = gap["interval_points"]
    print(f"Predicted gain   {model['estimated_effect_pp']:+6.2f} points")
    print(f"Game minus prediction {gap['mean_points']:+6.2f}  [{lo:+.2f}, {hi:+.2f}]")
    print(
        "Discrepancy interval inside +/-5 points?",
        "yes" if model["within_five_points"] else "no",
    )
    for effect, row in report["by_effect"].items():
        print(
            f"{effect:12} {row['middle']} to {row['upper']} of {row['requests']}, "
            f"predicted {row['prediction_pp']:+.2f}, observed {row['game']['difference_pp']:+.2f} points, "
            f"{row['sampled']} sampled"
        )
    audit = report["sample"]
    estimate = audit["designs"]["proposed"]
    print(
        f"Half sample      {estimate['estimate_pp']:+6.2f} points, error on this draw {estimate['error_pp']:+.2f}"
    )
    print("Finite-panel RMS error in points")
    for name, design in audit["designs"].items():
        print(f"  {name:18} {design['rms_pp']:.2f}")
    print("Half-sample precision check passed?", "yes" if audit["passes"] else "no")


def sampling(panels=("prices", "strength")):
    """Repeat both screening decisions. The full game was run to check the estimates."""
    from . import remaining, stopping

    titles = {
        "prices": "Ten retries with median vs full direct, 0.20.0",
        "strength": "Ten retries at upper quartile vs median, 0.20.1",
    }
    print("Paired requests. All fits ran to check these possible savings.")
    print("Error and changes are in percentage points at raw 1x.")
    for key in panels:
        looks = stopping.evaluate(DATA, key)
        audit = remaining.evaluate(DATA, key)
        full = looks["full_pp"]
        require(full == audit["full_pp"], "different comparison")
        size = looks["pairs"] + looks["saved"]
        print(f"\n{titles[key]} · {size} requests · full change {full:+.2f}")
        print("Two planned looks")
        for step in looks["looks"]:
            lo, hi = step["interval_pp"]
            print(
                f"  {step['paired_requests']} pairs   {step['estimate_pp']:+.2f}  "
                f"[{lo:+.2f}, {hi:+.2f}]  {'stop' if step['stop'] else 'continue'}"
            )
        print("Bound remaining changes    Paid    Mean cost   Estimate    Error")
        for order, label in (
            ("uniform", "Uniform"),
            ("uncertainty", "Earlier priority"),
            ("proposed", "Predict disagreement"),
        ):
            row = audit["designs"][order]
            value = row["estimate_pp"]
            print(
                f"  {label:22} {row['pairs']:5} {row['expected_pairs']:12.2f}"
                f" {value:+10.2f} {value - full:+8.2f}"
            )
        print("Cost and precision check passed?", "yes" if audit["passes"] else "no")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--sampling",
        action="store_true",
        help="Check both partial audits against all paid game outcomes.",
    )
    mode.add_argument(
        "--strength",
        action="store_true",
        help="Check teacher strength on the new 320-request 0.20.1 panel.",
    )
    mode.add_argument(
        "--prices",
        action="store_true",
        help="Use the fresh 160 requests instead of the 240-request ranking test.",
    )
    parser.add_argument(
        "--release",
        choices=("0.20.0", release.VERSION),
        help="ParticleGAN version used for the stored game fits.",
    )
    args = parser.parse_args(argv)
    if args.sampling:
        if args.release:
            parser.error("the two screening comparisons use different releases")
        return sampling()
    if args.strength and args.release == "0.20.0":
        parser.error("the strength panel used 0.20.1 exclusively")
    version = args.release or (release.VERSION if args.strength else "0.20.0")
    print(
        f"Refitting fast models and rescoring saved ParticleGAN {version} filters on drawings...",
        flush=True,
    )
    if args.strength:
        strength()
    else:
        run(args.prices, version)


if __name__ == "__main__":
    main()
