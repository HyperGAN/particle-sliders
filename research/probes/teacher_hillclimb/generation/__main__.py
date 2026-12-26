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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prices",
        action="store_true",
        help="Use the fresh 160 requests instead of the 240-request ranking test.",
    )
    parser.add_argument(
        "--release",
        choices=("0.20.0", release.VERSION),
        default="0.20.0",
        help="ParticleGAN version used for the stored game fits.",
    )
    args = parser.parse_args()
    print(
        f"Refitting fast models and rescoring saved ParticleGAN {args.release} filters on drawings...",
        flush=True,
    )
    run(args.prices, args.release)
