"""Did a cheaper prefix predict the size of a change in the original game?"""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from . import geometry, mode_game, prefix, simulate, stock, votes
from . import minimum_game as base
from . import minimum_readout as minimum
from . import prefix_search as search
from . import recovery as r
from . import recovery_readout as rr

NAMES = ("full", "raw", "adjusted", "raw_same", "adjusted_same")
ARMS = base.ARMS[1:]


def summarize(k, observations):
    shape = (len(r.CELLS[k]), r.N[k], len(NAMES))
    results = {a: np.array(observations[a], int).reshape(shape) for a in ARMS}
    require(all(np.isin(x, [0, 1]).all() for x in results.values()), "invalid scores")
    table = {}
    for index, name in enumerate(NAMES):
        table[name] = {
            "counts": {a: int(x[..., index].sum()) for a, x in results.items()},
            "disagreements": {
                a: int((x[..., index] != x[..., 0]).sum()) for a, x in results.items()
            },
        }
        if index == 0:
            continue
        for contrast, alternative in (("teaching", "fixed_paid"), ("price", "later")):
            change = results["paid"] - results[alternative]
            table[name][contrast] = minimum.accuracy(
                r.CELLS[k], change[..., 0], change[..., index, None], calibrated=False
            )
    return table


def evaluate(out, source):
    forecast = source / search.FORECAST
    require(
        archive.digest(forecast.read_bytes()) == search.FROZEN, "changed predictions"
    )
    predicted = votes.records(forecast, search.COLUMNS)
    answers = (
        z
        for z in votes.records(source / "minimum.csv", [*stock.HEAD, *rr.METRICS])
        if z[3] != "clean"
    )
    trials = prefix.trials(prefix.NEW, out, source)
    initial = mode_game.first(source)
    matched = geometry.bank(
        archive.read(source / rr.FILE),
        rr.FOLD,
        archive.read(source / "subjects-test.json")["source"],
    )
    selected = prefix.choice(source)
    outcomes = {k: {a: [] for a in ARMS} for k in r.PANELS}
    for ((task, head, _, w), g, path), row, full in zip(
        trials, predicted, answers, strict=True
    ):
        require(
            row[:-3] == full[:-4] == list(map(str, head))
            and int(row[-3]) == selected["step"],
            "unpaired forecast",
        )
        e, arm = head[1], head[3]
        k = r.REGULAR if e in pixels.EFFECTS else r.LOCATION
        raw = path[selected["step"]]
        (adjusted,) = search.project(
            task, w[0], raw, [selected["rules"][search.kind(arm)]]
        )
        answer = [
            r.score((g, photos), e, weights)[2]
            for photos in (initial, matched)
            for weights in (raw, adjusted)
        ]
        require(row[-2:] == list(map(str, answer[:2])), "wrong forecast")
        outcomes[k][arm].append([int(full[-2]), *answer])
    return {k: summarize(k, panel) for k, panel in outcomes.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    study.dump(a.out / "prefix.json", evaluate(a.out, a.source))
