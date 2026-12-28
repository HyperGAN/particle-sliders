"""Test smaller purchases against two matched, improved 16-pair alternatives."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..summarize import paired
from . import (
    few_readout,
    precision,
    recovery,
    simulate,
    staged_game,
    staged_readout,
    stock,
    votes,
)
from . import recovery_readout as rr
from . import sixteen as game

SAVINGS = {"twelve": 20, "eight": 45, "staged": 60, "six": 55}
PRICES = {
    ("reference", "shrunk"): 20,
    **{(a, b): v for a, v in SAVINGS.items() for b in game.ARMS},
}
ARMS = ("clean", "reference", *SAVINGS, *game.ARMS)
EQUAL = ("pruned", "shrunk")


def old_results(source):
    """Bind the four-pair fit to its purchase before combining with the fixed arms."""
    path = source / staged_game.PLAN
    require(
        archive.digest(path.read_bytes()) == staged_game.FROZEN, "changed stopping rule"
    )
    rows = list(votes.records(path, staged_game.COLUMNS))
    ledger = [dict(zip(staged_game.COLUMNS, r, strict=True)) for r in rows]

    def scores(suffix):
        inputs = votes.records(
            source / ("staged" + suffix + ".csv"), [*stock.HEAD, *rr.METRICS]
        )
        result = []
        for saved, plan in zip(inputs, rows, strict=True):
            require(
                saved[: len(stock.HEAD)] == plan[: len(stock.HEAD)],
                "different four-pair fit",
            )
            result.append(list(map(int, saved[len(stock.HEAD) :])))
        return result

    return staged_readout.combine(source, scores(""), ledger, scores("-estimates"))


def decisions(tests):
    passed = {a: all(tests[a + "/" + b]["saved"] for b in game.ARMS) for a in SAVINGS}
    passed["staged"] &= passed["eight"]
    passed["replication"] = tests["reference/shrunk"]["saved"]
    return passed


def summarize(data, ledger, history):
    result = staged_readout.price_review(data, ledger, arms=ARMS, prices=PRICES)
    counts = result["counts"]
    require(
        all(counts[a]["max_grades"] <= 4 for a in ARMS if a != "clean")
        and all(
            counts["shrunk"][k] == counts["pruned"][k]
            for k in ("renders", "grades", "short", "measured")
        ),
        "different prices or review allowance",
    )
    pooled = np.concatenate(
        (history, data["reference"][..., 2] - data["shrunk"][..., 2])
    )
    return {
        **result,
        "decisions": decisions(result["tests"]),
        "pooled": paired(pooled),
        "pooled_limits_pp": precision.bounds(pooled),
        "equal_price": rr.contrast(data["pruned"], data["shrunk"], recovery.REGULAR),
    }


def evaluate(out, source, parts=None):
    trained, supplied, ledger = old_results(source)
    game_scores, logs, estimates = rr.replay(
        out, source, parts, game.TAG, {game.TAG: game.ARMS}, game.checked(source)
    )
    ledger.update(logs[game.TAG])
    result = {}
    for name, data, scores in (
        ("game", trained, game_scores),
        ("direct", supplied, estimates),
    ):
        for a in game.ARMS:
            data[a] = np.array(scores[game.TAG][a]).reshape(*staged_readout.SHAPE, 4)
            require(
                all(
                    r["seed"] == t["seed"]
                    for r, t in zip(ledger[a], ledger["reference"], strict=True)
                ),
                "unpaired sixteen",
            )
        earlier = precision.row_values(source, ("few", "shrink"), name)
        history = earlier["small"][..., 2] - earlier["shrunk"][..., 2]
        result[name] = summarize(data, ledger, history)
    result["accuracy"] = few_readout.forecasts(trained, ledger, pairs=(*PRICES, EQUAL))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    study.dump(a.out / "sixteen.json", evaluate(a.out, a.source, a.parts))
