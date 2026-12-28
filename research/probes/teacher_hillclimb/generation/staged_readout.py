"""Compare selective purchases to fixed counts and the best common price mixture."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from .. import study
from ..archive import require
from ..summarize import SAMPLES
from . import (
    few_game,
    few_readout,
    recovery,
    simulate,
    sparse_game,
    staged,
    stock,
    votes,
)
from . import recovery_readout as rr
from . import staged_game as game

FIXED = tuple(staged.COUNTS.values())
CANDIDATE = game.TAG
ARMS = ("clean", "reference", *FIXED, CANDIDATE)
SAVINGS = {"eight": 25, "reference": 50, "six": 8}
PAIRS = tuple((CANDIDATE, arm) for arm in SAVINGS)
METHODS = ("game", "direct", "forecast", "pilot")
SHAPE = (len(stock.CELLS), few_game.N)


def best(cost, value, limit):
    """Exact linear optimum over whole policies with one common render budget.

    Each row is a separate budget. Every vertex either buys one policy
    or mixes two policies on opposite sides of the budget. Try pure policies
    first. Resolve equal scores in enumeration order.
    """
    require(
        cost.ndim == 2
        and value.shape == cost.shape
        and limit.shape == (len(cost),)
        and np.isfinite(cost).all()
        and np.isfinite(value).all()
        and np.isfinite(limit).all()
        and (cost.min(1) <= limit).all(),
        "invalid or unaffordable mixture",
    )
    champion = np.full(len(cost), -np.inf)
    weights = np.zeros_like(cost, dtype=float)
    for i in range(cost.shape[1]):
        win = (cost[:, i] <= limit) & (value[:, i] > champion)
        champion[win] = value[win, i]
        weights[win] = 0
        weights[win, i] = 1
    for i, j in combinations(range(cost.shape[1]), 2):
        a, b = cost[:, i], cost[:, j]
        use = ((a < limit) & (limit < b)) | ((b < limit) & (limit < a))
        f = np.divide(
            limit - a, b - a, out=np.zeros_like(limit, dtype=float), where=use
        )
        expected = value[:, i] + f * (value[:, j] - value[:, i])
        win = use & (expected > champion)
        champion[win] = expected[win]
        weights[win] = 0
        weights[win, i] = 1 - f[win]
        weights[win, j] = f[win]
    require(
        (weights >= 0).all()
        and np.allclose(weights.sum(1), 1)
        and ((cost * weights).sum(1) <= limit + 1.0e-8).all()
        and np.allclose(champion, (value * weights).sum(1)),
        "invalid optimal mix",
    )
    return champion, weights


def draws(values):
    """Keep purchases, outcomes and both predictions paired during resampling."""
    cells, n = values.shape[:2]
    rng = np.random.default_rng(20261226)
    totals = np.zeros((1 + SAMPLES, *values.shape[2:]), dtype=float)
    totals[0] = values.sum((0, 1))
    for i in range(cells):
        counts = rng.multinomial(n, np.full(n, 1 / n), size=SAMPLES)
        totals[1:] += (counts @ values[i].reshape(n, -1)).reshape(totals[1:].shape)
    return totals


def interval(x):
    return np.quantile(x[1:], (0.025, 0.975)).tolist()


def frontier(trained, supplied, ledger):
    """Re-optimize every forecast and both evaluation methods on every resample."""

    def records(arm):
        metrics = [
            (
                int(r["renders"]),
                len(r["votes"]) + int(r["targeted_pairs"]),
                int(r["direct"]),
                int(r["pilot"]) / 2,
            )
            for r in ledger[arm]
        ]
        costs, grades, fast, pilot = np.array(metrics).T.reshape(4, *SHAPE)
        return np.stack(
            [costs, grades, trained[arm][..., 2], supplied[arm][..., 2], fast, pilot],
            axis=-1,
        )

    totals = draws(np.stack([records(a) for a in (*FIXED, CANDIDATE)], axis=2))
    cost, grade = totals[:, :-1, 0], totals[:, :-1, 1]
    limit = totals[:, -1, 0]
    gain = {}
    response = {}
    for i, name in enumerate(METHODS, 2):
        y = totals[:, :, i]
        value, fractions = best(cost, y[:, :-1], limit)
        gain[name] = 100 * (y[:, -1] - value) / np.prod(SHAPE)
        lo, hi = interval(gain[name])
        response[name] = {
            "fractions": dict(zip(FIXED, fractions[0].tolist(), strict=True)),
            "renders": float(cost[0] @ fractions[0]),
            "grades": float(grade[0] @ fractions[0]),
            "expected_joint": float(value[0]),
            "observed_joint": float(y[0, -1]),
            "difference_pp": float(gain[name][0]),
            "interval_pp": [lo, hi],
        }
        if name in ("forecast", "pilot"):
            error = gain["game"] - gain[name]
            a, b = interval(error)
            response[name].update(
                game_minus_forecast_pp=float(error[0]),
                error_interval_pp=[a, b],
                within_five_points=a > -5 and b < 5,
            )
        else:
            bank = trained if name == "game" else supplied
            response[name]["superior"] = (
                rr.passed_clean(bank["clean"])
                and not bank[CANDIDATE][..., 3].any()
                and max(
                    len(r["votes"]) + int(r["targeted_pairs"])
                    for r in ledger[CANDIDATE]
                )
                <= 4
                and lo > 0
            )
    return response


def price_review(data, ledger, *, arms=ARMS, prices=None):
    """Apply the same preservation bounds with a declared saving for each pair."""
    if prices is None:
        prices = {(a, b): SAVINGS[b] for a, b in PAIRS}
    counts = rr.graded_tally(arms, stock.CELLS, few_game.N, data, ledger)
    for arm in arms[1:]:
        rows = ledger[arm]
        received = np.array([int(v["supplied_pairs"]) for v in rows])
        requested = np.array([int(v["eligible_goal"]) for v in rows])
        require(
            (received <= requested).all()
            and (received < requested).sum() == counts[arm]["short"]
            and max(int(v["renders"]) for v in rows) <= 96,
            "missing or over-budget purchase",
        )
        counts[arm]["measured"] = int(received.sum())
    clean = rr.passed_clean(data["clean"])
    tests = {}
    for (a, b), cut in prices.items():
        trial = rr.contrast(data[a], data[b], recovery.REGULAR)
        paid, old = counts[a]["renders"], counts[b]["renders"]
        valid = clean and not counts[a]["wrong"] and not counts[b]["wrong"]
        tests[a + "/" + b] = {
            **trial,
            "controls": valid,
            "render_cut_percent": 100 * (1 - paid / old),
            "saved": valid
            and trial["preserved"]
            and counts[a]["max_grades"] <= 4
            and 100 * paid <= (100 - cut) * old,
        }
    return {"counts": counts, "clean": clean, "tests": tests}


def load_fixed(source, earlier, suffix):
    table = {}
    for row in votes.records(
        source / f"sparse{suffix}.csv", [*stock.HEAD, *rr.METRICS]
    ):
        key = (int(row[2]), row[3])
        require(
            key in earlier
            and key not in table
            and row[: len(stock.HEAD)] == [earlier[key][k] for k in stock.HEAD],
            "mismatched earlier outcome",
        )
        table[key] = list(map(int, row[len(stock.HEAD) :]))
    require(table.keys() == earlier.keys(), "missing fixed arms")
    return table


def combine(source, full, log, direct):
    earlier = game.earlier(source)
    left, right = (load_fixed(source, earlier, name) for name in ("", "-estimates"))
    arms = ARMS[:-1]
    data, supplied, ledger = ({a: [] for a in ARMS} for _ in range(3))
    for i, (c, e, seed) in enumerate(sparse_game.tasks()):
        first = log[i]
        chosen = first["winner"]
        require(first["seed"] == str(seed) and chosen in FIXED, "unmatched decision")
        for a in arms:
            key = (seed, a)
            row = first if a == "four" else earlier[key]
            require(
                (row["condition"], row["effect"], row["seed"], row["arm"])
                == (c, e, str(seed), a),
                "different request or effect",
            )
            ledger[a].append(row)
            data[a].append(full[i] if a == "four" else left[key])
            supplied[a].append(direct[i] if a == "four" else right[key])
        require(
            ledger[chosen][-1]["selection_sha256"] == first["chosen_sha256"],
            "outcome was not selected in advance",
        )
        for v in (data, supplied, ledger):
            v[CANDIDATE].append(v[chosen][-1])

    def reshape(x):
        return {a: np.array(v).reshape(*SHAPE, len(rr.METRICS)) for a, v in x.items()}

    return reshape(data), reshape(supplied), ledger


def evaluate(out, source, parts=None):
    full, log, direct = rr.replay(
        out, source, parts, CANDIDATE, {CANDIDATE: ("four",)}, game.checked(source)
    )
    trained, supplied, ledger = combine(
        source, *(v[CANDIDATE]["four"] for v in (full, log, direct))
    )
    stops = Counter(v["arm"] for v in ledger[CANDIDATE])
    return {
        "stops": dict(stops),
        "game": price_review(trained, ledger),
        "direct": price_review(supplied, ledger),
        "accuracy": few_readout.forecasts(trained, ledger, pairs=PAIRS),
        "mixture": frontier(trained, supplied, ledger),
        "direct_minus_game": rr.contrast(
            supplied[CANDIDATE], trained[CANDIDATE], recovery.REGULAR
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    parser.add_argument("--parts", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    study.dump(args.out / "staged.json", evaluate(args.out, args.source, args.parts))
