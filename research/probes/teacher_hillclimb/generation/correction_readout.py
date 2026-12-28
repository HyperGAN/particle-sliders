"""Check the archive correction with paired uncertainty in new and old draws."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..summarize import SAMPLES
from . import combined_readout, few_game, simulate, stock, votes
from . import correction as plan


def sample(table, generator, count):
    """Resample within a group, preserving all methods on the same request."""
    groups, draws, cols = table.shape
    totals = np.zeros((count, cols))
    for panel in table:
        indices = generator.integers(draws, size=(count, draws))
        for i, col in enumerate(panel.T):
            totals[:, i] += col[indices].sum(1)
    return totals / (groups * draws)


def joint(source, fast):
    rows = votes.records(source / "combined.csv", combined_readout.HEADER)
    records = {a: [] for a in plan.METHODS}
    for c, e, seed in few_game.tasks():
        for name in combined_readout.METHODS:
            row = next(rows)
            require(row[:4] == [c, e, str(seed), name], "different new result")
            if name in records:
                records[name].append([int(row[7]), int(row[-2])])
    require(next(rows, None) is None, "extra new result")
    data = {}
    for a, items in records.items():
        x = np.array(items).reshape(len(stock.CELLS), few_game.N, 2)
        require(
            np.isin(x, [0, 1]).all() and np.array_equal(x[..., 0], fast[a]),
            "fast decisions changed",
        )
        data[a] = x[..., 1]
    return data


def history_draws(past, generator, count):
    """Keep the 160 later comparisons separate. They have no wider arm."""
    totals = {a: np.zeros((count, 2)) for a in plan.METHODS}
    n = dict.fromkeys(plan.METHODS, 0)
    small = {}
    for name, arms in past.items():
        z = np.concatenate(list(arms.values()), axis=-1)
        draws = sample(z, generator, count).reshape(count, len(arms), 2)
        if name != "second":
            four = sample(z[:, :4], generator, count).reshape(count, len(arms), 2)
            for j, a in enumerate(arms):
                small[a] = four[:, j, 1] - four[:, j, 0]
        for j, a in enumerate(arms):
            totals[a] += draws[:, j] * z.shape[1]
            n[a] += z.shape[1]
    result = {m: {} for m in plan.SOURCES}
    for a in plan.METHODS:
        key = "small" if a == "reference" else a
        fast, game = (totals[key] / n[key]).T
        result["all_history"][a] = game - fast
        result["small_history"][a] = small[key]
        result["old_game"][a] = game
        result["fast"][a] = np.zeros(count)
    return result


def interval(samples):
    # Means are discrete rational fractions. Do not decide a tie on roundoff.
    return [round(float(v) * 100, 9) for v in np.quantile(samples, [0.025, 0.975])]


def compare(actual, fast, past, forecast, *, count=SAMPLES):
    generator = np.random.default_rng(20261227)
    correction = history_draws(past, generator, count)
    data = np.stack([v for a in plan.METHODS for v in (actual[a], fast[a])], axis=-1)
    draws = sample(data, generator, count).reshape(count, len(plan.METHODS), 2)
    paired = {a: draws[:, j] for j, a in enumerate(plan.METHODS)}
    scores = {}
    for a, b in plan.PAIRS:
        key = a + "/" + b
        true = float((actual[a] - actual[b]).mean())
        cheap = float((fast[a] - fast[b]).mean())
        game, estimator = (paired[a] - paired[b]).T
        result = {}
        for method in plan.SOURCES:
            predicted = forecast["gain_pp"][key][method] / 100
            baseline = method == "old_game"
            gap = game if baseline else game - estimator
            fixed = interval(gap - predicted + (0 if baseline else cheap))
            variable = interval(gap - (correction[method][a] - correction[method][b]))
            result[method] = {
                "forecast_pp": predicted * 100,
                "error_pp": (true - predicted) * 100,
                "fixed_pp": fixed,
                "both_pp": variable,
                "within_five": all(lo > -5 and hi < 5 for lo, hi in (fixed, variable)),
            }

        miss = {k: abs(v["error_pp"]) for k, v in result.items()}
        scores[key] = {
            "game_pp": true * 100,
            "methods": result,
            "beats_both": miss["all_history"] + 1e-10
            < min(miss["old_game"], miss["fast"]),
        }
    return scores


def evaluate(source):
    path = source / plan.FORECAST
    require(archive.digest(path.read_bytes()) == plan.LOCK, "changed correction")
    record = archive.read(path)
    require(
        archive.digest((source / plan.HISTORY).read_bytes()) == record["history"],
        "different history",
    )
    fast, past = plan.fast_results(source), plan.historical(source)
    actual = joint(source, fast)
    return compare(actual, fast, past, record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    study.dump(a.out / "correction.json", evaluate(a.source))
