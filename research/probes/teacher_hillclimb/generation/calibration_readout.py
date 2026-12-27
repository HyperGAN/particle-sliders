"""Separate training-seed sensitivity from uncertainty about test requests."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..summarize import paired
from . import calibration as cal
from . import (
    few_game,
    placement_game,
    product_readout,
    region,
    simulate,
    sparse_game,
    stock,
    votes,
)
from .recovery_readout import METRICS

TESTS = {
    "retaught": product_readout.STRESS,
    "product": {k: product_readout.TESTS[k] for k in product_readout.PRIMARY},
    "placement": {"location": ("both", "fixed_both")},
}
TASKS = {
    "retaught": few_game.tasks,
    "product": sparse_game.tasks,
    "placement": placement_game.tasks,
}


def mass_inside(by_edit, actual, n, k):
    """Probability of strict ±5 points on fixed cases. Integers keep boundary ties out."""
    offset = 0
    mass = np.array([1.0])
    for deltas in by_edit:
        low = int(min(deltas))
        distribution = np.bincount(np.asarray(deltas) - low) / len(deltas)
        for _ in range(k):
            offset += low
            mass = np.convolve(mass, distribution)
    require(abs(mass.sum() - 1) < 1e-10, "incomplete calibration mass")
    error = np.arange(len(mass)) + offset - k * actual
    return round(float(mass[20 * abs(error) < k * n].sum()), 8)


def sensitivity(cells, actual, delta, original):
    forecast = delta.mean(-1)
    by_edit = [
        delta[[e == edit for c, e in cells]].sum(axis=(0, 1))
        for edit in sorted({e for c, e in cells})
    ]
    require(
        np.isclose(sum(a.mean() for a in by_edit), forecast.sum()), "unbalanced history"
    )
    errors = paired(actual - forecast)
    detail = {}
    for edit in sorted({e for _, e in cells}):
        take = [e == edit for _, e in cells]
        observed = actual[take]
        detail[edit] = {
            "game_pp": round(100 * float(observed.mean()), 3),
            "original_pp": round(100 * float(original[take].mean()), 3),
            "historical_pp": round(100 * float(forecast[take].mean()), 3),
            "original_error": paired(observed - original[take]),
            "historical_error": paired(observed - forecast[take]),
        }
    return {
        "by_edit": detail,
        "game_pp": round(100 * float(actual.mean()), 3),
        "original_pp": round(100 * float(original.mean()), 3),
        "historical_pp": round(100 * float(forecast.mean()), 3),
        "error_pp": errors["difference_pp"],
        "interval_pp": errors["interval_pp"],
        "seeds_per_edit": delta.shape[-1],
        "probability_inside": {
            str(k): mass_inside(by_edit, int(actual.sum()), actual.size, k)
            for k in (2, 8)
        },
    }


def read(source, name):
    path = source / cal.PLAN
    require(archive.digest(path.read_bytes()) == cal.FROZEN, "changed predictions")
    predictions = {}
    for tag, *row in votes.records(path, cal.COLUMNS):
        if tag == name:
            key = tuple(row[:6])
            require(key not in predictions, "repeated prediction")
            predictions[key] = row[6:]
    result = {a: [] for a in cal.ARMS[name]}
    for file in [name, "sparse"] if name == "product" else [name]:
        for row in votes.records(source / (file + ".csv"), [*stock.HEAD, *METRICS]):
            arm = row[3]
            if arm in result:
                forecast = predictions.pop(tuple(row[:6]))
                result[arm].append((*row[:3], int(row[8]), *forecast))
    expected = [(c, e, str(s)) for c, e, s in TASKS[name]()]
    require(
        not predictions
        and len(expected) == 1000
        and all([r[:3] for r in rows] == expected for rows in result.values()),
        "mismatched games",
    )
    return result


def arrays(rows, index, shape, count):
    bits = np.array([list(row[6 + index]) for row in rows], int)
    old = np.array([int(row[4 + index]) for row in rows])
    require(
        np.isin(bits, [0, 1]).all() and np.isin(old, [0, 1, 2]).all(),
        "invalid prediction",
    )
    return bits.reshape(*shape, count), old.reshape(shape) / 2


def evaluate(source):
    report = {}
    for name, tests in TESTS.items():
        data = read(source, name)
        location = name == "placement"
        cells = region.CELLS if location else stock.CELLS
        shape = (len(cells), 1000 // len(cells))
        observed = {
            a: np.array([row[3] for row in x]).reshape(shape) for a, x in data.items()
        }
        for key, (a, b) in tests.items():
            actual = observed[a] - observed[b]
            report[key] = {}
            for index, method in enumerate(("product", "add")):
                count = 40 if location else 160
                x, u = arrays(data[a], index, shape, count)
                y, v = arrays(data[b], index, shape, count)
                report[key][method] = sensitivity(cells, actual, x - y, u - v)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    study.dump(a.out / "calibration.json", evaluate(a.source))
