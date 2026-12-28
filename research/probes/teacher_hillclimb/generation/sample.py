"""Estimate a paired change from all forecasts and a random subset of full fits."""

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import consensus_game, stock, uncertainty, votes
from .simulate import DATA

FILE = "sample.csv"
ARMS = ("middle", "agreement")
COLUMNS = (*stock.HEAD[:3], *ARMS, "priority_weight", "uniform_weight", "cell_weight")


def draw(source):
    """Use only the pre-training forecast. Each row is one matched request."""
    raw = (source / uncertainty.FILE).read_bytes()
    require(archive.digest(raw) == uncertainty.FROZEN, "forecasts changed")
    rows = {
        tuple(row[:4]): float(row[-1])
        for row in votes.records(source / uncertainty.FILE, uncertainty.HEAD)
    }
    keys = list(consensus_game.tasks())
    counts = 24 * np.array(
        [[rows[c, e, str(seed), a] for a in ARMS] for c, e, seed in keys]
    )
    require(
        counts.shape == (160, 2)
        and np.all((counts >= 0) & (counts <= 24))
        and np.allclose(counts, np.rint(counts), rtol=0, atol=1e-10),
        "expected 24 forecasts per arm",
    )
    hits = np.rint(counts).astype(int)
    weights = allocation(hits, seed=850000)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(COLUMNS)
    for key, pair, w in zip(keys, hits, weights.T, strict=True):
        writer.writerow([*key, *pair, *w])
    return buf.getvalue().encode(), (hits[:, 0] - hits[:, 1]) / 24, weights


def allocation(hits, *, seed):
    """Take three eighths with certainty and sample one fifth of the remainder."""
    size = len(hits)
    require(
        size in (160, 320)
        and hits.shape == (size, 2)
        and np.issubdtype(hits.dtype, np.integer)
        and ((hits >= 0) & (hits <= 24)).all(),
        "invalid pair forecasts",
    )
    n = size // len(stock.CELLS)
    top = 3 * size // 8
    score = (hits * (24 - hits)).sum(1)
    rng = np.random.default_rng(seed)
    tied, random = rng.permutation(size), rng.permutation(size)
    order = np.lexsort((tied, -score))
    tail = order[top:]
    priority = np.zeros(size, dtype=int)
    priority[order[:top]] = 1
    priority[tail[random[tail].argsort()[: size // 8]]] = 5
    cells = random.reshape(len(stock.CELLS), n)
    by_cell = cells.argsort(axis=1).argsort(axis=1).ravel() < n // 2
    return np.stack([priority, 2 * (random < size // 2), 2 * by_cell])


def estimate(forecast, weight, observed):
    """Supply only the paid differences in their original order. Leave unclipped."""
    paid = weight > 0
    require(
        forecast.ndim == 1
        and forecast.shape == weight.shape
        and observed.shape == (int(paid.sum()),)
        and np.all(np.abs(forecast) <= 1)
        and np.all(weight >= 0)
        and weight.sum() == len(weight)
        and np.isin(observed, [-1, 0, 1]).all(),
        "need one difference per sampled request and a valid design",
    )
    correction = weight[paid] @ (observed - forecast[paid])
    return float((forecast.sum() + correction) / len(weight))


def variance(errors, n, size):
    """Contribution of a simple random sample within one fixed stratum."""
    r = len(errors)
    require(1 <= n <= r <= size, "invalid sample size")
    if n == r:
        return 0.0
    return (r / size) ** 2 * (1 - n / r) * float(errors.var(ddof=1)) / n


def measure(actual, predicted, weights):
    """Full outcomes enter here for the audit, after all selections are fixed."""
    size = len(actual)
    require(
        size in (160, 320)
        and actual.shape == predicted.shape == (size,)
        and weights.shape == (3, size)
        and np.isin(actual, [-1, 0, 1]).all()
        and np.all((weights > 0).sum(1) == size // 2),
        "incomplete audit",
    )
    priority, uniform, cells = weights
    truth = float(actual.mean())

    def summary(weight, corrected=False, stratified=False):
        f = predicted if corrected else np.zeros_like(predicted)
        d = estimate(f, weight, actual[weight > 0])
        if stratified:
            groups = np.array_split(actual - f, len(stock.CELLS))
            v = sum(variance(x, len(x) // 2, size) for x in groups)
        else:
            tail = weight != 1
            n = int((weight[tail] > 0).sum())
            v = variance((actual - f)[tail], n, len(actual))
        return {
            "estimate_pp": 100 * d,
            "error_pp": 100 * (d - truth),
            "rms_pp": 100 * v**0.5,
        }

    estimates = {
        "proposed": summary(priority, corrected=True),
        "priority": summary(priority),
        "uniform_corrected": summary(uniform, corrected=True),
        "uniform": summary(uniform),
        "by_cell": summary(cells, stratified=True),
    }
    if size == 320:
        estimates["cell_corrected"] = summary(cells, corrected=True, stratified=True)
    target = estimates["proposed"]
    rmse = target["rms_pp"]
    return {
        "full_pp": 100 * truth,
        "forecast_pp": 100 * float(predicted.mean()),
        "designs": estimates,
        "passes": rmse <= 2.5
        and rmse < min(estimates[k]["rms_pp"] for k in ("uniform", "by_cell"))
        and abs(target["error_pp"]) <= 5 + 1e-12,
    }


def evaluate(source):
    raw, predicted, weights = draw(source)
    require(raw == (source / FILE).read_bytes(), "sample changed")
    rows = uncertainty.outcomes_by_request(source)
    y = np.array(
        [
            [rows[c, e, str(seed), a][0] for a in ARMS]
            for c, e, seed in consensus_game.tasks()
        ]
    )
    require(np.isin(y, [0, 1]).all(), "invalid success flag")
    return measure(y[:, 0] - y[:, 1], predicted, weights)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("draw", "evaluate"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "draw":
        (args.out / FILE).write_bytes(draw(DATA)[0])
    else:
        study.dump(args.out / "sample.json", evaluate(DATA))
