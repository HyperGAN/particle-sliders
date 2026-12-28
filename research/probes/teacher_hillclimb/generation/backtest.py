"""Retrospective held-out forecast by prompt condition, including refitting in resamples."""

import argparse
import csv
from itertools import chain
from pathlib import Path

import numpy as np

from .. import archive, study, summarize
from ..archive import require
from ..policy import COUNT
from . import economize, forecast, stock, votes
from . import simulate as s
from . import uncertainty as u

FILE = "backtest.csv"
HEADER = [*stock.HEAD, "raw", *(f"{m}_{k}" for m, k in u.GRID)]
PANEL = (len(stock.CELLS), stock.N)


def predict(out):
    """No outcomes from the 240-request game enter this step."""
    bank = u.history()
    with (out / FILE).open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(HEADER)
        for t, head, scenes, coef in chain(
            stock.panel(), stock.panel(supplement=True), economize.panel()
        ):
            raw, p = u.probabilities(t, scenes, coef, bank, u.GRID)
            writer.writerow([*head, raw, *np.rint(24 * p).astype(int)])


def load(source):
    """Match forecasts to archived selections and verify both sets of outcomes."""

    def receipts(model):
        for tag in ("game", "ranking", "budget"):
            for r in votes.records(source / f"{tag}.csv", stock.OUTCOMES):
                if r[0] == model:
                    yield r[1:7], int(r[stock.OUTCOMES.index("nominal")])

    pairs = zip(
        votes.records(source / FILE, HEADER),
        receipts("fast"),
        receipts("stock"),
        strict=True,
    )
    table = {}
    for row, (a, raw), (b, game) in pairs:
        key = tuple(row[:4])
        hits = np.array(row[7:], dtype=int)
        complete = int(row[4]) == COUNT
        require(
            a == b == row[:6]
            and int(row[6]) == raw
            and key not in table
            and raw in (0, 1)
            and game in (0, 1)
            and np.all((hits >= 0) & (hits <= 24))
            and (complete or not (game or raw or hits.any())),
            "invalid held-out prediction",
        )
        table[key] = [game, raw, int(complete), *hits]
    require(len(table) == 2520, "missing historical rows")
    arms = {a for contrast in forecast.CONTRASTS for a in contrast}
    result = {}
    for arm in arms:
        n = stock.N // 2 if arm.startswith("coarse_") else stock.N
        result[arm] = np.array(
            [
                table[c, e, str(seed), arm]
                for c, e, seed in stock.tasks()
                if seed % 1000 < n
            ]
        ).reshape(len(stock.CELLS), n, -1)
    return result


def weights(coarse):
    """First row is the panel itself. Later rows follow the original paired bootstrap."""
    n = stock.N // 2 if coarse else stock.N
    rng = np.random.default_rng(20261226)
    count = summarize.SAMPLES
    w = np.ones((count + 1, *PANEL), dtype=np.uint8)
    for start in range(0, stock.N, n):
        for h in range(len(stock.CELLS)):
            sampled = rng.integers(n, size=(count, n)) + n * np.arange(count)[:, None]
            w[1:, h, start : start + n] = np.bincount(
                sampled.ravel(), minlength=count * n
            ).reshape(count, n)
    return w


def sums(w, values):
    """Sum within each sampled cell without constructing a repeated training set."""
    return (w.transpose(1, 0, 2).astype(float) @ values).transpose(1, 0, 2)


def tune(table, w):
    """Leave a whole condition out, including the other effect and all three arms."""
    rows = np.stack([table[key] for key in ("balanced", "retry", "breadth")], axis=2)
    actual, raw, filled = np.moveaxis(rows[..., :3], -1, 0)
    loss = ((24 * actual[..., None] - rows[..., 3:]) ** 2).sum(2)

    def exclude(data):
        folded = sums(w, data).reshape(len(w), len(s.CONDITIONS), 2, -1)
        return folded.sum(1, keepdims=True) - folded

    # Keep the grid in its published order for ties. Both edits share a winner.
    index = exclude(loss).sum(2).argmin(-1)
    counts = []
    for bit in (0, 1):
        valid = (filled == 1) & (raw == bit)
        counts.extend([(valid * actual).sum(-1), valid.sum(-1)])
    freq = exclude(np.stack(counts, axis=-1)).reshape(len(w), len(stock.CELLS), 2, 2)
    return index.repeat(2, axis=1), (freq[..., 0] + 1) / (freq[..., 1] + 2)


def estimates(values, w, model, rate):
    n = values.shape[1]
    means = sums(w[:, :, :n], values) / n
    game, raw, filled = np.moveaxis(means[..., :3], -1, 0)
    simple = (filled - raw) * rate[..., 0] + raw * rate[..., 1]
    prior = np.take_along_axis(means[..., 3:], model[..., None], -1)[..., 0] / 24
    return np.array([x.mean(1) for x in (game, raw, simple, prior)])


def report(table):
    out = {}
    for label, coarse in (("targeted", False), ("coarse", True)):
        w = weights(coarse)
        model, rate = tune(table, w)
        contrasts = {}
        for a, b in forecast.CONTRASTS:
            if a.startswith("coarse_") != coarse:
                continue
            game, *predicted = estimates(table[a], w, model, rate) - estimates(
                table[b], w, model, rate
            )
            values = {"game_pp": float(game[0] * 100)}
            for tag, p in zip(u.NAMES, predicted, strict=True):
                difference = (game - p) * 100
                lo, hi = np.quantile(difference[1:], [0.025, 0.975]).tolist()
                values[tag] = {
                    "estimate_pp": float(p[0] * 100),
                    "error_pp": round(float(difference[0]), 3),
                    "interval_pp": [round(lo, 3), round(hi, 3)],
                    "inside": lo > -5 + 1e-10 and hi < 5 - 1e-10,
                }
            contrasts[f"{a}_vs_{b}"] = values
        out[label] = {
            "left_out": {
                k: {
                    "winner": int(model[0, 2 * i]),
                    "bootstrap_winners": np.bincount(
                        model[1:, 2 * i], minlength=len(u.GRID)
                    ).tolist(),
                }
                for i, k in enumerate(s.CONDITIONS)
            },
            "contrasts": contrasts,
        }
    return out


def evaluate(source):
    result = report(load(source))
    original = archive.read(source / "forecast.json")
    for panel in result.values():
        for key, values in panel["contrasts"].items():
            ref = original[key]["stock_minus_fast"]
            raw = values["raw"]
            require(
                raw["interval_pp"] == ref["interval_pp"]
                and raw["error_pp"] == ref["difference_pp"],
                "changed raw effect",
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("predict", "evaluate"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "predict":
        predict(args.out)
    else:
        study.dump(args.out / "backtest.json", evaluate(s.DATA))
