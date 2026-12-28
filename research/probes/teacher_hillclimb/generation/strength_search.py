"""Search one requested strength at two prices with errors from two exact fits."""

import argparse
from pathlib import Path

import numpy as np

from .. import pixels, study
from ..archive import require
from . import middle, mode_game, simulate, stock, teaching, units
from . import recovery as r

FILE = "strength-search.json"
PRICES = ("paid", "full")
TICKS = np.arange(32, 45)
ORIGINAL = 40


def predict(boards, e, w, errors):
    """Rows of multipliers, then the direct prediction and each trained prediction."""
    if w is None:
        return np.zeros((len(TICKS), 3), dtype=int)
    goal = units.goal(e)
    estimates = w[None] * TICKS[:, None, None] / ORIGINAL
    rows = estimates[:, None] + np.concatenate([np.zeros((1, 13, 3)), errors])
    trials = rows.reshape(-1, 1, 13, 3)
    ok = np.ones(len(trials), bool)
    for gram in boards:
        require(np.all(r.region.energy(gram, goal) > 1e-12), "zero reference")
        passing = pixels.passing(*pixels.readings(gram, trials, goal))
        counts = passing.reshape(len(ok), 4, 16).sum(-1)
        ok &= (counts.sum(-1) >= 52) & (counts.min(-1) >= 8)
    return ok.reshape(len(TICKS), 3).astype(int)


def select(sums, n):
    """Equal cell weights. Game counts average over the two errors on each draw."""
    require(sums.shape == (2, len(stock.CELLS), len(TICKS), 3) and n > 0, "wrong shape")
    direct = sums[..., 0].sum(axis=1)
    game = sums[..., 1:].mean(axis=-1)
    totals = game.sum(axis=1)
    i = int(np.flatnonzero(TICKS == ORIGINAL)[0])
    j = max(
        range(len(TICKS)),
        key=lambda k: (
            totals[:, k].min(),
            totals[:, k].mean(),
            direct[:, k].min(),
            -abs(TICKS[k] - ORIGINAL),
        ),
    )
    gain = 100 * (totals[:, j] - totals[:, i]) / (n * len(stock.CELLS))
    worst = 100 * (game[:, :, j] - game[:, :, i]).min(axis=1) / n
    control = 100 * (direct[:, j] - direct[:, i]) / (n * len(stock.CELLS))
    return {
        "factor": float(TICKS[j] / ORIGINAL),
        "gain_pp": dict(zip(PRICES, gain.tolist(), strict=True)),
        "worst_cell_pp": dict(zip(PRICES, worst.tolist(), strict=True)),
        "direct_gain_pp": dict(zip(PRICES, control.tolist(), strict=True)),
        "qualifies": bool(
            gain.max() >= 5 and worst.min() >= -5 and control.min() >= -5
        ),
        "counts": [
            {
                "factor": float(t / ORIGINAL),
                **{
                    a: {
                        "direct": int(direct[h, k]),
                        "predicted": float(totals[h, k]),
                        "by_cell": sums[h, :, k].tolist(),
                    }
                    for h, a in enumerate(PRICES)
                },
            }
            for k, t in enumerate(TICKS)
        ],
    }


def develop(source):
    design = teaching.locked(source)
    images = mode_game.first(source)
    totals = np.zeros((2, len(stock.CELLS), len(TICKS), 3), int)
    prices = dict.fromkeys(PRICES, 0)
    for c, e, seed in middle.tasks(True):
        drawings, estimates = r.collect(source, r.REGULAR, c, e, seed)
        j = stock.CELLS.index((c, e))
        for i, arm in enumerate(PRICES):
            item = estimates[arm]
            prices[arm] += item.starts + len(item.paid)
            totals[i, j] += predict(
                (drawings, images), e, item.weight, design.errors(e, False)
            )
    return {
        "cells": [list(x) for x in stock.CELLS],
        "draws_per_cell": middle.DEV,
        "renders": prices,
        **select(totals, middle.DEV),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    study.dump(args.out / FILE, develop(args.source))
