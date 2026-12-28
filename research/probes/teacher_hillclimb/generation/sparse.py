"""Estimate one map using the strongest feature rows of the measured edit."""

import argparse
from pathlib import Path

import numpy as np

from .. import study
from ..archive import require
from . import breadth, few_pairs, few_search, mode_game, simulate, stock, teaching

CUTS = (0, 0.15, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65)
SIZES = (6, 8, 10, 12)
ARTIFACT = "sparse-dev.json"


def prune(gram, w, threshold=0.5):
    """Remove small RGB rows, then partly restore the original RMS response."""
    require(
        w.shape == (13, 3)
        and gram.shape == (13, 13)
        and np.isfinite(w).all()
        and np.isfinite(gram).all()
        and 0 <= threshold <= 1,
        "invalid filter, products or threshold",
    )
    norms = np.linalg.norm(w, axis=1)
    keep = norms >= threshold * norms.max()
    return restore(gram, w, keep)


def restore(gram, w, keep):
    """Match the original response length after a choice of feature rows."""
    if keep.all():
        return w.copy()
    reduced = np.where(keep[:, None], w, 0)
    before, after = ((z * (gram @ z)).sum() for z in (w, reduced))
    if after <= 0:
        return reduced
    return reduced * np.clip(np.sqrt(max(0.0, before) / after), 0.8, 1.2)


def rule(count):
    require(count in SIZES, "unknown price")
    return few_pairs.Rule(count, 6, 0, 0.875, False, 0.95)


def run(start, edit, ask, *, seed, count=8, actions=None):
    """The paid collector. Training, if needed, still takes 16 demonstrations."""
    return few_pairs.run(
        start, edit, ask, seed=seed, actions=actions, rule=rule(count), refine=prune
    )


def develop(source):
    """Repeat the last exploratory cutoff sweep, before seeing the trained results."""
    ref = few_search.locked(source)
    design = teaching.locked(source)
    photos = mode_game.first(source)
    scores = np.zeros((len(SIZES), len(CUTS), len(stock.CELLS), 2), int)
    baseline = np.zeros((len(stock.CELLS), 2), int)
    costs = np.zeros((len(SIZES), 3), int)
    for j, (c, e) in enumerate(stock.CELLS):
        for i in range(128):
            t = simulate.draw(e, c, 2010000 + j * 1000 + i, n=breadth.STREAM)
            weights = []
            for k, n in enumerate(SIZES):
                paid, groups, positions, checks = few_pairs.draw(t, n, source=source)
                costs[k] += (len(paid) + paid.sum(), len(checks), len(groups.ids) < n)
                _, w, _ = few_pairs.estimate(groups, positions, rule(n))
                if w is None:
                    weights.extend(np.zeros((len(CUTS), 13, 3)))
                else:
                    gram = groups.gram.mean(0)
                    weights.extend(prune(gram, w, x) for x in CUTS)
                if n == ref.count:
                    _, v, _ = few_pairs.estimate(groups, positions, ref)
                    reference = np.zeros((13, 3)) if v is None else v
            estimates = np.stack([*weights, reference])
            values = few_search.sweep(
                (t.test, photos), e, estimates, design.errors(e, False) * 0.95, (1,)
            )[:, 0]
            values[~estimates.any(axis=(1, 2))] = 0
            scores[:, :, j] += values[:-1].reshape(len(SIZES), len(CUTS), 2)
            baseline[j] += values[-1]
    return {
        "cells": [list(k) for k in stock.CELLS],
        "requests_per_cell": 128,
        "reference": (baseline / 2).tolist(),
        "counts": [
            {
                "pairs": n,
                "renders": int(costs[k, 0]),
                "grades": int(costs[k, 1]),
                "short": int(costs[k, 2]),
                "cuts": [
                    {
                        "threshold": cut,
                        "totals": (a.sum(0) / 2).tolist(),
                        "worst_change": float((a - baseline).min() / 2),
                        "cells": (a / 2).tolist(),
                    }
                    for cut, a in zip(CUTS, scores[k], strict=True)
                ],
            }
            for k, n in enumerate(SIZES)
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    study.dump(args.out / ARTIFACT, develop(args.source))
