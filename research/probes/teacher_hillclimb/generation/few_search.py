"""Screen purchases of 4 to 12 pairs while keeping the same 16 demonstrations."""

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from . import (
    breadth,
    grade_order,
    grade_search,
    middle,
    mode_game,
    simulate,
    stock,
    teaching,
)
from . import few_pairs as few

FILE = "few-search.json"
TABLE = "few-search.csv"
DIGEST = "49e466833d5c5a69e4f830393fb9f6718df23c8840ced7fdc60b01dae1c52db7"


def batch_readings(gram, w, goal, factors):
    """Compare many filters to every scene without materializing G @ W per pair."""
    # ||X W||² = tr(G W Wᵀ), so one row product per filter suffices.
    xy = gram @ goal
    energy = np.sum(xy * goal, axis=(1, 2))
    require((energy > 1e-12).all(), "zero reference")
    cross = w.reshape(len(w), -1) @ xy.reshape(len(xy), -1).T
    ww = w @ w.transpose(0, 2, 1)
    square = ww.reshape(len(w), -1) @ gram.reshape(len(gram), -1).T
    gain = cross / energy
    spill = np.sqrt(np.maximum(0.0, square / energy - gain**2))

    # Match the original accumulation order at classification boundaries.
    levels = np.array(factors)
    require(np.isfinite(levels).all() and (levels > 0).all(), "nonpositive dose")

    def borderline(values, limits):
        cuts = np.sort((np.array(limits)[:, None] / levels).ravel())
        left = np.searchsorted(cuts, values - 1e-9)
        right = np.searchsorted(cuts, values + 1e-9)
        return (left != right).any(axis=1)

    near = borderline(gain, [1 - pixels.GAIN_TOLERANCE, 1 + pixels.GAIN_TOLERANCE])
    near |= borderline(spill, [pixels.SPILL_LIMIT])
    if near.any():
        gain[near], spill[near] = pixels.readings(gram, w[near, None], goal)
    return gain, spill


def sweep(boards, e, weights, errors, factors, *, original=False):
    """Reuse each candidate's dose and spill across all positive multipliers."""
    goal = pixels.filters(e)[0]
    samples = weights[:, None] + np.concatenate([np.zeros((1, 13, 3)), errors])
    require(samples.shape == (len(weights), 3, 13, 3), "need two historical errors")
    f = np.array(factors)[None, None, :]
    trials = samples.reshape(-1, 13, 3)
    hit = np.ones((len(trials), len(factors)), bool)
    for gram in boards:
        if original:
            a, b = pixels.readings(gram, trials[:, None], goal)
        else:
            a, b = batch_readings(gram, trials, goal, factors)
        yes = pixels.passing(a[:, :, None] * f, b[:, :, None] * f)
        cells = yes.reshape(len(hit), 4, 16, len(factors)).sum(2)
        hit &= (cells.min(1) >= 8) & (cells.sum(1) >= 52)
    passed = hit.reshape(len(weights), 3, len(factors)).astype(int)
    return np.stack([2 * passed[:, 0], passed[:, 1:].sum(1)], axis=2)


def candidates(t, n, boards, errors, *, source, original=False):
    mask, groups, positions, checks = few.draw(t, n, source=source)
    cost = (len(mask) + int(mask.sum()), len(checks), int(len(groups.ids) < n))
    if cost[2]:
        predictions = np.zeros((len(few.GRID) // len(few.SIZES), 2), int)
    else:
        filters = []
        for k in few.KEEP:
            values = few.base_weights(groups, positions[:k], few.SHAPES)
            filters.extend(values[key][0] for key in few.SHAPES)
        predictions = sweep(
            boards, t.effect, np.stack(filters), errors, few.FACTORS, original=original
        ).reshape(-1, 2)
    return cost, predictions


def reference(t, boards, errors, *, source, original=False):
    rule = few.REFERENCE
    alt = few.simulate_choice(t, rule, source=source)
    (original,) = grade_search.estimates(
        t,
        [grade_search.locked(source)["few"]],
        floor=16,
        stop_order=grade_order.locked(source),
    )
    require(alt.record() == original.record(), "different 16-pair reference")
    price = alt.starts + len(alt.paid)
    if alt.weight is None:
        return (price, len(alt.checks), 1), np.zeros(2, int)
    outcome = sweep(
        boards,
        t.effect,
        alt.weight[None],
        errors * rule.multiplier,
        [1],
        original=original,
    )
    return (price, len(alt.checks), 0), outcome[0, 0]


def choose(out, counts, baseline, costs):
    """Integer half-hits. Reject a candidate that misses either benchmark."""
    n = middle.DEV
    size = n * len(stock.CELLS)
    require(
        counts.shape == (len(few.GRID), len(stock.CELLS), 2)
        and baseline.shape == counts.shape[1:]
        and 0 <= counts.min() <= counts.max() <= 2 * n,
        "wrong development table",
    )
    totals = counts.sum(1)
    minimum = counts.min((1, 2))
    gap = counts - baseline

    def key(j):
        return (
            totals[j].min(),
            totals[j].sum(),
            minimum[j],
            -abs(round(few.GRID[j].multiplier * 40) - 40),
        )

    def qualifies(i):
        return bool(
            gap[i].sum(0).min() * 100 >= -3 * size and gap[i].min() * 100 >= -10 * n
        )

    best = [
        max((i for i, rule in enumerate(few.GRID) if rule.count == k), key=key)
        for k in few.SIZES
    ]
    possible = [i for i in best if qualifies(i)]
    winner = possible[0] if possible else max(best, key=key)
    with (out / TABLE).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [*asdict(few.REFERENCE), "direct", "two", "min_cell", "min_cell_change"]
        )
        for i, rule in enumerate(few.GRID):
            writer.writerow(
                [
                    *asdict(rule).values(),
                    *totals[i] / 2,
                    minimum[i] / 2,
                    gap[i].min() / 2,
                ]
            )

    def summary(rule, z):
        return {
            "rule": asdict(rule),
            "totals": (z.sum(0) / 2).tolist(),
            "by_cell": (z / 2).tolist(),
            "cost": dict(
                zip(
                    ("renders", "checks", "short"),
                    map(int, costs[rule.count]),
                    strict=True,
                )
            ),
        }

    return {
        "comparisons": len(few.GRID) * size,
        "requests": size,
        "cells": [list(c) for c in stock.CELLS],
        "winner": asdict(few.GRID[winner]),
        "qualified": bool(possible),
        "reference": summary(few.REFERENCE, baseline),
        "by_count": [
            {**summary(few.GRID[j], counts[j]), "qualified": qualifies(j)} for j in best
        ],
        "table_sha256": archive.digest((out / TABLE).read_bytes()),
    }


def develop(out, source, *, original=False):
    design = teaching.locked(source)
    photos = mode_game.first(source)
    panels = len(stock.CELLS)
    results = np.zeros((len(few.GRID), panels, 2), int)
    baseline = np.zeros((panels, 2), int)
    costs = {n: np.zeros(3, int) for n in (*few.SIZES, 16)}
    for c, e, seed in middle.tasks(True):
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        bank = (t.test, photos)
        errors = design.errors(e, False)
        j = stock.CELLS.index((c, e))
        price, comparison = reference(t, bank, errors, source=source, original=original)
        costs[16] += price
        baseline[j] += comparison
        sections = []
        for n in few.SIZES:
            cost, prediction = candidates(
                t, n, bank, errors, source=source, original=original
            )
            costs[n] += cost
            sections.append(prediction)
        results[:, j] += np.concatenate(sections)
    return choose(out, results, baseline, costs)


def locked(source=simulate.DATA):
    path = source / FILE
    require(
        archive.digest(path.read_bytes()) == DIGEST, "changed small-collection search"
    )
    rule = few.Rule(**archive.read(path)["winner"])
    require(rule in few.GRID, "unknown policy")
    return rule


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument(
        "--original", action="store_true", help="use the initial per-scene arithmetic"
    )
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    study.dump(a.out / FILE, develop(a.out, a.source, original=a.original))
