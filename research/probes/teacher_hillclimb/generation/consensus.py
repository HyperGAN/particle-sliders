"""Suppress variable components of a common RGB edit. Work from paid observations."""

import argparse
import csv
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..policy import COUNT
from ..summarize import paired
from . import agreement, breadth, retry, saving
from . import simulate as s

K = (0, 0.25, 0.5, 1, 2, 4)
QUANTILES = (None, 0.25, 0.5, 0.75, 0.875)
MIX = (0.5, 1.0)
ARMS = ("agreement", "full_common", "minimum", "pooled", "rotated", "common")


@dataclass(frozen=True)
class Rule:
    strength: float
    quantile: float | None
    mix: float


GRID = tuple(Rule(*row) for row in product(K, QUANTILES, MIX))


def estimates(gram, cross, rules):
    """Calculate one common edit per rule from X'X and X'Y on 16 scenes."""
    return scaled(gram, cross, rules)[0]


def scaled(
    gram, cross, rules, *, direction=None, scale_on_direction=False, required=COUNT
):
    """All paid examples determine the metric. Optionally restrict reference lengths."""
    require(
        gram.ndim == cross.ndim == 3
        and type(required) is int
        and 1 <= required <= COUNT
        and gram.shape[0] == required
        and gram.shape[1] == gram.shape[2] > 0
        and cross.shape == (*gram.shape[:2], 3)
        and np.isfinite(gram).all()
        and np.isfinite(cross).all(),
        "invalid teacher products",
    )
    require(rules and all(r in GRID for r in rules), "unknown consensus rule")
    a = np.linalg.solve(gram + 0.001 * np.eye(gram.shape[1]), cross)
    rows = a
    if direction is not None:
        ids = np.asarray(direction)
        require(
            ids.ndim == 1
            and ids.dtype.kind in "iu"
            and len(ids) > 0
            and np.all((ids >= 0) & (ids < required))
            and len(np.unique(ids)) == len(ids),
            "invalid direction rows",
        )
        rows = a[ids]
    center = np.median(rows, axis=0)
    mad = np.median(np.abs(rows - center), axis=0)
    # Above 2 even the smallest nonzero shrinkage (0.25) sets a tap to
    # zero. Cap the ratio before squaring so tiny centers remain finite
    # and the unshrunk rule never multiplies zero by infinity.
    with np.errstate(over="ignore"):
        relative = np.divide(
            mad, np.abs(center), out=np.zeros_like(mad), where=center != 0
        )
    relative = np.minimum(relative, 2.0)
    k = np.array([r.strength for r in rules])[:, None, None]
    w = center * np.maximum(0, 1 - k * relative**2)
    bank = gram.mean(0)

    def norm(z):
        return np.sqrt(np.maximum(0, (z * (bank @ z)).sum(axis=(1, 2))))

    reference = norm(rows if scale_on_direction else a)
    goals = dict(zip(QUANTILES[1:], np.quantile(reference, QUANTILES[1:]), strict=True))
    scale = norm(w)
    desired = np.array(
        [goals.get(r.quantile, size) for r, size in zip(rules, scale, strict=True)]
    )
    ratio = np.divide(desired, scale, out=np.ones_like(scale), where=scale > 0)
    result = w * ratio.clip(0.5, 1.5)[:, None, None]
    require(np.isfinite(result).all(), "nonfinite common filter")
    return result, ((ratio < 0.5) | (ratio > 1.5) | ((scale == 0) & (desired > 0)))


def clean(x, differences, rule):
    """Public array interface. Mix the same estimate into each actual response."""
    raw = np.asarray(differences)
    require(raw.dtype.kind in "fi", "use signed RGB differences")
    x, y = (np.asarray(a, dtype=np.float64) for a in (x, raw))
    require(
        x.ndim == y.ndim == 3 and x.shape[1] > 0 and y.shape == (*x.shape[:2], 3),
        "need neutral features and matching RGB changes",
    )
    xt = x.transpose(0, 2, 1)
    w = estimates(xt @ x, xt @ y, [rule])[0]
    return (1 - rule.mix) * y + rule.mix * (x @ w)


def targets(gram, coef, rule, *, rotation=None):
    """Simulator shorthand for rendering Y = X @ coef and calling clean."""
    if len(gram) < COUNT:
        return coef, None
    if rule is None:
        w = pixels.fit(gram, coef)
        return np.broadcast_to(w, coef.shape), w
    cross = gram @ coef
    if rotation is not None:
        gram, cross = rotation.T @ gram @ rotation, rotation.T @ cross
    w = estimates(gram, cross, [rule])[0]
    if rotation is not None:
        w = rotation @ w
    return (1 - rule.mix) * coef + rule.mix * w, w


def choices(task, reader, scoring, rank):
    view = saving.view(task, reader)
    order = retry.schedule(32, task.seed)
    short = saving.minimum(view.valid, order)
    full = saving.buy(view, order, None)
    require(
        not (short & ~full).any()
        and ((short & view.valid).any(1).sum() >= COUNT)
        == ((full & view.valid).any(1).sum() >= COUNT),
        "changed ability to fill",
    )
    return [
        (saving.choose(task, view, mask, scoring, rank), mask) for mask in (full, short)
    ]


def tasks(dev):
    for i, (c, e) in enumerate(saving.CELLS):
        for j in range(32 if dev else s.N):
            yield c, e, (800000 if dev else 810000) + 1000 * i + j


def search_scores(test, goal, gram, cross):
    """All rules in parallel. The test bank and goal enter scoring only."""
    if len(gram) < COUNT:
        return np.zeros((len(GRID), 2), dtype=int)
    w = estimates(gram, cross, GRID)
    mix = np.array([rule.mix for rule in GRID])[:, None, None]
    moment = gram.sum(0)
    rhs = mix * (moment @ w) + (1 - mix) * cross.sum(0)
    fit = np.linalg.solve(moment + 0.001 * np.eye(len(moment)), rhs)
    passing = pixels.passing(*pixels.readings(test, fit[:, None], goal))
    return np.stack(([s.works(row) for row in passing], passing.sum(1)), axis=1)


def develop():
    scoring, rank = study.locked()[1], agreement.ranks()[1]
    totals = np.zeros((len(GRID), len(saving.READERS), 2), dtype=int)
    for c, e, seed in tasks(True):
        task = s.draw(e, c, seed, n=breadth.STREAM)
        for j, reader in enumerate(saving.READERS):
            _, (ids, _) = choices(task, reader, scoring, rank)
            scenes, coef = s.teachers(task, ids)
            gram = task.gram[scenes]
            totals[:, j] += search_scores(
                task.test, pixels.filters(e)[0], gram, gram @ coef
            )
    winner = max(range(len(GRID)), key=lambda i: tuple(totals[i].sum(0)))
    return {
        "winner": winner,
        "trace": [
            {
                "rule": asdict(rule),
                **{
                    reader: {"raw": int(wins), "scenes": int(hits)}
                    for reader, (wins, hits) in zip(saving.READERS, row, strict=True)
                },
            }
            for rule, row in zip(GRID, totals, strict=True)
        ],
    }


def locked():
    data = archive.read(s.DATA / "consensus.json")
    row = data["trace"][data["winner"]]
    rule = Rule(**row["rule"])
    require(GRID[data["winner"]] == rule, "different grid")
    return rule


def variants(task, reader, scoring, rank, rule):
    (full, _), (ids, paid) = choices(task, reader, scoring, rank)
    more, unaltered = s.teachers(task, full)
    scenes, coef = s.teachers(task, ids)
    rotation, _ = np.linalg.qr(
        np.random.default_rng([task.seed, 997]).normal(size=(13, 13))
    )
    high = targets(task.gram[more], unaltered, rule)[0]
    gram = task.gram[scenes]
    yield 96, more, unaltered
    yield 96, more, high
    cost = 32 + int(paid.sum())
    yield cost, scenes, coef
    yield cost, scenes, targets(gram, coef, None)[0]
    yield cost, scenes, targets(gram, coef, rule, rotation=rotation)[0]
    yield cost, scenes, targets(gram, coef, rule)[0]


def compare(costs, delta):
    require(
        costs.shape == delta.shape
        and delta.ndim == 2
        and np.isin(delta, (-1, 0, 1)).all()
        and (costs >= 64).all()
        and (costs <= 96).all(),
        "invalid comparison",
    )
    stats = paired(delta)
    worst = delta.mean(axis=1).min()
    return {
        **stats,
        "worst_cell_pp": round(100 * float(worst), 3),
        "cost_mean": round(float(costs.mean()), 5),
        "saving_pct": round(100 * (1 - float(costs.mean()) / 96), 4),
        "cost_gate": bool(
            costs.mean() <= 76.8 and stats["interval_pp"][0] > -2 and worst >= -0.05
        ),
        "gain_gate": bool(
            delta.mean() >= 0.05 and stats["interval_pp"][0] > 0 and worst >= -0.05
        ),
    }


def confirm(out):
    scoring, rank, rule = study.locked()[1], agreement.ranks()[1], locked()
    rows = []
    for c, e, seed in tasks(False):
        task = s.draw(e, c, seed, n=breadth.STREAM)
        for reader in saving.READERS:
            pairs = variants(task, reader, scoring, rank, rule)
            for arm, (cost, scenes, coef) in zip(ARMS, pairs, strict=True):
                rows.append(
                    [reader, c, e, seed, arm, cost, *s.evaluate(task, scenes, coef)]
                )
    with (out / "consensus-test.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(saving.COLUMNS)
        writer.writerows(rows)
    by_reader = {}
    for reader in saving.READERS:
        data = np.array([r[5:8] for r in rows if r[0] == reader]).reshape(
            len(saving.CELLS), s.N, len(ARMS), 3
        )
        cost, teachers, raw = data.transpose(3, 0, 1, 2)
        require(
            (teachers == teachers[:, :, :1]).all()
            and not ((teachers < COUNT) & (raw != 0)).any()
            and (cost[:, :, :2] == 96).all()
            and (cost[:, :, 2:] == cost[:, :, -1:]).all(),
            "invalid trial",
        )
        by_reader[reader] = {
            "raw_by_cell": {
                f"{c}/{e}": dict(zip(ARMS, cell.sum(0).tolist(), strict=True))
                for (c, e), cell in zip(saving.CELLS, raw, strict=True)
            },
            "raw": dict(zip(ARMS, raw.sum((0, 1)).tolist(), strict=True)),
            "incomplete": int((teachers[:, :, 0] < COUNT).sum()),
            "common_against": {
                arm: compare(cost[:, :, -1], raw[:, :, -1] - raw[:, :, i])
                for i, arm in enumerate(ARMS[:-1])
            },
        }
    study.dump(out / "consensus-test.json", by_reader)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dev", "test"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "dev":
        study.dump(args.out / "consensus.json", develop())
    else:
        confirm(args.out)
