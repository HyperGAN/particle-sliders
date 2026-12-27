"""Choose the price and aggregation rule on six old collections per tint."""

import argparse
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from . import color, confirm, marginal, positive, prints, simulate, standards

FILE = "collection-search.json"
DIGEST = "e8ef62a54df4044c75acb0d3c4bfdfcc34dabb2039450fef1a7ec6d8470ad6ae"
BLOCKS = (*prints.BLOCKS, *confirm.BLOCKS)
ORDERS = 128
STATS = ("median", "mean", "trim10", "trim25")
KEEP = (1.0, 0.75, 0.5)
COSTS = (16, 24, 32)


@dataclass(frozen=True)
class Rule:
    cost: int
    statistic: str
    keep: float

    def __post_init__(self):
        require(
            type(self.cost) is int
            and self.cost in COSTS
            and self.statistic in STATS
            and self.keep in KEEP,
            "unknown print estimator",
        )


ORIGINAL = Rule(32, "median", 1.0)
GRID = tuple(Rule(*r) for r in product(COSTS, STATS, KEEP))


def bands(items):
    """Take only clear positives, allowing either brightness band to be absent."""
    require(
        all(r["grade"] in (-1, 0, 1, 2) and len(r["bands"]) == 2 for r in items),
        "invalid print readings",
    )
    values = []
    for j in range(2):
        sample = [
            r["bands"][j]
            for r in items
            if r["grade"] == 2 and r["bands"][j] is not None
        ]
        require(
            not sample
            or (
                np.shape(sample) == (len(sample), 3)
                and np.isfinite(sample).all()
                and np.max(np.abs(sample)) <= 1
            ),
            "invalid chroma",
        )
        values.append(np.sort(np.asarray(sample).reshape(-1, 3), axis=0))
    return values


def knots(values, stat):
    """Values are sorted separately by channel within a brightness band."""
    if min(map(len, values)) < 3:
        return None
    result = []
    for v in values:
        if stat == "median":
            point = np.median(v, axis=0)
        else:
            removed = len(v) * {"mean": 0, "trim10": 10, "trim25": 25}[stat] // 100
            point = v[removed : len(v) - removed].mean(0)
        result.append(color.chroma(point))
    return np.array(result)


def weight(points, keep):
    if points is None:
        return None
    if keep != 1:
        center = points.mean(0)
        points = center + keep * (points - center)
    return color.curve(points)


def estimate(items, rule):
    """Each item is a single paid attempt. Count failed calls as missing."""
    require(len(items) == rule.cost, "different purchase count")
    values = bands([r for r in items if r is not None])
    w = weight(knots(values, rule.statistic), rule.keep)
    return positive.Print(rule.cost, tuple(map(len, values)), w)


def collect(style, render_one, rule):
    """Call render_one(index) once for each positive, in order. No neutral needed."""
    require(style in marginal.TINTS, "unknown tint")
    items = []
    for i in range(rule.cost):
        rgb = render_one(i)
        items.append(None if rgb is None else positive.read_one(rgb, style))
    return estimate(items, rule)


def fast_scores(gram, goals, effect, weights):
    """Count missing maps as failures. Compare unit-strength, unclipped outputs."""
    require(gram.shape == (64, 4, 4), "need 64 scenes")
    maps = np.stack([np.zeros((4, 3)) if w is None else w for w in weights])
    require(
        maps.shape == (len(weights), 4, 3) and np.isfinite(maps).all(),
        "invalid print map",
    )
    wrong = np.zeros(len(weights), dtype=bool)
    for target, goal in goals.items():
        ok = pixels.passing(*pixels.readings(gram, maps[:, None], goal))
        total = ok.sum(1)
        passed = (total >= 52) & (ok.reshape(-1, 16, 4).sum(1).min(1) >= 8)
        if target == effect:
            correct, scenes = passed, total
        else:
            wrong |= passed
    return correct, wrong, scenes


def scores(gram, goals, block, effect, purchases):
    require(len(purchases) == 32, "need one full collection")
    rng = np.random.default_rng(1690000 + BLOCKS.index(block))
    orders = [rng.permutation(32) for _ in range(ORDERS)]
    rows = []
    for n in COSTS:
        # For the full collection only order changes. Sorting makes all 128 identical.
        repeats = ORDERS if n == 32 else 1
        sizes = [
            bands([purchases[i] for i in order[:n]]) for order in orders[::repeats]
        ]
        for stat in STATS:
            points = [knots(v, stat) for v in sizes]
            for keep in KEEP:
                maps = [weight(pair, keep) for pair in points]
                good, bad, scenes = fast_scores(gram, goals, effect, maps)
                rows.append([int(x.sum()) * repeats for x in (good, bad, scenes)])
    return np.asarray(rows)


def choose(counts):
    """Rank integer totals. Equal numbers of requests per tint and per rule."""
    candidates = []
    for rule, totals in zip(GRID, counts, strict=True):
        if rule == ORIGINAL or totals[:, 1].any():
            continue
        worst = int(totals[:, 0].min())
        candidates.append(
            (rule, worst, int(totals[:, 0].sum()), int(totals[:, 2].sum()))
        )
    require(candidates, "no eligible challenger")
    best = max(r[1] for r in candidates)
    allowed = [r for r in candidates if 100 * (best - r[1]) <= 3 * len(BLOCKS) * ORDERS]
    # Stable tie break by grid order within a price.
    return min(allowed, key=lambda r: (r[0].cost, -r[1], -r[2], -r[3]))[0]


def search(source):
    gram = standards.bank(archive.read(source / "color-test.json"), "test")
    goals = standards.standards(source)
    groups = {}
    for dev in (True, False):
        for b, e, lookup in positive.catalog(source, dev):
            items = [lookup[key] for key in positive.jobs(b, e, "suffix")]
            groups[b, e] = scores(gram, goals, b, e, items)
    totals = np.stack(
        [sum(groups[b, e] for b in BLOCKS) for e in marginal.TINTS], axis=1
    )
    return {
        "per_tint": len(BLOCKS) * ORDERS,
        "challenger": asdict(choose(totals)),
        "grid": [
            {
                **asdict(rule),
                **{
                    e: dict(
                        zip(("passes", "wrong", "scenes"), row.tolist(), strict=True)
                    )
                    for e, row in zip(marginal.TINTS, counts, strict=True)
                },
            }
            for rule, counts in zip(GRID, totals, strict=True)
        ],
    }


def locked(source=simulate.DATA):
    require(
        archive.digest((source / FILE).read_bytes()) == DIGEST, "changed print search"
    )
    return Rule(**archive.read(source / FILE)["challenger"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    study.dump(args.out / FILE, search(args.source))
