"""Spend the same number of attempts where the observed teaching examples are weak."""

import argparse
import csv
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..policy import TREATMENTS, Pool, choose
from . import menu
from . import simulate as s

DEV = 24
ARMS = ("clean", "fixed", "balanced", "adaptive", "placebo", "retry")


@dataclass(frozen=True)
class Plan:
    start: int = 2
    cap: int = 6
    batch: int = 4
    reward: str = "clear"
    charge: float = 0.1


GRID = {
    "start": (1, 2),
    "cap": (4, 5, 6),
    "batch": (2, 4, 8, 12),
    "reward": ("gain", "clear", "mixed", "rank"),
    "charge": (0.0, 0.05, 0.1, 0.25, 0.5, 1.0),
}


def schedule(n, seed):
    """Same balanced triples as the fixed-budget comparison before any retries."""
    first = menu.schedule(n, seed)[0]
    rng = np.random.default_rng([seed, 801])
    rest = np.ones((n, menu.ACTIONS), dtype=bool)
    rest[np.arange(n)[:, None], first] = False
    last = np.nonzero(rest)[1].reshape(n, TREATMENTS)
    return np.hstack([rng.permuted(a, axis=1) for a in (first, last)])


def rank(r, off, rule):
    """Evaluate the previous score independently on every observed cell."""
    require(rule.peers == 0.0, "cannot collapse a peer-dependent score")
    base = r.on - (1 - rule.absolute) * off
    value = base * r.quality**rule.quality_power + rule.match * r.matched
    return np.where(r.valid, value + rule.review * r.review, -np.inf)


class Budget:
    def __init__(self, table):
        self._table = table
        self.seen = np.zeros_like(table.valid)

    def buy(self, rows, cols):
        require(
            len(rows) == len(cols)
            and len(rows) > 0
            and (rows >= 0).all()
            and (cols >= 0).all()
            and (rows < len(self.seen)).all()
            and (cols < menu.ACTIONS).all()
            and not self.seen[rows, cols].any()
            and self.seen.sum() + len(rows) <= TREATMENTS * len(self.seen),
            "invalid or duplicate acquisition",
        )
        self.seen[rows, cols] = True
        require(
            self.seen[rows, cols].sum() == len(rows)
            and np.unique(rows * menu.ACTIONS + cols).size == len(rows),
            "duplicate batch entry",
        )
        t = self._table
        return menu.Readings(
            *(a[rows, cols] for a in (t.on, t.quality, t.matched, t.valid, t.review))
        )

    def finish(self, rule):
        t = self._table
        n = len(self.seen)
        require(
            self.seen.sum() == n * TREATMENTS and self.seen.any(1).all(),
            "unspent or missing attempts",
        )
        rows, cols = np.nonzero(self.seen)
        fields = (t.on, t.quality, t.matched, t.valid, t.review)
        paid = menu.Readings(*(a[rows, cols] for a in fields))
        values = np.full(t.on.shape, -np.inf)
        values[rows, cols] = rank(paid, t.off[rows], rule)
        # Preserve the original three-column interface by retaining the
        # leading observed alternatives. Only the winner enters selection.
        keep = np.argsort(-values, axis=1, kind="stable")[:, :TREATMENTS]
        rr = np.arange(n)[:, None]
        valid = np.isfinite(values[rr, keep])
        on, q, match, _, review = (np.where(valid, a[rr, keep], 0) for a in fields)
        pool = Pool(t.frame, t.off, on, q, match, valid)
        ids = np.asarray(choose(pool, rule, review), dtype=int)
        scenes = ids // TREATMENTS
        return scenes * menu.ACTIONS + keep.flat[ids]


def play(buy, off, plan, seed, rule, *, placebo=False):
    """Use only paid observations. Never inspect unrevealed alternatives."""
    require(
        plan.start in (1, 2)
        and TREATMENTS <= plan.cap <= menu.ACTIONS
        and plan.batch > 0,
        "invalid retry plan",
    )
    n = len(off)
    order = schedule(n, seed)
    rng = np.random.default_rng([seed, 802])
    counts = np.zeros(n, dtype=int)
    best = np.full(n, -np.inf)

    def spend(rows):
        readings = buy(rows, order[rows, counts[rows]])
        if plan.reward == "rank":
            quality = rank(readings, off[rows], rule)
        else:
            grade = readings.reward(off[rows], plan.reward)
            quality = np.where(readings.valid, grade, -np.inf)
        best[rows] = np.maximum(best[rows], quality)
        counts[rows] += 1

    for _ in range(plan.start):
        spend(np.arange(n))
    left = n * (TREATMENTS - plan.start)
    while left:
        offered = np.flatnonzero(counts < plan.cap)
        priority = best[offered] + plan.charge * counts[offered]
        if placebo:
            priority = rng.permutation(priority)
        take = offered[
            np.lexsort((rng.random(len(offered)), priority))[: min(left, plan.batch)]
        ]
        spend(take)
        left -= len(take)


def collect(table, plan, rule, seed, *, placebo=False):
    shop = Budget(table)
    play(shop.buy, table.off, plan, seed, rule, placebo=placebo)
    return shop.finish(rule), shop.seen


def tasks(dev):
    for i, c in enumerate(s.CONDITIONS):
        for j, e in enumerate(s.pixels.EFFECTS):
            start = (640000 if dev else 650000) + 1000 * (2 * i + j)
            for k in range(DEV if dev else s.N):
                yield c, e, start + k


def develop():
    samples = [s.draw(effect, c, seed) for c, effect, seed in tasks(True)]
    rule = study.locked()[1]
    trace = []

    @lru_cache(None)
    def score(plan):
        passes = scenes = 0
        for task in samples:
            ids = collect(task.menu, plan, rule, task.seed)[0]
            a, b = s.evaluate(task, *s.teachers(task, ids), dev=True)
            passes += a
            scenes += b
        trace.append({"plan": asdict(plan), "working": passes, "passing": scenes})
        return passes, scenes

    path = [Plan()]
    while True:
        base = path[-1]
        plans = [replace(base, **{k: v}) for k, values in GRID.items() for v in values]
        winner = max([base, *plans], key=score)
        if winner == base:
            return {
                "requests": len(samples),
                "plan": asdict(base),
                "steps": [asdict(p) for p in path],
                "trace": trace,
            }
        path.append(winner)


def locked():
    return Plan(**archive.read(s.DATA / "retry.json")["plan"])


def selections(t, plan, feedback, rule):
    base = s.collect(t, feedback, rule)
    del base["sham"]
    for name in ("placebo", "retry"):
        base[name] = collect(t.menu, plan, rule, t.seed, placebo=name == "placebo")[0]
    return base


def summarize(rows):
    return s.summarize(
        rows,
        arms=ARMS,
        expected=tasks(False),
        subsets={
            "primary": slice(10),
            "stable": slice(6),
            "null": slice(6, 8),
            "reversal": slice(8, 10),
        },
    )


def confirm(out):
    rule = study.locked()[1]
    feedback, plan = s.locked(), locked()
    rows = []
    columns = ["condition", "effect", "seed", "arm", *s.METRICS]
    for c, effect, seed in tasks(False):
        t = s.draw(effect, c, seed)
        for name, ids in selections(t, plan, feedback, rule).items():
            record = [c, effect, seed, name, *s.evaluate(t, *s.teachers(t, ids))]
            rows.append(dict(zip(columns, record, strict=True)))
    with (out / "retry-test.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    study.dump(out / "retry-test.json", summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["dev", "test"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "dev":
        study.dump(args.out / "retry.json", develop())
    else:
        confirm(args.out)
