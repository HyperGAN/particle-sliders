"""Stop a paired audit only if its interval fits within five points of the estimate."""

import argparse
import csv
import io
from fractions import Fraction
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np

from .. import study
from ..archive import require
from . import (
    amplitude,
    consensus_game,
    sample,
    simulate,
    uncertainty,
    votes,
)
from . import strength_forecast as sf

FILE = "stopping-plan.csv"
PANELS = ("prices", "strength")


def counts(size):
    for w in range(size + 1):
        for l in range(size - w + 1):
            yield w, l, size - w - l


@lru_cache(maxsize=8)
def combinations(size, n):
    return [[comb(r, i) for i in range(min(n, r) + 1)] for r in range(size + 1)]


def retention(size, wins, losses, ties):
    """Return a test for feasible populations containing the observed triple."""
    n = wins + losses + ties
    choose = combinations(size, n)
    total = comb(size, n)
    max_events = comb(n + 2, 2)

    def keep(w, l, t):
        a, b, c = choose[w], choose[l], choose[t]
        mass = a[wins] * b[losses] * c[ties]
        if 40 * mass > total:
            return True
        if 40 * mass * max_events <= total:
            return False
        tail = 0
        for i in range(max(0, n - l - t), min(w, n) + 1):
            for j in range(max(0, n - i - t), min(l, n - i) + 1):
                p = a[i] * b[j] * c[n - i - j]
                if p <= mass:
                    tail += p
                    if 40 * tail > total:
                        return True
        return False

    return keep


@lru_cache(maxsize=1024)
def limits(size, wins, losses, ties):
    """Invert exact tests for the unknown total wins minus losses.

    Under each proposed population, outcomes at least as unlikely as the
    observed triple (including ties in probability) form the rejection tail.
    The common denominator is C(size, n). Spend 1/40 at each of two looks.
    """
    observed = wins, losses, ties
    n = sum(observed)
    require(
        all(type(x) is int and x >= 0 for x in (*observed, size))
        and 0 < n <= size <= 200,
        "need integer sample counts within a population of 1 to 200",
    )
    keep = retention(size, wins, losses, ties)
    retained = [
        wins + u - losses - v
        for u, v, z in counts(size - n)
        if keep(wins + u, losses + v, ties + z)
    ]
    return min(retained), max(retained)


def batches(priority, seed):
    """Label every draw 0 (certainty), 1 (first random), 2 (top-up), or 3 (rest)."""
    n = len(priority)
    require(
        n > 0
        and n % 8 == 0
        and n <= 320
        and priority.shape == (n,)
        and (priority == 1).sum() == 3 * n // 8
        and (priority == 5).sum() == n // 8
        and (priority == 0).sum() == n // 2,
        "expected the priority and random assignments",
    )
    stage = np.where(priority == 1, 0, np.where(priority == 5, 1, 3))
    rest = np.random.default_rng(seed).permutation(np.flatnonzero(priority == 0))
    stage[rest[: n // 4]] = 2
    return stage


def audit(forecast24, stage, acquire):
    """Call acquire(i) only when buying the paired result at i. Return the first stop."""
    n = len(stage)
    require(
        0 < n <= 320
        and n % 8 == 0
        and forecast24.shape == stage.shape == (n,)
        and np.issubdtype(forecast24.dtype, np.signedinteger)
        and ((-24 <= forecast24) & (forecast24 <= 24)).all()
        and np.issubdtype(stage.dtype, np.integer)
        and [int((stage == k).sum()) for k in range(4)]
        == [3 * n // 8, n // 8, n // 4, n // 4],
        "need a complete plan and integer forecast differences out of 24",
    )
    fixed, attempted, random, looks = 0, 0, [], []
    pool = 5 * n // 8
    base = int(forecast24[stage > 0].sum(dtype=np.int64))
    sample_forecast = 0
    for k in range(4):
        for i in np.flatnonzero(stage == k):
            y = acquire(int(i))
            require(y in (-1, 0, 1), "need a win, loss or tie")
            attempted += 1
            if k:
                random.append(int(y))
                sample_forecast += int(forecast24[i])
            else:
                fixed += int(y)
        if k == 0:
            continue
        observed = [random.count(y) for y in (1, -1, 0)]
        lo, hi = limits(pool, *observed)
        # Restore the forecast for the random stratum, then expand only the observed errors.
        estimate = (
            fixed
            + Fraction(base, 24)
            + Fraction(pool * (24 * sum(random) - sample_forecast), 24 * len(random))
        )
        bounds = fixed + lo, fixed + hi
        error = max(abs(d - estimate) for d in bounds)
        stop = 20 * error <= n
        looks.append(
            {
                "paired_requests": attempted,
                "random_wins_losses_ties": observed,
                "estimate_pp": float(100 * estimate / n),
                "interval_pp": [100 * d / n for d in bounds],
                "largest_distance_pp": float(100 * error / n),
                "stop": stop,
            }
        )
        if stop:
            break
    require(looks[-1]["stop"], "full audit did not close")
    return {
        "certainty_net": fixed,
        "looks": looks,
        "pairs": attempted,
        "saved": n - attempted,
    }


def plan(source):
    """Reconstruct both sealed schedules and predictions before reading outcomes."""
    raw, pred, weights = sample.draw(source)
    require(raw == (source / sample.FILE).read_bytes(), "prices sample changed")
    sf.verified(source)
    strength, design = sf.arrange(votes.records(source / sf.FILE, sf.HEADER))
    require(
        [list(map(str, r)) for r in design]
        == list(votes.records(source / sf.DRAW, sf.COLUMNS)),
        "strength sample changed",
    )
    panels = {
        "prices": (list(consensus_game.tasks()), pred, batches(weights[0], 871000)),
        "strength": (
            list(amplitude.tasks()),
            strength[0, :, 2] - strength[1, :, 2],
            batches(np.array(design, dtype=object)[:, 3].astype(int), 872000),
        ),
    }
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        ["panel", "condition", "effect", "seed", "difference_of_24", "batch"]
    )
    result = {}
    for label, (keys, f, stage) in panels.items():
        hits = np.rint(24 * f).astype(int)
        for key, y, k in zip(keys, hits, stage, strict=True):
            writer.writerow([label, *key, y, k])
        result[label] = hits, stage
    return buf.getvalue().encode(), result


def differences(source, label):
    if label == "prices":
        rows = uncertainty.outcomes_by_request(source)
        outcomes = np.array(
            [
                [rows[c, e, str(seed), a][0] for c, e, seed in consensus_game.tasks()]
                for a in sample.ARMS
            ]
        )
    else:
        require(label == "strength", "unknown panel")
        outcomes = sf.observed(source, votes.records(source / sf.FILE, sf.HEADER))
    require(np.isin(outcomes, [0, 1]).all(), "invalid game result")
    return outcomes[0] - outcomes[1]


def evaluate(source, label):
    raw, schedules = plan(source)
    require(raw == (source / FILE).read_bytes(), "different audit schedule")
    game = differences(source, label)
    result = audit(*schedules[label], game.__getitem__)
    last = result["looks"][-1]
    truth = 100 * int(game.sum()) / len(game)
    low, high = last["interval_pp"]
    return dict(
        result,
        full_pp=truth,
        covered=low <= truth <= high,
        useful_stop=(
            4 * result["saved"] >= len(game)
            and low <= truth <= high
            and abs(last["estimate_pp"] - truth) <= 5 + 1e-12
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", *PANELS))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == "plan":
        (args.out / FILE).write_bytes(plan(simulate.DATA)[0])
    else:
        study.dump(
            args.out / f"stopping-{args.action}.json",
            evaluate(simulate.DATA, args.action),
        )
