"""Screen a single paired change with up to five points of fixed-panel error."""

import argparse
from functools import lru_cache
from math import comb, fsum
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import sample, simulate, stopping, votes
from . import strength_forecast as sf

FILE = "remaining-plan.json"


@lru_cache(maxsize=32)
def boundaries(m, k):
    """Stop with at most k changes left, with probability at least 95%.

    Among m randomly ordered pairs let x be the number of changes so far.
    At the boundary for x, A[x] counts prefixes with x changes that did
    not stop at an earlier boundary. For each possible total K all C(m,K)
    binary orderings are equally likely. Prefixes that stop with more than
    k changes still unseen have x <= K-k-1. Check their count exactly.
    """
    require(
        type(m) is int and type(k) is int and 0 <= k < m <= 320, "invalid pool size"
    )
    times, first = [], []
    for x in range(m - k):
        total = x + k + 1
        previous = sum(
            a * comb(m - t, total - i)
            for i, (a, t) in enumerate(zip(first, times, strict=True))
        )
        for n in range(max(x, times[-1] if times else 0), m - k + 1):
            prefixes = comb(n, x) - sum(
                a * comb(n - t, x - i)
                for i, (a, t) in enumerate(zip(first, times, strict=True))
            )
            require(prefixes >= 0, "overlapping stops")
            if 20 * (previous + prefixes * comb(m - n, k + 1)) <= comb(m, total):
                first.append(prefixes)
                times.append(n)
                break
        else:
            raise ValueError("no safe boundary")
    # A final prefix consisting entirely of changes reaches the deterministic cap.
    times.append(m - k)
    first.append(1)
    expected, risks = [], []
    for total in range(m + 1):
        ways = [
            first[i] * comb(m - times[i], total - i)
            for i in range(min(total, m - k) + 1)
        ]
        all_orders = comb(m, total)
        missed = sum(ways[: max(0, total - k)])
        require(
            sum(ways) == all_orders and 20 * missed <= all_orders,
            "invalid stopping design",
        )
        expected.append(
            sum(t * r for t, r in zip(times, ways, strict=False)) / all_orders
        )
        risks.append(missed / all_orders)
    return tuple(times), tuple(expected), tuple(risks)


def schedule(hits):
    """Choose a priority list by predicted cost. No game outcomes are inputs."""
    size = len(hits)
    require(
        size in (160, 320)
        and hits.shape == (size, 2)
        and np.issubdtype(hits.dtype, np.integer)
        and ((0 <= hits) & (hits <= 24)).all(),
        "expected two pass counts out of 24",
    )
    a, b = hits.astype(int).T
    score = a * (24 - b) + b * (24 - a)
    rank = np.argsort(-score, kind="stable")
    costs = []
    for n in range(0, size // 2 + 1, size // 8):
        _, expected, _ = boundaries(size - n, size // 20)
        dist = np.ones(1)
        for p in score[rank[n:]] / (24 * 24):
            dist = np.convolve(dist, [1 - p, p])
        require(abs(dist.sum() - 1) < 1e-12, "lost probability mass")
        costs.append(n + fsum(p * t for p, t in zip(dist, expected, strict=True)))
    r = int(np.argmin(costs)) * size // 8
    return rank[:r], costs


def order(size, selected, seed):
    rest = np.setdiff1d(np.arange(size), selected)
    require(len(rest) + len(selected) == size, "invalid priority indices")
    return np.concatenate(
        [selected, np.random.default_rng(seed).permutation(rest)]
    ).tolist()


def run(indices, priority, acquire):
    """The priority list and random permutation must be fixed independently of the fits."""
    size = len(indices)
    require(
        size in (160, 320)
        and all(type(i) is int for i in indices)
        and sorted(indices) == list(range(size))
        and type(priority) is int
        and 0 <= priority <= size // 2,
        "need the ordered requests and a valid fixed prefix",
    )
    times, _, _ = boundaries(size - priority, size // 20)
    net = changes = 0
    for paid, i in enumerate(indices, 1):
        y = acquire(i)
        require(y in (-1, 0, 1), "need a paired outcome")
        net += int(y)
        if paid > priority:
            changes += abs(int(y))
            if paid - priority >= times[changes]:
                return {
                    "pairs": paid,
                    "saved": size - paid,
                    "estimate_pp": 100 * net / size,
                    "net": net,
                    "random_changes": changes,
                    "priority": priority,
                }
    raise ValueError("missing final boundary")


def screen(hits, *, seed, acquire):
    """Call acquire(index) once per paid request. It returns one win, tie or loss."""
    priority, _ = schedule(hits)
    return run(order(len(hits), priority, seed), len(priority), acquire)


def plan(source):
    raw, prior = stopping.plan(source)
    require(
        raw == (source / stopping.FILE).read_bytes(), "different historical schedule"
    )
    price = np.array(
        [
            [int(r[3]), int(r[4])]
            for r in votes.records(source / sample.FILE, sample.COLUMNS)
        ]
    )
    strength, _ = sf.arrange(votes.records(source / sf.FILE, sf.HEADER))
    panels = {}
    for name, hits, seed in (
        ("prices", price, 873000),
        ("strength", np.rint(24 * strength[:, :, 2].T).astype(int), 874000),
    ):
        size = len(hits)
        selected, costs = schedule(hits)
        require(
            np.array_equal(hits[:, 0] - hits[:, 1], prior[name][0]),
            "different forecast",
        )
        sets = {
            "proposed": selected,
            "uniform": np.array([], dtype=int),
            "uncertainty": np.flatnonzero(prior[name][1] == 0),
        }
        panels[name] = {
            "random_seed": seed,
            "predicted_costs": [round(c, 9) for c in costs],
            "designs": {
                k: {"order": order(size, ids, seed), "priority": len(ids)}
                for k, ids in sets.items()
            },
        }
    return panels


def evaluate(source, label):
    schedule_data = plan(source)
    require(schedule_data == archive.read(source / FILE), "different stopping orders")
    game = stopping.differences(source, label)
    size = len(game)
    truth = int(game.sum())
    results = {}
    for name, d in schedule_data[label]["designs"].items():
        n = d["priority"]
        audit = run(d["order"], n, game.__getitem__)
        # These additional quantities require buying all pairs. Never feed them back.
        total = int(np.abs(game[d["order"][n:]]).sum())
        times, expected, risk = boundaries(size - n, size // 20)
        results[name] = dict(
            audit,
            expected_pairs=n + expected[total],
            within_five=20 * abs(audit["net"] - truth) <= size,
            random_pool_changes=total,
            unseen_changes=total - audit["random_changes"],
            risk=risk[total],
            max_risk=max(risk),
            boundaries=times,
        )
    candidate = results["proposed"]
    return {
        "designs": results,
        "full_pp": 100 * truth / size,
        "passes": candidate["within_five"]
        and candidate["expected_pairs"] <= 0.75 * size
        and candidate["expected_pairs"] < results["uniform"]["expected_pairs"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", *stopping.PANELS))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == "plan":
        study.dump(args.out / FILE, plan(simulate.DATA))
    else:
        study.dump(
            args.out / f"remaining-{args.action}.json",
            evaluate(simulate.DATA, args.action),
        )
