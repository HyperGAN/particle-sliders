"""Retrospective replay when a cap on starts can rule out a complete set."""

import argparse
import hashlib
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import archive, paired, policy, study, transfer
from ..archive import require
from ..policy import COUNT
from . import agreement, anima, replay, simulate, stream, supply


def decisions(admitted, order, valid, approved):
    """Charge every OFF, use only purchased eligibility and approval bits."""
    require(
        admitted.shape == (len(order),)
        and order.shape == valid.shape == approved.shape == (len(order), 3)
        and len(order) >= 32
        and np.all(np.sort(order, axis=1) == np.arange(3)),
        "incomplete menu",
    )
    base = stream.buy(
        order[:32], lambda i: admitted[i], lambda i, k: valid[i, k], floor=24
    )[:, :3]
    yield "stop", base

    def extend(review):
        paid = np.zeros_like(valid)
        n = len(base)
        paid[:n] = base
        good = (valid & paid).any(1)
        yes = (approved & paid).any(1) if review else good

        def enough():
            return good.sum() >= COUNT and yes.sum() >= 6

        def buy(i, k):
            require(admitted[i] and not paid[i, k], "ineligible or repeated attempt")
            paid[i, k] = True
            good[i] |= valid[i, k]
            if review:
                yes[i] |= approved[i, k]

        while n < len(order) and not enough():
            if admitted[n]:
                buy(n, order[n, 0])
            n += 1
        for turn in (1, 2):
            for i in np.flatnonzero(admitted & ~yes & (paid.sum(1) == turn)):
                if enough():
                    break
                buy(i, order[i, turn])
        return paid[:n]

    yield "fill", extend(False)
    yield "seek", extend(True)


def select(rows, observe, mask, rank, approved):
    """Rank the same paid edits once automatically and once after paired review."""
    pairs = observe(np.pad(mask, ((0, 0), (0, 3))))
    scores = policy.scores(pairs.pool, rank.selector(), pairs.adjustment(rank))
    ids = pairs.pick(rank)

    def key(i):
        return transfer.key(rows[int(i // 6) * 3 + int(i % 6)])

    raw = {
        key(i): v
        for i, v in zip(pairs.keys.flat, scores.flat, strict=True)
        if np.isfinite(v)
    }
    visited = {}
    for item in sorted(raw, key=lambda item: (item not in approved, -raw[item], item)):
        visited.setdefault(item[1], item)
    reviewed = list(visited.values())[:COUNT]
    require(len(reviewed) == len(ids), "different teacher counts")
    selected = [key(i) for i in ids]
    six = (
        [selected[i] for i in stream.direction(pairs, rank, ids)]
        if len(ids) == COUNT
        else []
    )
    return selected, six, reviewed, len(raw)


def summarize(records, tests):
    digest = hashlib.sha256()
    data = defaultdict(list)
    for n, mask, (chosen, six, reviewed, count) in records:
        digest.update(mask.tobytes())
        digest.update(repr((chosen, six, reviewed)).encode())
        full = len(chosen) == COUNT
        for k, v in [
            ("renders", n + int(mask.sum())),
            ("starts", n),
            ("checks", count),
            ("complete", int(full)),
            ("slots", len(chosen)),
        ]:
            data[k].append(v)
        for name, good in tests.items():
            for method, items in (("rank", six), ("review", reviewed[:6])):
                kept = len(set(items) & good) if full else 0
                data[name + "/" + method].append(kept)
                data[name + "/" + method + "_perfect"].append(int(kept == 6))
            for method, items in (("chosen", chosen), ("reviewed", reviewed)):
                data[name + "/" + method].append(len(set(items) & good) if full else 0)
    return {
        "orders": len(records),
        "sha256": digest.hexdigest(),
        "sums": {k: int(sum(v)) for k, v in data.items()},
    }


def concept(rows, grades, stats, frames, approved, tests, repeats):
    pool, _, rejected, _ = replay.budget(rows, frames, grades)
    admitted = ~rejected
    accepted = np.flatnonzero(admitted)
    yes = np.zeros_like(pool.valid)
    for i, k in zip(*np.nonzero(pool.valid), strict=True):
        name = rows[0]["vibe"]
        yes[i, k] = (name, i + 1, k + 1) in approved
    rule, rank = study.locked()[1], agreement.ranks()[1]

    @lru_cache(None)
    def prefix(size):
        return anima.table(rows[: size * 3], grades, stats, rule)[1]

    def record(mask):
        n = len(mask)
        require(np.array_equal(mask.any(1), admitted[:n]), "unmatched charges")
        valid_rows = mask[accepted[accepted < n]]
        selection = select(rows, prefix(len(valid_rows)), valid_rows, rank, approved)
        return n, mask, selection

    history = defaultdict(list)
    for seed in range(repeats):
        order = np.random.default_rng(seed).random(pool.valid.shape).argsort(axis=1)
        for action, mask in decisions(admitted, order, pool.valid, yes):
            history[action].append(record(mask))
    history["entire"].append(
        record(np.broadcast_to(admitted[:, None], pool.valid.shape))
    )
    # Under immediate retries, every earlier admitted failure costs three
    # edits. The most favorable order buys just one edit for each success.
    possible = np.flatnonzero(pool.valid.any(1))
    minimum = None
    if len(possible) >= COUNT:
        n = int(possible[COUNT - 1]) + 1
        minimum = n + COUNT + 3 * (int(admitted[:n].sum()) - COUNT)
    reached = sum(
        int(len(selection[0]) == COUNT and (yes[:n] & mask).any(1).sum() >= 6)
        for n, mask, selection in history["seek"]
    )
    return {
        "possible_at_32": int(pool.valid[:32].any(1).sum()),
        "minimum_immediate": minimum,
        "filled_and_six_approvals": reached,
        "available": int(pool.valid.any(1).sum()),
        "approved": int(yes.any(1).sum()),
        "policies": {key: summarize(v, tests) for key, v in history.items()},
    }


def panels(rows, source):
    pools = supply.sets(rows)
    return {
        "valid": anima.approved(
            paired.load(pools["valid"], source / "anima-votes.csv")
        ),
        "all": anima.approved(
            paired.load(pools["all"], source / "supply-votes.csv", readers=supply.ROLES)
        ),
    }


def evaluate(source):
    rows = archive.load()
    grades = transfer.ratings("a", rows)
    stats = archive.read(source / "anima-products.json")
    frames = archive.read(study.DATA / "frames.json")
    tests = panels(rows, source)
    labels = paired.load(
        supply.sets(rows)["valid"], source / "anima-selector.csv", readers=(anima.ROLE,)
    )
    approved = anima.approved(labels, minimum=1)
    return {
        v: concept(batch, grades, stats[v], frames[v], approved, tests, replay.REPEATS)
        for v, batch in anima.pools(rows)
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    study.dump(args.out / "stream-archive.json", evaluate(args.source))
