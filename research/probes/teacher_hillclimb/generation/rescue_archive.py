"""Move unused retries to fresh starts or unfilled scenes at equal realized cost."""

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import archive, paired, policy, study, transfer
from ..archive import require
from . import agreement, anima, replay, rescue
from .simulate import DATA


def three(pool, review, budget, rejected, order):
    rule = study.locked()[1]
    c = rescue.collect(pool.valid, order, 3, budget=budget, rejected=rejected)

    def choose(paid):
        eligible = pool.valid & paid
        return policy.choose(
            replace(pool, valid=eligible), rule, np.where(eligible, review, 0.0)
        )

    return c, choose(c.scheduled), choose(c.paid)


def two(m, observe, order):
    rank = agreement.ranks()[1]
    c = rescue.collect(m.valid, order, 2, budget=96)

    def choose(paid):
        return observe(paid).pick(rank).tolist()

    return c, choose(c.scheduled), choose(c.paid)


def tally(history, good, lock):
    digest = hashlib.sha256()
    data = []
    for i, (c, old, new) in enumerate(history):
        if len(old) == policy.COUNT:
            require(old == new and not c.redirected, "changed a full request")
        require(
            len(old) <= len(new) <= policy.COUNT
            and all(len(set(group)) == len(group) for group in (old, new)),
            "lost a scene or repeated a teacher",
        )
        for j, (mask, keys) in enumerate(((c.scheduled, old), (c.paid, new))):
            count = len(keys)
            starts = c.starts if j else c.scheduled_starts
            useful = len(set(keys) & good)
            digest.update(mask.tobytes())
            digest.update(np.asarray([i, j, starts, count], dtype="<i4").tobytes())
            digest.update(repr(keys).encode("ascii"))
            data.append(
                [
                    starts,
                    starts + int(mask.sum()),
                    count,
                    count == policy.COUNT,
                    c.reserved,
                    c.redirected,
                    useful,
                    useful if count == policy.COUNT else 0,
                ]
            )
    before, after = np.asarray(data).reshape(-1, 2, 8).transpose(1, 0, 2)
    require(
        len(before) == replay.REPEATS and np.all(before[:, 1] == after[:, 1]),
        "budget mismatch",
    )
    require(
        np.all(before[:, 7] <= after[:, 7]), "lost useful teachers on complete fits"
    )

    def totals(rows):
        return {
            "mean_starts": float(rows[:, 0].mean()),
            "mean_slots": float(rows[:, 2].mean()),
            "filled": int(rows[:, 3].sum()),
        }

    def scores(rows):
        return {
            "useful": float(rows[:, 6].mean()),
            "useful_if_filled_else_zero": float(rows[:, 7].mean()),
        }

    require(np.ptp(before[:, 1]) == 0, "inconsistent budget")
    saved = {
        "sha256": digest.hexdigest(),
        "renders": int(before[0, 1]),
        "original": totals(before),
        "fallback": totals(after),
        "rescued": int((after[:, 3] - before[:, 3]).sum()),
        "mean_reserved": float(before[:, 4].mean()),
        "mean_redirected": float(after[:, 5].mean()),
    }
    require(saved["original"]["filled"] == lock["filled"], "different fixed fill rate")
    return saved, {"original": scores(before), "fallback": scores(after)}


def calculate(source, good):
    historical = archive.load()
    a = transfer.ratings("a", historical)
    book = archive.read(source / "anima-products.json")
    frames = archive.read(study.DATA / "frames.json")
    prefix = archive.read(source / "anima-lock.json")
    earlier = archive.read(source / "replay.json")["pools"]
    result = {}
    outcomes = {}
    for v, rows in anima.pools(historical):
        start = [r["scene"] - 1 for r in rows[:96:3]]
        pool, review, rejected, cost = replay.budget(rows, frames[v], a)
        m, observe, keys = anima.table(rows[:96], a, book[v], study.locked()[1])
        history = {"three": [], "two": []}
        for seed in range(replay.REPEATS):
            order = np.random.default_rng(seed).random(pool.valid.shape).argsort(axis=1)
            c, old, new = three(pool, review, cost, rejected, order)

            def restore(ids, vibe=v):
                return [(vibe, int(k // 3) + 1, int(k % 3) + 1) for k in ids]

            history["three"].append((c, restore(old), restore(new)))
            c, old, new = two(m, observe, order[start])

            def locate(ids, keys=keys):
                return [next(iter(keys([i]))) for i in ids]

            history["two"].append((c, locate(old), locate(new)))
        result[v] = {}
        outcomes[v] = {}
        for name, records in history.items():
            target = (
                earlier[v]["three"] if name == "three" else prefix[v]["prefix"]["full"]
            )
            lock, report = tally(records, good, target)
            if name == "two":
                # Replace the nominal 32 OFF charge with all actual OFF attempts.
                extra = start[-1] + 1 - 32
                lock["renders"] += extra
                for role in ("original", "fallback"):
                    lock[role]["mean_starts"] += extra
                require(target["mean_spent"] == lock["renders"], "missing rejects")
            result[v][name] = lock
            outcomes[v][name] = report
    return {"orders": replay.REPEATS, "pools": result}, outcomes


def evaluate(source):
    required = {transfer.key(r) for r in archive.load() if r["valid"]}
    held = paired.load(required, source / "anima-votes.csv")
    lock, outcomes = calculate(source, anima.approved(held))
    require(lock == archive.read(source / "rescue-anima-lock.json"), "changed fallback")
    reference = archive.read(source / "anima.json")["prefix_mean_useful"]
    for v in outcomes:
        require(
            outcomes[v]["two"]["original"]["useful"] == reference[v]["full"],
            "different fixed teachers",
        )
    return outcomes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("select", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=DATA)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "select":
        study.dump(
            args.out / "rescue-anima-lock.json", calculate(args.source, set())[0]
        )
    else:
        study.dump(args.out / "rescue-anima.json", evaluate(args.source))
