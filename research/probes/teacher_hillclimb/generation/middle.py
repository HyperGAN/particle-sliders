"""Buy a limited second round before estimating a shared RGB edit."""

import argparse
import csv
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np

from .. import archive, policy, study
from ..archive import require
from ..summarize import paired
from . import agreement, breadth, consensus, retry, saving
from . import simulate as s

DEV = 32
ARMS = ("agreement", "full_common", "common", "fixed", "random", "direct", "middle")


@dataclass(frozen=True)
class Budget:
    base: int
    deficit: str
    invalid: str


GRID = tuple(
    Budget(*p)
    for p in product(
        (6, 8, 10, 12),
        ("fixed", "eligible", "clear", "consistent"),
        ("first", "last", "middle"),
    )
)


@dataclass(frozen=True)
class SecondRound:
    initial: np.ndarray
    action: np.ndarray
    deficits: dict
    orders: dict

    def pay(self, budget, *, random_seed=None):
        require(budget in GRID, "unknown budget")
        rows = self.orders[budget.invalid]
        if random_seed is not None:
            rows = np.random.default_rng([random_seed, 833]).permutation(rows)
        spent = int(self.initial.sum()) - 32
        target = budget.base + self.deficits[budget.deficit]
        more = rows[: max(0, target - spent)]
        paid = self.initial.copy()
        paid[more, self.action[more]] = True
        # An OFF rejection can leave fewer than 32 scenes with a second option.
        available = int(self.initial.sum()) + len(rows)
        require(
            paid.sum() == min(available, 32 + max(target, spent)), "bad second round"
        )
        return paid


def priorities(pairs, order, initial, rank):
    """Only the paid initial pool determines which second attempts are requested."""
    eligible = pairs.pool.valid.any(1)
    clear = pairs.pool.valid & (pairs.checks >= 1)
    consistent = clear & (pairs.gaps[:, :, 0] <= 0.35)
    deficits = {
        "fixed": 0,
        "eligible": 22 - int(eligible.sum()),
        "clear": 14 - int(clear.any(1).sum()),
        "consistent": 12 - int(consistent.any(1).sum()),
    }
    single = initial.sum(1) == 1
    require(
        np.array_equal(
            pairs.keys[single, 0],
            np.flatnonzero(single) * order.shape[1] + order[single, 0],
        )
        and np.array_equal(
            np.sort(pairs.keys[pairs.keys >= 0]), np.flatnonzero(initial)
        ),
        "wrong observations",
    )
    valid = np.flatnonzero(single & eligible)
    invalid = np.flatnonzero(single & ~eligible)
    grade = rank.grade * pairs.checks - pairs.gaps @ np.array(
        [rank.direction, rank.length]
    )
    values = policy.scores(pairs.pool, rank.selector(), grade)[valid, 0]
    good = valid[np.argsort(values, kind="stable")]
    mid = len(good) // 2
    orders = {
        "first": np.r_[invalid, good],
        "last": np.r_[good, invalid],
        "middle": np.r_[good[:mid], invalid, good[mid:]],
    }
    return SecondRound(initial, order[:, 1], deficits, orders)


def setup(task, reader, scoring, rank):
    table = saving.view(task, reader)
    order = retry.schedule(32, task.seed)
    first = saving.minimum(table.valid, order)
    pairs = saving.observations(task, table, first, scoring)
    return table, saving.buy(table, order, None), priorities(pairs, order, first, rank)


def tasks(dev):
    for i, (c, e) in enumerate(saving.CELLS):
        for j in range(DEV if dev else saving.N):
            yield c, e, (830000 if dev else 840000) + 1000 * i + j


def outcomes(task, reader, scoring, rank, rule, *, plans=None):
    table, full, second = setup(task, reader, scoring, rank)
    if plans is None:
        cases = [(second.pay(plan), True) for plan in GRID]
    else:
        selected, fixed = plans
        paid = second.pay(selected)
        cases = [
            (full, False),
            (full, True),
            (second.initial, True),
            (second.pay(fixed), True),
            (second.pay(selected, random_seed=task.seed), True),
            (paid, False),
            (paid, True),
        ]
    cache = {}
    for mask, clean in cases:
        require(
            not (mask & ~full).any() and not (second.initial & ~mask).any(),
            "unplanned charges",
        )
        key = mask.tobytes(), clean
        if key not in cache:
            ids = saving.choose(task, table, mask, scoring, rank)
            scenes, coef = s.teachers(task, ids)
            if clean:
                coef = consensus.targets(task.gram[scenes], coef, rule)[0]
            cache[key] = (
                32 + int(mask.sum()),
                *s.evaluate(task, scenes, coef, dev=plans is None),
            )
        yield cache[key]


def develop():
    scoring, rank, rule = study.locked()[1], agreement.ranks()[1], consensus.locked()
    data = np.zeros((len(GRID), 2, 3), dtype=int)
    for c, e, seed in tasks(True):
        t = s.draw(e, c, seed, n=breadth.STREAM)
        for j, reader in enumerate(saving.READERS):
            data[:, j] += list(outcomes(t, reader, scoring, rank, rule))
    n = DEV * len(saving.CELLS)
    trace = [
        {
            "plan": asdict(plan),
            "eligible": bool(row[:, 0].max() <= 76.8 * n),
            **{
                reader: dict(
                    zip(("spent", "raw", "scenes"), item.tolist(), strict=True)
                )
                for reader, item in zip(saving.READERS, row, strict=True)
            },
        }
        for plan, row in zip(GRID, data, strict=True)
    ]

    def best(fixed):
        def key(i):
            cost, raw, scenes = data[i].sum(0)
            return raw, scenes, -cost

        return max(
            (
                i
                for i, r in enumerate(trace)
                if r["eligible"] and (not fixed or GRID[i].deficit == "fixed")
            ),
            key=key,
        )

    return {
        "winner": best(False),
        "fixed": best(True),
        "requests_per_reader": n,
        "trace": trace,
    }


def locked():
    lock = archive.read(s.DATA / "middle.json")
    plans = []
    for label in ("winner", "fixed"):
        j = lock[label]
        row = lock["trace"][j]
        require(row["eligible"] and row["plan"] == asdict(GRID[j]), "wrong budget")
        plans.append(GRID[j])
    return plans


def confirm(out):
    scoring, rank, rule = study.locked()[1], agreement.ranks()[1], consensus.locked()
    plans, rows = locked(), []
    for c, e, seed in tasks(False):
        t = s.draw(e, c, seed, n=breadth.STREAM)
        for reader in saving.READERS:
            values = outcomes(t, reader, scoring, rank, rule, plans=plans)
            for arm, nums in zip(ARMS, values, strict=True):
                rows.append(
                    dict(
                        zip(
                            saving.COLUMNS,
                            (reader, c, e, seed, arm, *nums),
                            strict=True,
                        )
                    )
                )
    with (out / "middle-test.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=saving.COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    reports = saving.summarize(rows, arms=ARMS, expected=tasks(False), matched_from=4)
    for reader, info in reports.items():
        info.pop("gate")
        info["middle_against"] = info.pop("skip_vs")
        values = np.array(
            [[r["cost"], r["raw"]] for r in rows if r["reader"] == reader]
        )
        costs, raw = values.reshape(
            len(saving.CELLS), saving.N, len(ARMS), 2
        ).transpose(3, 0, 1, 2)
        info["cost_comparison"] = consensus.compare(
            costs[:, :, -1], raw[:, :, -1] - raw[:, :, 0]
        )
        info["construction_at_full"] = paired(raw[:, :, 1] - raw[:, :, 0])
    study.dump(out / "middle-test.json", reports)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dev", "test"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "dev":
        study.dump(args.out / "middle.json", develop())
    else:
        confirm(args.out)
