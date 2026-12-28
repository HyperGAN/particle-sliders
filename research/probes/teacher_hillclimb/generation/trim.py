"""Rank paid first attempts after the compulsory retries, before any optional retry."""

import argparse
import csv
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .. import archive, policy, study
from ..archive import require
from . import agreement, breadth, retry, saving
from . import simulate as s

DEV = 64
ARMS = ("full", "threshold", "random", "no_direction", "skip")


@dataclass(frozen=True)
class Plan:
    keep: int
    direction: float | None


GRID = [Plan(n, d) for n in range(10, 21, 2) for d in (0.0, 2.0, 6.0, None)]


def tasks(dev):
    for i, (condition, effect) in enumerate(saving.CELLS):
        start = (750000 if dev else 760000) + 1000 * i
        for k in range(DEV if dev else saving.N):
            yield condition, effect, start + k


def pay(initial, pairs, order, rank, plan, *, random_seed=None):
    """The only skippable rows currently contain exactly one attempt."""
    eligible = np.flatnonzero(initial.sum(axis=1) == 1)
    require(
        pairs.pool.valid[eligible, 0].all()
        and (pairs.keys[eligible, 0] == eligible * 6 + order[eligible, 0]).all(),
        "invalid initial observations",
    )
    if random_seed is not None:
        random = np.random.default_rng([random_seed, 863])
        priority = random.permutation(eligible)
    else:
        value = policy.scores(pairs.pool, rank.selector(), rank.grade * pairs.checks)[
            eligible, 0
        ]
        gap = pairs.gaps[eligible, 0, 0]
        if plan.direction is None:
            take = np.lexsort((-value, gap))
        else:
            take = np.argsort(plan.direction * gap - value, kind="stable")
        priority = eligible[take]
    more = priority[plan.keep :]
    paid = initial.copy()
    paid[more, order[more, 1]] = True
    require(paid.sum() == 64 - min(plan.keep, len(eligible)), "wrong charge")
    return paid


def measures(t, reader, policies, rule, rank, *, dev=False):
    table = saving.view(t, reader)
    order = retry.schedule(32, t.seed)
    full = saving.buy(table, order, None)
    initial = saving.buy(table, order, saving.MANDATORY)
    pairs = saving.observations(t, table, initial, rule)
    cache = {}
    for label, plan in policies:
        if label == "full":
            mask = full
        elif label == "threshold":
            mask = saving.buy(table, order, plan)
        else:
            mask = pay(
                initial,
                pairs,
                order,
                rank,
                plan,
                random_seed=t.seed if label == "random" else None,
            )
        require(
            not (mask & ~full).any()
            and not (initial & ~mask).any()
            and np.array_equal(
                (mask & table.valid).any(1), (full & table.valid).any(1)
            ),
            "eligibility changed",
        )
        key = mask.tobytes()
        if key not in cache:
            ids = saving.choose(t, table, mask, rule, rank)
            cache[key] = s.evaluate(t, *s.teachers(t, ids), dev=dev)
        yield label, 32 + int(mask.sum()), *cache[key]


def develop():
    rule = study.locked()[1]
    rank = agreement.ranks()[1]
    data = np.zeros((len(GRID) + 1, 2, len(saving.CELLS), 3), dtype=int)
    plans = [("full", None), *enumerate(GRID)]
    for i, (c, e, k) in enumerate(tasks(True)):
        t = s.draw(e, c, k, n=breadth.STREAM)
        for j, reader in enumerate(saving.READERS):
            for r, (_, cost, raw, passing) in enumerate(
                measures(t, reader, plans, rule, rank, dev=True)
            ):
                data[r, j, i // DEV] += cost, raw, passing
    trace = []
    for i, (_, plan) in enumerate(plans):
        diff = data[i, :, :, 1] - data[0, :, :, 1]
        trace.append(
            {
                "plan": None if plan is None else asdict(plan),
                "eligible": bool(
                    diff.mean(1).min() / DEV >= -0.01 and diff.min() / DEV >= -0.05
                ),
                "worst_loss": int(-diff.sum(1).min()),
                "outcomes": {
                    r: dict(
                        zip(
                            ("spent", "raw", "passing"),
                            data[i, j].sum(0).tolist(),
                            strict=True,
                        )
                    )
                    for j, r in enumerate(saving.READERS)
                },
            }
        )
    candidates = [i for i, row in enumerate(trace) if i and row["eligible"]]

    def objective(i):
        cost, raw, passing = data[i].sum((0, 1))
        if not candidates:
            return -trace[i]["worst_loss"], raw, -cost
        return -cost, raw, passing

    winner = max(candidates or range(1, len(plans)), key=objective)
    return {
        "requests_per_reader": len(saving.CELLS) * DEV,
        "trace": trace,
        "winner": winner,
    }


def locked():
    result = archive.read(s.DATA / "trim.json")
    return Plan(**result["trace"][result["winner"]]["plan"])


def strategies():
    plan = locked()
    return list(
        zip(
            ARMS,
            (None, saving.locked(), plan, replace(plan, direction=0.0), plan),
            strict=True,
        )
    )


def summarize(rows):
    report = saving.summarize(rows, arms=ARMS, expected=tasks(False))
    for result in report.values():
        result["direction_gain"] = (
            result["skip_vs"]["no_direction"]["raw"]["interval_pp"][0] > 0
        )
    return report


def confirm(out):
    plans = strategies()
    rule = study.locked()[1]
    rank = agreement.ranks()[1]
    rows = []
    for c, e, k in tasks(False):
        t = s.draw(e, c, k, n=breadth.STREAM)
        for reader in saving.READERS:
            for outcome in measures(t, reader, plans, rule, rank):
                rows.append(
                    dict(zip(saving.COLUMNS, [reader, c, e, k, *outcome], strict=True))
                )
    with (out / "trim-test.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=saving.COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    study.dump(out / "trim-test.json", summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "test"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "dev":
        study.dump(args.out / "trim.json", develop())
    else:
        confirm(args.out)
