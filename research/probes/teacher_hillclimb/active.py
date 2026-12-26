"""Spend a fixed render budget before applying the frozen teacher selectors."""

import argparse
import csv
import json
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import archive, transfer
from .policy import COUNT, TREATMENTS, Pool, choose
from .study import DATA, N_DEV, N_STOCK, N_TEST, dump, locked
from .summarize import SCENES, paired
from .toy import CAP, DEVELOPMENT, FAMILIES, fit, make, run

BUDGET = 96


@dataclass(frozen=True)
class Plan:
    limit: int = 3
    stop: float = 2.0  # unreachable
    require_check: float = -1.0
    balance: bool = False


DEFAULT = Plan()
MOVES = {
    "limit": (1, 2, 3),
    "stop": (0.0, 0.20, 0.35, 0.5, 0.65, 0.80, 2.0),
    "require_check": (-1.0, 0.5, 1.0),
    "balance": (False, True),
}


def schedule(frames, balance):
    """Round robin by occurrence within each frame using authored metadata only."""
    if not balance:
        return range(len(frames))
    count = {}
    rounds = []
    for f in frames:
        rounds.append(count.get(f, 0))
        count[f] = rounds[-1] + 1
    return np.argsort(rounds, kind="stable")


def collect(pool, order, rule, plan, *, budget=BUDGET, review=None, rejected=None):
    """Only reveal an outcome after charging for the image used to obtain it."""
    observed = np.zeros_like(pool.valid)
    evaluations = None if review is None else np.zeros_like(review)
    seen = steps = 0
    for i in schedule(pool.frame, plan.balance):
        if steps >= budget:
            break
        steps += 1
        seen += 1
        if rejected is not None and rejected[i]:
            continue
        for j in order[i, : plan.limit]:
            if steps >= budget:
                break
            steps += 1
            if not pool.valid[i, j]:
                continue
            observed[i, j] = True
            gain = (pool.on[i, j] - pool.off[i]) * pool.quality[i, j]
            if review is not None:
                evaluations[i, j] = review[i, j]
            if gain >= plan.stop and (
                plan.require_check < 0
                or (evaluations is not None and evaluations[i, j] >= plan.require_check)
            ):
                break
    masked = replace(pool, valid=observed)
    ids = choose(masked, rule, evaluations)
    checks = int(observed.sum() + observed.any(1).sum()) if review is not None else 0
    return ids, (steps, seen, checks)


def prepared(family, seed):
    task = make(family, seed, full_stream=True)
    order = np.random.default_rng([seed, 903]).random((CAP, TREATMENTS)).argsort(1)
    return task, order


def trial(item, rule, plan, learner=fit):
    task, order = item
    ids, cost = collect(
        task.pool, order, rule, plan, review=task.review if rule.review else None
    )
    return run(task, ids, learner), len(ids), cost


def optimize(tasks, rule):
    trace = []

    @lru_cache(None)
    def score(plan):
        values = [trial(t, rule, plan)[0] for t in tasks]
        counts = (sum(v.working for v in values), sum(v.scenes for v in values))
        trace.append({"plan": asdict(plan), "working": counts[0], "scenes": counts[1]})
        return counts

    path = [DEFAULT]
    while True:
        plan = path[-1]
        candidates = [
            replace(plan, **{field: value})
            for field, options in MOVES.items()
            if rule.review or field != "require_check"
            for value in options
        ]
        better = max([plan, *candidates], key=score)
        if better == plan:
            return {
                "plan": asdict(plan),
                "path": [asdict(p) for p in path],
                "attempts": trace,
            }
        path.append(better)


def develop(out):
    tasks = [
        prepared(f, 200000 + 1000 * i + j)
        for i, f in enumerate(DEVELOPMENT)
        for j in range(N_DEV)
    ]
    answer = {
        name: optimize(tasks, r)
        for name, r in zip(("free", "review"), locked(), strict=True)
    }
    dump(out / "plans.json", answer)


def fixed_plans():
    plans = json.loads((DATA / "plans.json").read_text())
    return [
        (name, r, Plan(**plans[name]["plan"]))
        for name, r in zip(("free", "review"), locked(), strict=True)
    ]


COLUMNS = [
    "seed",
    "arm",
    "plan",
    "cost",
    "starts",
    "checks",
    "teachers",
    "working",
    "scenes",
    "damage",
    "nominal",
    "alpha",
]


def confirm(out, stock_family=None):
    if stock_family is None:
        learner, size, name = fit, N_TEST, "allocation"
    else:
        from .stock import fit as learner

        size, name = N_STOCK, "stock-allocation-" + FAMILIES[stock_family].name
    with (out / f"{name}.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(COLUMNS)
        for arm, rule, winner in fixed_plans():
            for i, f in enumerate(FAMILIES):
                if stock_family is not None and stock_family != i:
                    continue
                for variant, plan in [("fixed", DEFAULT), ("active", winner)]:
                    for j in range(size):
                        seed = 300000 + 1000 * i + j
                        v, count, cost = trial(prepared(f, seed), rule, plan, learner)
                        writer.writerow(
                            [
                                seed,
                                arm,
                                variant,
                                *cost,
                                count,
                                int(v.working),
                                v.scenes,
                                v.damage,
                                int(v.nominal),
                                v.alpha,
                            ]
                        )
                        if stock_family is not None:
                            file.flush()
    if stock_family is None:
        dump(out / "allocation.json", summarize(out))


def summarize(out, stock=False, subset=False):
    size = N_STOCK if stock or subset else N_TEST
    files = (
        [out / f"stock-allocation-{f.name}.csv" for f in FAMILIES]
        if stock
        else [out / "allocation.csv"]
    )
    raw = {}
    for path in files:
        with path.open() as file:
            for row in csv.DictReader(file):
                key = (row.pop("arm"), row.pop("plan"), int(row.pop("seed")))
                archive.require(key not in raw, "duplicate result")
                raw[key] = row
    require_n = len(FAMILIES) * 4 * (N_STOCK if stock else N_TEST)
    archive.require(len(raw) == require_n, "unexpected allocation trials")
    result = {}
    for arm in ("free", "review"):
        totals, changes = {}, []
        for i, f in enumerate(FAMILIES):
            ok, counts = [], {}
            for variant in ("fixed", "active"):
                group = []
                for j in range(size):
                    r = raw[arm, variant, 300000 + 1000 * i + j]
                    group.append(
                        [
                            int(r[k])
                            for k in (
                                "working",
                                "teachers",
                                "cost",
                                "starts",
                                "checks",
                                "scenes",
                                "damage",
                                "nominal",
                            )
                        ]
                    )
                work, count, renders, starts, checks, scenes, damage, nominal = (
                    np.array(group).T
                )
                archive.require(
                    np.all(renders == BUDGET)
                    and np.isin(work, (0, 1)).all()
                    and np.isin(nominal, (0, 1)).all()
                    and np.all((starts >= BUDGET // 4) & (starts <= CAP))
                    and np.all((0 <= count) & (count <= COUNT))
                    and np.all(
                        (0 <= scenes) & (0 <= damage) & (scenes + damage <= SCENES)
                    )
                    and not np.any(((work + nominal + scenes) > 0) & (count < COUNT)),
                    "bad costs or counts",
                )
                ok.append(work)
                counts[variant] = {
                    "working": int(work.sum()),
                    "incomplete": int((count < COUNT).sum()),
                    "renders": int(renders.sum()),
                    "starts": int(starts.sum()),
                    "checks": int(checks.sum()),
                    "scenes": int(scenes.sum()),
                    "damage": int(damage.sum()),
                    "nominal": int(nominal.sum()),
                }
            totals[f.name] = counts
            changes.append(ok[1] - ok[0])
        delta = np.array(changes)
        stats = paired(delta)
        result[arm] = {
            "families": totals,
            "paired": stats,
            "gate": None
            if stock or subset
            else bool(
                delta.mean() >= 0.05
                and delta.mean(1).min() >= -0.05
                and stats["interval_pp"][0] > 0
            ),
        }
    if stock:
        result["same_seeds_fast"] = summarize(out, subset=True)
    return result


def replay(out):
    rows = archive.load()
    a, b, c = [transfer.ratings(reader, rows) for reader in "abc"]
    results = {}
    for vibe, frames in archive.read(DATA / "frames.json").items():
        local = [r for r in rows if r["vibe"] == vibe]
        p, review = transfer.pool_for(local, "valid", a)
        # Include rejected starts. Their three missing options cost nothing.
        idx = np.array([r["scene"] - 1 for r in local[::TREATMENTS]])
        rejected = np.ones(len(frames), bool)
        rejected[idx] = False

        def fill(values, frames=frames, idx=idx):
            res = np.zeros((len(frames), *values.shape[1:]), dtype=values.dtype)
            res[idx] = values
            return res

        archive.require(
            np.array_equal(np.array(frames)[idx], p.frame), "framing mismatch"
        )
        pool = Pool(
            np.array(frames),
            fill(p.off),
            fill(p.on),
            fill(p.quality),
            fill(p.matched),
            fill(p.valid),
        )
        order = np.tile(np.arange(TREATMENTS), (len(frames), 1))
        full = len(local) + len(frames)
        results[vibe] = {}
        for name, rule, plan in fixed_plans():
            records = {}
            for arm, config, budget in [
                ("fixed", DEFAULT, 3 * full // 4),
                ("active", plan, 3 * full // 4),
                ("all", DEFAULT, full),
                ("early", replace(plan, balance=False), full),
            ]:
                ids, cost = collect(
                    pool,
                    order,
                    rule,
                    config,
                    review=fill(review) if rule.review else None,
                    budget=budget,
                    rejected=rejected,
                )
                keys = [(vibe, k // 3 + 1, k % 3 + 1) for k in ids]
                good = sum(transfer.clear(b, k) and transfer.clear(c, k) for k in keys)
                records[arm] = {
                    "renders": cost[0],
                    "starts": cost[1],
                    "checks": cost[2],
                    "teachers": len(ids),
                    "both": good,
                }
            results[vibe][name] = records
    dump(out / "replay.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("develop", "test", "replay", "stock", "summary")
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--family", type=int, choices=range(len(FAMILIES)))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "stock":
        if args.family is None:
            parser.error("Specify --family for each stock shard")
        confirm(args.out, args.family)
    elif args.stage == "summary":
        dump(args.out / "stock-allocation.json", summarize(args.out, stock=True))
    else:
        {"develop": develop, "test": confirm, "replay": replay}[args.stage](args.out)
