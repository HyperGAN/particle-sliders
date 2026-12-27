"""Independent training check of the frozen clear-replacement rule."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import pixels, toy
from .archive import require
from .policy import COUNT, TREATMENTS, choose
from .replace import protect
from .study import N_STOCK, N_TEST, dump, locked
from .summarize import paired

BASE = ("sequential", "replacement")
FULL = (*BASE, "free", "review")


def selected(pool, original, clear, grades, rules):
    """Choose only within the paid, hard-gated prefix. Retain existing slots."""
    candidates = [
        (int(i), int(i) // TREATMENTS, clear.flat[i], pool.on.flat[i])
        for i in np.flatnonzero(pool.valid)
    ]
    ids = protect(candidates, original)
    added = set(ids) - set(original)
    require(
        all(clear.flat[i] for i in added)
        and not any(clear.flat[i] for i in set(original) - set(ids)),
        "unexpected swap",
    )
    checks = len(candidates) + int(pool.valid.any(1).sum())
    return {
        "replacement": ids,
        "free": choose(pool, rules[0]),
        "review": choose(pool, rules[1], grades),
    }, (len(pool.frame), len(original), len(added), checks)


def response(family, seed, rules, learner):
    t = toy.make(family, seed)
    new, cost = selected(t.pool, t.sequential, t.clear, t.review, rules)
    ids = {"sequential": t.sequential, **new}
    results = {}
    for name in FULL if learner is toy.fit else BASE:
        v = toy.run(t, ids[name], learner)
        results[name] = (int(v.working), v.scenes, v.alpha, int(v.nominal), v.damage)
    return cost, results


def image_trial(effect, seed, rules, *, show=None):
    costs = []

    def compare(pool, ids, spent, checks):
        prefix = replace(
            pool, valid=pool.valid & (np.arange(len(pool.frame))[:, None] < spent)
        )
        # The pixel toy defines OFF grade 0. Only a clear positive yields +1.
        new, (_, kept, swaps, reads) = selected(prefix, ids, checks == 1, checks, rules)
        costs.append((spent, kept, swaps, reads))
        return new

    values = pixels.experiment(effect, seed, [], compare=compare, show=show)
    require(values.pop("clean")[0] == 1, "clean ceiling failed")
    return costs[0], values


def run(out, shard=None):
    rules = locked()
    if shard is None:
        learner = toy.fit
        arms, size, file = FULL, N_TEST, "confirm"
    else:
        from .stock import fit as learner

        arms, size, file = BASE, N_STOCK, f"confirm-stock-{shard}"
    with (out / f"{file}.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "family",
                "seed",
                "spent",
                "kept",
                "swaps",
                "checks",
                *(
                    f"{name}_{field}"
                    for name in arms
                    for field in ("working", "scenes", "alpha", "nominal", "damage")
                ),
            ]
        )
        for i, family in enumerate((*toy.FAMILIES, *pixels.EFFECTS)):
            if shard is not None and i != shard:
                continue
            for j in range(size):
                if i < len(toy.FAMILIES):
                    seed = 500000 + i * 1000 + j
                    cost, values = response(family, seed, rules, learner)
                    label = family.name
                else:
                    seed = 510000 + (i - len(toy.FAMILIES)) * 1000 + j
                    cost, values = image_trial(family, seed, rules)
                    label = family
                writer.writerow(
                    [label, seed, *cost, *(x for k in arms for x in values[k])]
                )
                if shard is not None:
                    f.flush()


def compare(rows, families, start, n, arms):
    draws, raw_draws, totals = [], [], {}
    for i, family in enumerate(families):
        group = [r for r in rows if r["family"] == family][:n]
        first = start + 1000 * i
        require(
            [int(r["seed"]) for r in group] == list(range(first, first + n)),
            "wrong seeds",
        )
        wins = {k: np.array([int(r[f"{k}_working"]) for r in group]) for k in arms}
        require(all(np.isin(v, [0, 1]).all() for v in wins.values()), "invalid result")
        nominal = {k: np.array([int(r[f"{k}_nominal"]) for r in group]) for k in arms}
        require(
            all(np.isin(v, [0, 1]).all() for v in nominal.values()),
            "invalid nominal result",
        )
        for r in group:
            require(0 <= int(r["swaps"]) <= int(r["kept"]) <= COUNT, "bad cache")
            for arm in arms:
                good, damage = int(r[f"{arm}_scenes"]), int(r[f"{arm}_damage"])
                require(0 <= good <= 64 - damage <= 64, "invalid scene counts")
                if arm in BASE and int(r["kept"]) < COUNT:
                    require(
                        good
                        == damage
                        == int(r[f"{arm}_working"])
                        == int(r[f"{arm}_nominal"])
                        == 0,
                        "credited incomplete cache",
                    )
        draws.append(wins["replacement"] - wins["sequential"])
        raw_draws.append(nominal["replacement"] - nominal["sequential"])
        totals[family] = {
            "working": {k: int(v.sum()) for k, v in wins.items()},
            "nominal": {k: int(v.sum()) for k, v in nominal.items()},
            "damage": {k: sum(int(r[f"{k}_damage"]) for r in group) for k in arms},
            "incomplete": sum(int(r["kept"]) < COUNT for r in group),
            "swaps": sum(int(r["swaps"]) for r in group),
            "checks": sum(int(r["checks"]) for r in group),
        }
    delta = np.array(draws)
    stats = paired(delta)
    return {
        "requests": delta.size,
        "families": totals,
        "paired": stats,
        "nominal_paired": paired(np.array(raw_draws)),
        "gate": None
        if n == N_STOCK
        else bool(
            delta.mean() >= 0.05
            and delta.mean(1).min() >= -0.05
            and stats["interval_pp"][0] > 0
        ),
    }


def summary(out, stock=False):
    names = [f.name for f in toy.FAMILIES]
    with (out / "confirm.csv").open() as f:
        rows = list(csv.DictReader(f))
    require(
        len(rows) == (len(names) + len(pixels.EFFECTS)) * N_TEST, "wrong trial count"
    )
    if not stock:
        return {
            "response": compare(rows, names, 500000, N_TEST, FULL),
            "pixels": compare(rows, pixels.EFFECTS, 510000, N_TEST, FULL),
        }
    stock_rows = []
    for i in range(len(names)):
        with (out / f"confirm-stock-{i}.csv").open() as f:
            stock_rows.extend(csv.DictReader(f))
    expected = {r["seed"]: r for r in rows}
    require(
        len(stock_rows) == len(names) * N_STOCK
        and all(
            r[k] == expected[r["seed"]][k]
            for r in stock_rows
            for k in ("family", "spent", "kept", "swaps", "checks")
        ),
        "unpaired draws",
    )
    return {
        "stock": compare(stock_rows, names, 500000, N_STOCK, BASE),
        "same_seeds_fast": compare(rows, names, 500000, N_STOCK, FULL),
    }


def previews(out):
    rows = []
    for i, effect in enumerate(pixels.EFFECTS):
        show = {}
        image_trial(effect, 510000 + i * 1000, locked(), show=show)
        rows.append(show)
    pixels.sheet(
        out / "confirm.png",
        rows,
        ("off", "sequential", "replacement", "free", "review", "goal"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("test", "stock", "summary"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--family", type=int, choices=range(len(toy.FAMILIES)))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "stock":
        if args.family is None:
            parser.error("Specify --family for each stock shard")
        run(args.out, args.family)
    elif args.stage == "test":
        run(args.out)
        dump(args.out / "confirm.json", summary(args.out))
        previews(args.out)
    else:
        dump(args.out / "confirm-stock.json", summary(args.out, stock=True))
