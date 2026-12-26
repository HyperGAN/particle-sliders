"""Reproducible search and paired confirmation. Run with -m from the checkout."""

import argparse
import csv
import hashlib
import json
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from .policy import CASE, COUNT, GRID, STRENGTH, Rule, choose, random_valid
from .toy import DEVELOPMENT, FAMILIES, evaluate, fit, make, run

N_DEV = 64
N_TEST = 256
N_STOCK = 24
ARMS = ("clean", "sequential", "case", "free", "review")
EXTRA = ("strength", "random", "shuffled", "review_only")
DATA = Path(__file__).with_name("results")


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def seeds(index, stage):
    n = {"dev": N_DEV, "test": N_TEST, "stock": N_STOCK}[stage]
    start = (10_000 if stage == "dev" else 100_000) + 1_000 * index
    return range(start, start + n)


def sanity(tasks):
    passed = {}
    for name, group in tasks.items():
        good = sum(run(t, None).working for t in group)
        for t in group:
            # A full-strength change to another site should fail.
            for y in (np.zeros_like(t.clean.goal), np.roll(t.clean.goal, 4, axis=0)):
                w = fit(t.clean.x, y, seed=t.seed)
                if evaluate(t.test, w, 1.0).working:
                    raise RuntimeError("Null or displaced control passed")
        if good < 0.95 * len(group):
            raise RuntimeError(f"Clean ceiling too low on {name}")
        passed[name] = good
    return passed


def selections(task, free, review, extra=False):
    p = task.pool
    arms = {
        "clean": None,
        "sequential": task.sequential,
        "case": choose(p),
        "free": choose(p, free),
        "review": choose(p, review, task.review),
    }
    if extra:
        arms.update(
            strength=choose(p, STRENGTH),
            random=random_valid(p, np.random.default_rng([task.seed, 1])),
            shuffled=choose(p, free, shuffle=np.random.default_rng([task.seed, 2])),
            review_only=choose(p, Rule(review=4.0), task.review),
        )
    return arms


def climb(score, *, with_review):
    """Best one-coordinate improvement. A tie stays put, then follows grid order."""
    current = CASE
    path = [current]
    while True:
        trials = [
            replace(current, **{field: val})
            for field, domain in GRID.items()
            if with_review or field != "review"
            for val in domain
            if val != getattr(current, field)
        ]
        winner = max([current, *trials], key=score)
        if winner == current:
            return path
        current = winner
        path.append(current)


def develop(out):
    tasks = {
        f.name: [make(f, s) for s in seeds(i, "dev")] for i, f in enumerate(DEVELOPMENT)
    }
    clean = sanity(tasks)
    print("Clean ceilings and negative controls OK", clean, flush=True)
    trace = []

    @lru_cache(None)
    def score(rule):
        values = []
        for group in tasks.values():
            for task in group:
                ids = choose(task.pool, rule, task.review if rule.review else None)
                values.append(run(task, ids))
        key = (sum(v.working for v in values), sum(v.scenes for v in values))
        trace.append({"rule": asdict(rule), "sliders": key[0], "scenes": key[1]})
        return key

    paths = {}
    for name in ("free", "review"):
        path = climb(score, with_review=name == "review")
        paths[name] = [
            {"rule": asdict(r), "sliders": score(r)[0], "scenes": score(r)[1]}
            for r in path
        ]
        print(name, paths[name], flush=True)
    dump(out / "search.json", trace)
    lock = {
        "paths": paths,
        "clean": clean,
        "n_rules": len(trace),
        "search_hash": hashlib.sha256((out / "search.json").read_bytes()).hexdigest(),
    }
    dump(out / "lock.json", lock)


def locked(directory=DATA):
    lock = json.loads((directory / "lock.json").read_text())
    raw = (directory / "search.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != lock["search_hash"]:
        raise ValueError("Changed development trace")
    paths = lock["paths"]
    rules = tuple(Rule(**paths[k][-1]["rule"]) for k in ("free", "review"))
    if rules[0].review:
        raise ValueError("The primary selection must not use the extra reader")
    return rules


def confirm(out, stage, lock, families):
    if stage == "stock":
        from .stock import fit as learner
    else:
        learner = fit

    rules = locked(lock)
    for i in families:
        family = FAMILIES[i]
        print(stage, family.name, flush=True)
        path = out / f"{stage}-{family.name}.csv"
        with path.open("w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(
                [
                    "seed",
                    "arm",
                    "spent",
                    "teachers",
                    "working",
                    "scenes",
                    "damage",
                    "nominal",
                    "alpha",
                ]
            )
            for seed in seeds(i, stage):
                task = make(family, seed)
                selected = selections(task, *rules, extra=stage == "test")
                for arm, ids in selected.items():
                    v = run(task, ids, learner)
                    writer.writerow(
                        [
                            seed,
                            arm,
                            0 if ids is None else len(task.pool.frame),
                            COUNT if ids is None else len(ids),
                            int(v.working),
                            v.scenes,
                            v.damage,
                            int(v.nominal),
                            v.alpha,
                        ]
                    )
                file.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "test", "stock"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--lock", type=Path, default=DATA)
    parser.add_argument(
        "--families",
        type=int,
        nargs="+",
        choices=range(len(FAMILIES)),
        default=range(len(FAMILIES)),
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "dev":
        develop(args.out)
    else:
        confirm(args.out, args.stage, args.lock, args.families)


if __name__ == "__main__":
    main()
