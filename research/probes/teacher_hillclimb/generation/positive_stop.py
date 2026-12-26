"""Search the four earlier collections for an affordable stopping count."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from . import color, simulate, standards
from . import positive as p

FILE = "positive-stop.json"
DRAWS = 128
COUNTS = range(3, 11)


def outcomes(orders, options, k, gram, goals, e):
    weights, prices = [], []
    for order in orders:
        estimate = p.estimate((options[i] for i in order), stop_after=k)
        prices.append(estimate["prompts"])
        w = estimate["weight"]
        weights.append(np.zeros((4, 3)) if w is None else w)
    x = np.stack(weights)[:, None]

    def passed(goal):
        flags = pixels.passing(*pixels.readings(gram, x, goal))
        return np.array([color.summary(f)["working"] for f in flags]), int(flags.sum())

    hit, scenes = passed(goals[e])
    wrong = sum(
        int(passed(goal)[0].sum()) for label, goal in goals.items() if label != e
    )
    return {
        "working": int(hit.sum()),
        "scenes": scenes,
        "wrong": wrong,
        "purchases": int(sum(prices)),
    }


def summarize(detail, reference=None):
    styles = {}
    for e in p.marginal.TINTS:
        rows = [r for key, r in detail.items() if key.endswith("/" + e)]
        styles[e] = {
            "rate": sum(r["working"] for r in rows) / (2 * DRAWS),
            "scenes": sum(r["scenes"] for r in rows) / (2 * DRAWS * 64),
            "wrong": sum(r["wrong"] for r in rows),
            "price": sum(r["purchases"] for r in rows) / (2 * DRAWS),
        }
    cost = sum(r["price"] for r in styles.values()) / 2
    accepted = (
        reference is not None
        and cost <= 24
        and all(
            v["rate"] >= 0.9
            and v["scenes"] >= reference[e]["scenes"] - 0.03
            and not v["wrong"]
            for e, v in styles.items()
        )
    )
    return {"cells": detail, "styles": styles, "price": cost, "accepted": accepted}


def search(source):
    gram = standards.bank(archive.read(source / "color-test.json"), "test")
    goals = standards.standards(source)
    data = {k: {} for k in (None, *COUNTS)}
    for j, (b, e, pool) in enumerate(p.catalog(source, True)):
        options = [[(key[2], pool[key])] for key in p.jobs(b, e, "suffix")]
        rng = np.random.default_rng(920000 + j)
        orders = [rng.permutation(32) for _ in range(DRAWS)]
        for k, table in data.items():
            table[b + "/" + e] = outcomes(orders, options, k, gram, goals, e)
    base = summarize(data[None])
    rows = {str(k): summarize(data[k], base["styles"]) for k in COUNTS}
    candidates = [(r["price"], int(k)) for k, r in rows.items() if r["accepted"]]
    return {
        "permutations": DRAWS,
        "reference": base,
        "candidates": rows,
        "selected": min(candidates)[1] if candidates else None,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--source", type=Path, default=simulate.DATA)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    study.dump(args.out / FILE, search(args.source))
