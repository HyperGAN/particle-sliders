"""Choose the cost of a full-field learner using only clean reference effects."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import pixels
from .archive import read, require
from .policy import COUNT
from .study import DATA, dump

CONFIGS = [
    {"steps": steps, "lr": lr, "rotate": rotate}
    for (steps, lr), rotate in product(
        ((96, 0.0125), (128, 0.00625), (192, 0.005)), (False, True)
    )
]
SEEDS = (811, 812, 813)


def wrong_effect(effect):
    return pixels.filters(next(k for k in pixels.EFFECTS if k != effect))[0]


def develop(out, index):
    from .field import fit

    config = CONFIGS[index]
    report = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        x = np.stack(
            [
                pixels.drawing(0, i % 4, k)[1]
                for i, k in enumerate(rng.choice(96, COUNT, replace=False))
            ]
        )
        test = pixels.bank(
            2, np.repeat(np.arange(4), 16), rng.choice(96, 64, replace=False)
        )[0]
        cal = pixels.bank(
            1, np.repeat(np.arange(4), 6), rng.choice(96, 24, replace=False)
        )[0]
        for effect in pixels.EFFECTS:
            goal = pixels.filters(effect)[0]
            w = fit(x, x @ goal, seed=seed, **config)
            gain, spill = pixels.readings(test, w, goal)
            ok, scenes, alpha, raw, damage = pixels.score(
                cal, test, w, goal, diagnostics=True
            )
            wrong = pixels.score(cal, test, w, wrong_effect(effect))[0]
            record = {
                "seed": seed,
                "effect": effect,
                "working": ok,
                "wrong": wrong,
                "scenes": scenes,
                "alpha": alpha,
                "nominal": raw,
                "damage": damage,
                "error": float(np.mean((gain - 1) ** 2 + spill**2)),
            }
            report.append(record)
            print(index, record, flush=True)
    dump(out / f"control-{index}.json", {"config": config, "runs": report})


def choose(out):
    good = []
    for index, config in enumerate(CONFIGS):
        report = read(out / f"control-{index}.json")
        rows = report["runs"]
        require(
            report["config"] == config
            and [(r["seed"], r["effect"]) for r in rows]
            == list(product(SEEDS, pixels.EFFECTS)),
            "incorrect control grid",
        )
        if all(r["working"] and not r["wrong"] for r in rows):
            good.append(
                (config["steps"], sum(r["error"] for r in rows) / len(rows), index)
            )
    require(good, "no qualified configuration")
    _, _, winner = min(good)
    return {"index": winner, "config": CONFIGS[winner]}


def locked():
    lock = read(DATA / "field-lock.json")
    require(lock == choose(DATA), "clean learner lock changed")
    return lock["config"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--config", type=int, choices=range(len(CONFIGS)))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.config is None:
        dump(args.out / "field-lock.json", choose(args.out))
    else:
        develop(args.out, args.config)
