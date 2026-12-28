"""Run the starting 96-render recipes on the same draws as the finalists."""

import argparse
import csv
from functools import partial
from importlib.metadata import version
from pathlib import Path

from .. import archive, pixels, study
from ..archive import require
from ..policy import COUNT
from . import (
    agreement,
    breadth,
    few_game,
    mode_game,
    recovery,
    release,
    retry,
    simulate,
    stock,
    votes,
)

TAG = "combined"
PLAN = TAG + "-plan.csv"
ARMS = ("clean", "balanced", "breadth", "agreement")
COLUMNS = [*stock.HEAD, "renders", "eligible", "selected", "fast"]
SIZE = few_game.N * len(ARMS) // 2
DIGEST = "937a13f5b1b72dd324e718aa62d79d84229e52fdbaa8141a4d7505541b754f10"


def candidates(tasks):
    rule = study.locked()[1]
    plan, prior, ranks = breadth.locked(), retry.locked(), agreement.ranks()
    for c, e, seed in tasks:
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        options = stock.selections(t, rule, plan, prior)
        mask = options["breadth"][1]
        options["agreement"] = stock.extra(t, mask, plan, rule, ranks)["agreement"]
        for arm in ARMS:
            chosen, seen = options[arm]
            yield stock.packet(t, c, arm, chosen, seen), chosen, seen


def proposals(source, shard=None):
    photos = mode_game.first(source)
    for job, chosen, mask in candidates(few_game.tasks(shard)):
        t, head, scenes, coef = job
        price = eligible = 0
        ids = ""
        if mask is not None:
            price = len(mask) + int(mask.sum())
            eligible = int((mask & t.menu.valid[: len(mask)]).sum())
            ids = " ".join(str(i) for i in chosen)
            require(price == 96 and len(chosen) <= eligible, "incorrect original price")
        w = pixels.fit(t.gram[scenes], coef) if len(scenes) == COUNT else None
        forecast = recovery.score((t.test, photos), t.effect, w)[2]
        yield job, list(map(str, [*head, price, eligible, ids, forecast]))


def plan(out, source):
    require(
        archive.digest((source / few_game.PLAN).read_bytes()) == few_game.FROZEN,
        "changed finalist plan",
    )
    paired = [
        row[:3]
        for row in votes.records(source / few_game.PLAN, few_game.COLUMNS)
        if row[3] == "clean"
    ]
    with (out / PLAN).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for (_, row), key in zip(
            proposals(source), (k for k in paired for _ in ARMS), strict=True
        ):
            require(row[:3] == key, "unmatched draws")
            writer.writerow(row)


def checked(source, shard=None):
    path = source / PLAN
    require(
        archive.digest(path.read_bytes()) == DIGEST, "different baseline predictions"
    )
    expected = list(votes.records(path, COLUMNS))
    require(len(expected) == stock.SHARDS * SIZE, "incomplete baseline plan")
    if shard is not None:
        expected = expected[shard * SIZE : (shard + 1) * SIZE]
    for (job, row), prior in zip(proposals(source, shard), expected, strict=True):
        require(row == prior, "changed baseline purchase or prediction")
        yield job


def fit(out, source, shard):
    from .. import field

    require(all(version(k) == v for k, v in release.STACK.items()), "wrong game stack")
    stock.fit_trials(
        out,
        shard,
        TAG,
        checked(source, shard),
        fit=partial(field.fit, release=release.VERSION),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "fit"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == "plan":
        plan(a.out, a.source)
    elif a.shard is not None:
        fit(a.out, a.source, a.shard)
    else:
        p.error("fit needs a shard")
