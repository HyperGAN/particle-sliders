"""Prepay the same 16-pair selection and freeze forecasts before any game training."""

import argparse
import csv
from dataclasses import replace
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..policy import COUNT
from . import (
    agreement,
    breadth,
    collect,
    geometry,
    middle,
    release,
    saving,
    simulate,
    stock,
    stream,
    strength_forecast,
    texture_game,
    textures,
    uncertainty,
    votes,
)

TAG = "stream"
PLAN = TAG + "-plan.csv"
FROZEN = "b191d8a7bb2b490923358dc64bef4c1c331e886e8c42cfa1444fa49d5b689f5a"
HEAD = [*stock.HEAD, "starts", "renders", "direction", "limited", "targets_sha256"]
COLUMNS = [*HEAD, "raw_joint", "matched_joint_of_24"]
BASELINES = ("ten_all", "ten", "full_all", "full")
COARSE = ("coarse_ten_all", "coarse_ten", "coarse_stopped_all", "coarse_stopped")
TARGETED = ("clean", *BASELINES, "minimum", "stopped_all", "random", "stopped")
N = 32
SUBSET = 8


def tasks(shard=None):
    for j, (c, e) in enumerate(stock.CELLS):
        for i in range(N):
            if shard is None or 2 * j + i // (N // 2) == shard:
                yield c, e, 930000 + 1000 * j + i


def choices(task, reader, floor, scoring, rank, plan):
    table, full, second = middle.setup(task, reader, scoring, rank)
    stopped = stream.purchase(task, table, floor)
    ten = second.pay(plan)
    require(
        np.array_equal(stream.purchase(task, table, 32), second.initial),
        "changed 32-start minimum",
    )
    require(np.all(~stopped | second.initial[: len(stopped)]), "unmatched purchase")
    # Only the price-specific masks and their paid observations enter estimation.
    options = [("ten", ten, ("all", "top"))]
    if reader == "targeted":
        options.extend(
            [("full", full, ("all", "top")), ("minimum", second.initial, ("top",))]
        )
    options.append(
        (
            "stopped",
            stopped,
            ("all", "random", "top") if reader == "targeted" else ("all", "top"),
        )
    )
    for price, paid, methods in options:
        pairs = stream.paid_pairs(task, table, paid, scoring)
        ids = pairs.pick(rank)
        for method in methods:
            name = {"top": price, "all": price + "_all", "random": "random"}[method]
            prefix = "coarse_" if reader == "coarse" else ""
            coef, selected, limited = stream.target(task, ids, pairs, rank, method)
            yield prefix + name, ids, paid, coef, selected, limited


def trials(source, shard=None):
    scoring, rank, plan = study.locked()[1], agreement.ranks()[1], middle.locked()[0]
    floor = stream.locked(source)
    require(floor == 24, "different stopping rule")
    gram = textures.moments(textures.locked(source))
    for c, e, seed in tasks(shard):
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        fitted = replace(t, gram=gram)

        def emit(name, ids, paid, coef, selected, limited, t=t, c=c, fitted=fitted):
            size = 0 if paid is None else len(paid)
            cost = 0 if paid is None else size + int(paid.sum())
            _, head, scenes, _ = stock.packet(t, c, name, ids, paid, cost=cost)
            digest = archive.digest(np.asarray(coef, dtype="<f8").tobytes())
            meta = [
                *head,
                size,
                cost,
                " ".join(map(str, selected)),
                int(limited),
                digest,
            ]
            require(len(scenes) < COUNT or np.all(coef == coef[0]), "not a common edit")
            return (fitted, head, np.arange(len(scenes)), coef), meta

        yield emit("clean", None, None, simulate.teachers(t, None)[1], [], False)
        for reader in saving.READERS:
            if reader == "coarse" and seed % 1000 >= SUBSET:
                continue
            for case in choices(t, reader, floor, scoring, rank, plan):
                yield emit(*case)


def predictions(job, first, history):
    """Reuse each simulated fit across the two evaluation banks."""
    t, _, ids, coef = job
    if len(ids) < COUNT:
        return [0, 0]
    fit = uncertainty.observe(t.gram, coef)
    nearest = strength_forecast.nearest(
        np.linalg.norm(fit.response), *history[t.effect]
    )
    residual = np.linalg.solve(fit.transform, nearest)
    w = np.concatenate([fit.weight[None], fit.weight + residual])
    goal = pixels.filters(t.effect)[0]

    def works(gram):
        require(
            ((goal * (gram @ goal)).sum((1, 2)) > 1.0e-12).all(), "negligible reference"
        )
        yes = pixels.passing(*pixels.readings(gram, w[:, None], goal))
        counts = yes.reshape(len(w), 4, 16).sum(2)
        return (counts.min(1) >= 8) & (counts.sum(1) >= 52)

    both = works(t.test) & works(first)
    return [int(both[0]), int(both[1:].sum())]


def predict(out, source, cache):
    panel = (
        geometry.extract(cache, ("test",))
        if cache
        else archive.read(source / geometry.FILE)
    )
    first = geometry.bank(
        panel["test"], "test", archive.read(source / "color-test.json")["source"]
    )
    history = strength_forecast.library(source)
    with (out / PLAN).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for job, meta in trials(source):
            w.writerow([*meta, *predictions(job, first, history)])


def panel(shard=None, *, source=simulate.DATA, ledger=None):
    require(
        archive.digest((source / PLAN).read_bytes()) == FROZEN, "changed stream plan"
    )
    wanted = set(tasks(shard))
    rows = (
        r
        for r in votes.records(source / PLAN, COLUMNS)
        if (r[0], r[1], int(r[2])) in wanted
    )
    for (job, meta), row in zip(trials(source, shard), rows, strict=True):
        require(
            list(map(str, meta)) == row[: len(HEAD)], "changed purchases or targets"
        )
        if ledger is not None:
            ledger.append(dict(zip(COLUMNS, row, strict=True)))
        yield job


def checked_purchase(
    t, head, coefficients, receipt, floor, *, return_map=False, **options
):
    """Rebuild this request through the public callbacks on complete RGB fields."""
    reader = "coarse" if head[3].startswith("coarse_") else "targeted"
    view = saving.view(t, reader)
    seen = {}
    actions = []

    def start(i):
        require(i == len(seen), "repeated or skipped start")
        x = pixels.drawing(0, view.frame[i], t.indices[i])[1]
        seen[i] = x
        return collect.Neutral(view.frame[i], view.off[i], 0, x)

    def edit(i, k):
        require(i in seen and (i, k) not in actions, "invalid purchase order")
        actions.append((i, k))
        if not view.valid[i, k]:
            return None
        return collect.Edit(
            view.on[i, k],
            int(2 * view.review[i, k]),
            view.quality[i, k],
            view.matched[i, k],
            seen[i] @ t.coef[i, k],
        )

    result = stream.run(start, edit, seed=t.seed, floor=floor, **options)
    mask = np.zeros_like(view.valid[: len(seen)])
    for i, k in actions:
        mask[i, k] = True

    def keys(pairs):
        return np.array([i * mask.shape[1] + k for i, k in pairs], dtype=int)

    _, actual, _, _ = stock.packet(
        t, head[0], head[3], keys(result.chosen), mask, cost=result.renders
    )
    require(
        actual == head
        and result.bought == tuple(actions)
        and result.starts == len(seen) == int(receipt["starts"])
        and result.renders == int(receipt["renders"])
        and keys(result.direction).tolist()
        == list(map(int, receipt["direction"].split()))
        and result.limited == bool(int(receipt["limited"])),
        "different purchases through the public interface",
    )
    if head[4] < COUNT:
        require(result.common is None, "trained on incomplete collection")
        return (0.0, None) if return_map else 0.0
    error = float(np.max(np.abs(coefficients - result.common)))
    require(error < 1.0e-9, "different estimate from full pixels")
    return (error, result.common) if return_map else error


def verify(source):
    floor = stream.locked(source)
    records = []
    errors = []
    for t, head, _, coef in panel(source=source, ledger=records):
        if head[3] in ("stopped", "coarse_stopped"):
            errors.append(checked_purchase(t, head, coef, records[-1], floor))
    require(len(errors) == (N + SUBSET) * len(stock.CELLS), "missing callback check")
    return {"collections": len(errors), "max_abs": max(errors)}


def fit(out, source, shard):
    from .. import field

    require(all(version(k) == v for k, v in release.STACK.items()), "different game")
    stock.fit_trials(
        out,
        shard,
        TAG,
        panel(shard, source=source),
        fit=partial(field.fit, release=release.VERSION),
        prepare=partial(texture_game.teaching, textures.locked(source)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "fit", "verify"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "predict":
        predict(args.out, args.source, args.cache)
    elif args.stage == "verify":
        study.dump(args.out / "stream-callbacks.json", verify(args.source))
    elif args.shard is None:
        parser.error("fit requires --shard")
    else:
        fit(args.out, args.source, args.shard)
