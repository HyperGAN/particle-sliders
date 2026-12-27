"""Test a balanced print chart against the original and a reusable silver filter."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from .. import archive
from ..archive import require
from ..policy import COUNT
from . import charts, confirm, decoder, equalize, positive_game, simulate, standards

FIT = ("original", "balanced")
CHEAP = ("transfer", "direct")
TARGETS = ("exact", *positive_game.GRADED)
FITS = "chroma-parameters.csv"
FORECAST = "chroma-forecast.csv"


def transfer(silver_fit, silver, w):
    """Remove the desired tint before estimating the correction. Keep the original RGB."""
    require(
        all(
            x.shape == (4, 3) and np.isfinite(x).all() for x in (silver_fit, silver, w)
        ),
        "invalid affine map",
    )
    # x' = x - [x,1] @ (w - silver), without clipping. Apply the silver
    # residual to x' and add it to x. An exact silver fit gives w.
    return silver_fit - (w - silver) @ silver_fit[:3]


class Case(charts.Case):
    def attempts(self):
        start = 980000 + 10 * confirm.CELLS.index((self.block, self.effect))
        for j in range(standards.REPLICATES):
            yield "stock" if self.arm in FIT else self.arm, start + j


def targets(source):
    maps = {
        (case.block, case.effect, case.target): w
        for case, _, _, w in positive_game.estimates(source)
        if case.target in positive_game.GRADED
    }
    goals = standards.standards(source)
    for b, e in confirm.CELLS:
        maps[b, e, "exact"] = goals[e]
    return maps


def design(source, arms, shard=None):
    level = equalize.locked(source)
    maps = targets(source)
    cells = confirm.CELLS if shard is None else [confirm.CELLS[shard]]
    for (b, e), arm, t in product(cells, arms, TARGETS):
        w = maps[b, e, t]
        examples = ()
        if w is not None:
            key = archive.digest(w.astype("<f8").tobytes())
            recipe = charts.SHA256 if arm == "original" else f"{arm}/{level}"
            examples = tuple((i, recipe, key) for i in range(COUNT))
        yield Case(b, e, arm, t, examples), w


def training(source, shard):
    level = equalize.locked(source)
    for case, w in design(source, FIT, shard):
        pair = None
        if w is not None:
            x = charts.fields() if case.arm == "original" else equalize.fields(w, level)
            pair = x, x @ w
        yield case, pair


def predicted(source):
    level = equalize.locked(source)
    silver = standards.standards(source)["silver"]
    fitted = [
        np.array(r["weight"])
        for r in archive.read(source / equalize.PILOT)
        if r["strength"] == level
    ]
    for case, w in design(source, CHEAP):
        for j, (learner, seed) in enumerate(case.attempts()):
            estimate = w
            if w is not None and case.arm == "transfer":
                estimate = transfer(fitted[j], silver, w)
            yield case, learner, seed, estimate


def forecast(out, source):
    with (out / FORECAST).open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(decoder.COLUMNS)
        for case, learner, seed, w in predicted(source):
            coef = w.ravel() if w is not None else [""] * len(decoder.WEIGHT)
            writer.writerow([*case.head(learner, seed), *coef])


def cases(source, arms):
    return (c for c, _ in design(source, arms))


def check(source):
    rows = decoder.validated([source / FORECAST], cases(source, CHEAP))
    for a, b in zip(rows, predicted(source), strict=True):
        require(a[:3] == b[:3] and np.array_equal(a[-1], b[-1]), "changed prediction")
    return rows


def table(source):
    rows = decoder.validated([source / FITS], cases(source, FIT))
    return rows + check(source)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("forecast", "fit", "combine"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(len(confirm.CELLS)))
    p.add_argument("--parts", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "forecast":
        forecast(args.out, args.source)
    elif args.stage == "combine":
        paths = [
            (args.parts or args.out) / f"chroma-{i}.csv"
            for i in range(len(confirm.CELLS))
        ]
        charts.combine_games(args.out / FITS, paths, cases(args.source, FIT))
    elif args.shard is not None:
        check(args.source)
        charts.fit_games(
            args.out / f"chroma-{args.shard}.csv",
            args.source,
            training(args.source, args.shard),
        )
    else:
        p.error("fit needs --shard")
