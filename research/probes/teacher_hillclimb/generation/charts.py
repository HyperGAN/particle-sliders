"""Teach one observed RGB map on exactly the purchased fields or on fixed charts."""

import argparse
import csv
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from .. import archive
from ..archive import require
from ..policy import COUNT
from . import color, confirm, decoder, render, simulate, standards

BASIS = ("photo", "chart")
TARGETS = ("exact", "mean", "mean_neutral")
TRIALS = tuple(f"{x}_{t}" for x, t in product(BASIS, TARGETS))
PARAMETERS = "charts-parameters.csv"
SHA256 = "5c9f450f4045e08bf440d85af519350eeb82cd859361cbdd4d92333842cb2e90"


def fields():
    """Balance every binary combination in every image with the positions shuffled."""
    bits = np.array(list(product((0.0, 1.0), repeat=4)))
    tiles = np.repeat((3 * bits[:, 3:] + bits[:, :3]) / 4, 256, axis=0)
    rgb = np.stack(
        [np.random.default_rng([910000, i]).permutation(tiles) for i in range(COUNT)]
    )
    x = color.inputs(rgb)
    require(
        archive.digest(rgb.astype("<f8").tobytes()) == SHA256
        and np.all(np.linalg.matrix_rank(x) == 4),
        "different chart",
    )
    return x


class Case(confirm.Case):
    def attempts(self):
        yield from (item for item in super().attempts() if item[0] == "stock")


def design(groups, shard=None):
    for b, e in confirm.CELLS if shard is None else [confirm.CELLS[shard]]:
        selected = tuple(groups[b, e]["full"])
        clean = (
            selected
            if len(selected) == COUNT
            else tuple((j, None) for j in confirm.indices(b)[:COUNT])
        )
        for target in TRIALS:
            pairs = clean if target.endswith("_exact") else selected
            yield Case(b, e, "common", target, pairs)


def previous(source):
    """The published full-price mean and its neutral control, including their ridge maps."""
    return [
        (replace(c, arm=("ridge" if k == "fast" else "original")), k, seed, w)
        for c, k, seed, w in confirm.table(source)
        if c.arm == "visual_agreement" and c.target in TARGETS[1:]
    ]


def transfers(source):
    return {
        (case.block, case.effect, case.target): (case.choices, w)
        for case, k, _, w in previous(source)
        if k == "fast"
    }


def tensors(cache, case, maps, goal=None):
    require(case.complete and case.target in TRIALS, "unavailable chart task")
    basis, t = case.target.split("_", 1)
    if t == "exact":
        require(goal is not None, "missing clean control")
        w = goal
    else:
        require(goal is None, "reference leaked into a transfer")
        choices, w = maps[case.block, case.effect, t]
        require(choices == case.choices and w is not None, "different teachers")
    x = (
        fields()
        if basis == "chart"
        else color.inputs(
            color.area_fields(cache, [(i, "off", 0) for i, _ in case.choices])
        )
    )
    return x, x @ w


def training(source, cache, shard):
    groups = confirm.choices(source)
    maps = transfers(source)
    goals = standards.standards(source)
    require(
        render.verify_cache(cache, confirm.jobs())
        == archive.read(source / confirm.INPUTS[0]),
        "different print images",
    )
    checked = set()
    for case in design(groups, shard):
        pair = None
        if case.complete:
            t = case.target.split("_", 1)[1]
            if t != "exact" and t not in checked:
                # Independently reconstruct W without access to any evaluation scene.
                direct = replace(case, target=t, arm="visual_agreement")
                fit = color.linear(*confirm.tensors(cache, direct))
                saved = maps[case.block, case.effect, t][1]
                require(
                    np.allclose(fit, saved, rtol=1e-10, atol=1e-10),
                    "different observed map",
                )
                checked.add(t)
            pair = tensors(
                cache, case, maps, goals[case.effect] if t == "exact" else None
            )
        yield case, pair


def fit(out, source, cache, shard):
    fit_games(out / f"charts-{shard}.csv", source, training(source, cache, shard))


def fit_games(path, source, examples):
    from ..field import fit as game

    config = standards.locked(source)["config"]
    require(config == {"steps": 192, "lr": 0.005}, "different print budget")
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(decoder.COLUMNS)
        for case, pair in examples:
            require(case.complete == (pair is not None), "wrong chart availability")
            for learner, seed in case.attempts():
                require(learner == "stock", "expected a paired game seed")
                values = [""] * len(decoder.WEIGHT)
                if pair is not None:
                    w = game(*pair, width=4, seed=seed, release="0.20.0", **config)
                    require(
                        w.shape == (4, 3) and np.isfinite(w).all(),
                        "invalid chart filter",
                    )
                    values = w.ravel()
                writer.writerow([*case.head(learner, seed), *values])
                file.flush()


def table(source):
    data = decoder.validated([source / PARAMETERS], design(confirm.choices(source)))
    return [*data, *previous(source)]


def combine(out, source, parts):
    paths = [parts / f"charts-{i}.csv" for i in range(len(confirm.CELLS))]
    combine_games(out / PARAMETERS, paths, design(confirm.choices(source)))


def combine_games(path, parts, cases):
    rows = decoder.validated(parts, cases)
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(decoder.COLUMNS)
        for case, learner, seed, w in rows:
            values = w.ravel() if case.complete else [""] * len(decoder.WEIGHT)
            writer.writerow([*case.head(learner, seed), *values])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "combine"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(len(confirm.CELLS)))
    p.add_argument("--cache", type=Path)
    p.add_argument("--parts", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "fit" and args.shard is not None and args.cache:
        fit(args.out, args.source, args.cache, args.shard)
    elif args.stage == "combine" and args.parts:
        combine(args.out, args.source, args.parts)
    else:
        p.error("fit requires --cache and --shard. combine requires --parts")
