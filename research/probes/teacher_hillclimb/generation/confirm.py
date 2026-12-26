"""Freeze new two-description print collections and export paired RGB fits."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from . import (
    agreement,
    color,
    decoder,
    discount,
    marginal,
    menu,
    palette,
    prints,
    render,
    simulate,
    standards,
)

BLOCKS = ("set1", "set2", "set3", "set4")
CELLS = tuple(product(BLOCKS, marginal.TINTS))
TARGETS = ("exact", "palette", "rotate", "mean", "mean_neutral", "shared")
INPUTS = ("confirm-source.json", "confirm-measures.csv", "confirm-products.json")


def indices(block):
    start = 32 * BLOCKS.index(block)
    return render.FOLDS["confirmation"][start : start + 32]


def jobs(block=None):
    scenes = indices(block) if block else render.FOLDS["confirmation"]
    for item in render.requests("confirmation", ("off", *marginal.TINTS)):
        if item[0] in scenes:
            yield item


def extract(out, cache):
    manifest = render.verify_cache(cache, jobs())
    book, rows = {}, []
    for i, e, k in jobs():
        rgb = render.load(cache, i, e, k)
        image = palette.describe(palette.display(rgb))
        if e == "off":
            neutral = image
            x = prints.features(prints.area(rgb))
            book[str(i)] = {"gram": (x.T @ x).tolist(), "cross": {}}
        else:
            values = palette.measure(neutral, image, e)
            rows.append(dict(zip(palette.HEAD, [i, e, k, *values], strict=True)))
            diff = prints.area(rgb) - x[:, :3]
            book[str(i)]["cross"][f"{e}-{k}"] = (x.T @ diff).tolist()
    study.dump(out / INPUTS[0], manifest)
    palette.save(out / INPUTS[1], rows)
    study.dump(out / INPUTS[2], book)


def pick(block, effect, rows, book):
    """Recreate the visual_agreement mask. Other actions have no observations."""
    scenes = indices(block)
    data = {(r["scene"], r["action"]): r for r in rows if r["effect"] == effect}
    packed = []
    for i in scenes:
        blank = dict(
            data[i, prints.DESCRIPTIONS[0]],
            valid=0,
            on=0.0,
            quality=0.0,
            matched=0.0,
            on_grade=-1,
        )
        packed.extend(
            data.get((i, k), dict(blank, action=k)) for k in range(menu.ACTIONS)
        )
    table = palette.panel(packed, scenes, effect)
    paid = np.zeros_like(table.valid)
    paid[:, prints.DESCRIPTIONS] = True
    gram = np.array([book[str(i)]["gram"] for i in scenes])
    cross = np.array(
        [
            book[str(scenes[r])]["cross"][f"{effect}-{k}"]
            for r, k in zip(*np.nonzero(paid & table.valid), strict=True)
        ]
    )
    pairs = agreement.paid(table, paid, gram, cross, study.locked()[1])
    ids = pairs.pick(agreement.ranks()[1])
    valid = paid & table.valid
    count = int(valid.any(1).sum())
    require(
        len(set(ids // menu.ACTIONS)) == len(ids) == min(COUNT, count)
        and valid.ravel()[ids].all(),
        "invalid teacher selection",
    )
    return {
        "renders": len(scenes) + int(paid.sum()),
        "valid_pairs": int(valid.sum()),
        "valid_scenes": count,
        "selected": len(ids),
        "pairs": [[scenes[j // menu.ACTIONS], j % menu.ACTIONS] for j in ids.tolist()],
    }


def decisions(source):
    rows = palette.read(source / INPUTS[1])
    book = archive.read(source / INPUTS[2])
    require(
        archive.read(source / INPUTS[0])["renders"] == 640
        and [(r["scene"], r["effect"], r["action"]) for r in rows]
        == [j for j in jobs() if j[1] != "off"],
        "incomplete confirmation schedule",
    )
    for r in rows:
        passed = (
            min(r["off_grade"], r["on_grade"]) >= 0
            and r["off"] <= 0.35
            and r["on"] > r["off"]
            and min(r["matched"], r["quality"]) >= 0.5
        )
        require(r["valid"] == passed, "different admission gate")
    winner = discount.locked()
    cells = {}
    for b, e in CELLS:
        original = pick(b, e, rows, book)
        pruned = discount.pick(indices(b), e, rows, book, "full")
        capped = discount.pick(indices(b), e, rows, book, winner)
        require(
            original["pairs"] == pruned["pairs"]
            and pruned["renders"] == 96 - 2 * pruned["rejected"]
            and capped["renders"] <= 74
            and all(item in pruned["bought"] for item in capped["bought"]),
            "full choices changed or cap exceeded",
        )
        cells[f"{b}/{e}"] = dict(original, pruned=pruned, capped=capped)
    return {
        "discount": winner,
        "inputs": {
            name: archive.digest((source / name).read_bytes()) for name in INPUTS
        },
        "cells": cells,
    }


def choices(source):
    locked = archive.read(source / "confirm-choices.json")
    require(locked == decisions(source), "changed confirmation choices")
    groups = {}
    for b, e in CELLS:
        cell = locked["cells"][f"{b}/{e}"]
        groups[b, e] = {
            key: [tuple(pair) for pair in row["pairs"]]
            for key, row in (("full", cell), ("capped", cell["capped"]))
        }
    return groups


class Case(decoder.Case):
    @property
    def inspect(self):
        return True

    def attempts(self):
        start = (
            890000
            + 1000 * BLOCKS.index(self.block)
            + 10 * marginal.TINTS.index(self.effect)
        )
        yield "fast", None
        for j in range(standards.REPLICATES):
            yield "stock", start + j


def design(groups, shard=None):
    for b, e in CELLS if shard is None else [CELLS[shard]]:
        clean = tuple((i, None) for i in indices(b)[:COUNT])
        yield Case(b, e, "clean", "exact", clean)
        for t in TARGETS[1:]:
            yield Case(b, e, "visual_agreement", t, tuple(groups[b, e]["full"]))
        for t in discount.TARGETS:
            yield Case(b, e, "capped", t, tuple(groups[b, e]["capped"]))


def tensors(cache, case, goal=None):
    if case.target not in ("mean", "mean_neutral"):
        return decoder.tensors(cache, case, goal)
    require(case.complete and goal is None, "need 16 pairs without a reference")
    off = color.area_fields(cache, [(i, "off", 0) for i, _ in case.choices])
    donors = (
        off
        if case.target == "mean_neutral"
        else color.area_fields(cache, [(i, case.effect, k) for i, k in case.choices])
    )
    return color.inputs(off), marginal.average(off, donors)


def fit(out, source, cache, shard):
    from ..field import fit as game

    groups = choices(source)
    require(
        render.verify_cache(cache, jobs()) == archive.read(source / INPUTS[0]),
        "different confirmation images",
    )
    config = standards.locked(source)["config"]
    require(config == {"steps": 192, "lr": 0.005}, "changed game settings")
    goals = standards.standards(source)
    with (out / f"confirm-{shard}.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(decoder.COLUMNS)
        for case in design(groups, shard):
            if case.complete:
                x, y = tensors(
                    cache, case, goals[case.effect] if case.target == "exact" else None
                )
            for learner, seed in case.attempts():
                values = [""] * len(decoder.WEIGHT)
                if case.complete:
                    w = (
                        color.linear(x, y)
                        if learner == "fast"
                        else game(x, y, width=4, seed=seed, release="0.20.0", **config)
                    )
                    require(
                        w.shape == (4, 3) and np.isfinite(w).all(),
                        "invalid coefficients",
                    )
                    values = w.ravel()
                writer.writerow([*case.head(learner, seed), *values])
                file.flush()


def table(source, parts=None):
    paths = (
        [source / "confirm-parameters.csv"]
        if parts is None
        else [parts / f"confirm-{i}.csv" for i in range(len(CELLS))]
    )
    return decoder.validated(paths, design(choices(source)))


def combine(out, source, parts):
    rows = table(source, parts)
    with (out / "confirm-parameters.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(decoder.COLUMNS)
        for case, learner, seed, w in rows:
            values = w.ravel() if case.complete else [""] * len(decoder.WEIGHT)
            writer.writerow([*case.head(learner, seed), *values])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "select", "fit", "combine"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    parser.add_argument("--shard", type=int, choices=range(len(CELLS)))
    parser.add_argument("--parts", type=Path)
    args = parser.parse_args(argv)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "extract" and args.cache:
        extract(args.out, args.cache)
    elif args.stage == "select":
        study.dump(args.out / "confirm-choices.json", decisions(args.source))
    elif args.stage == "fit" and args.cache and args.shard is not None:
        fit(args.out, args.source, args.cache, args.shard)
    elif args.stage == "combine" and args.parts:
        combine(args.out, args.source, args.parts)
    else:
        parser.error(
            "provide --cache for extract or fit, --shard for fit, and --parts for combine"
        )


if __name__ == "__main__":
    main()
