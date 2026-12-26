"""Train one final-decoder color change for each frozen set of teacher pairs."""

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import archive
from ..archive import require
from ..policy import COUNT
from . import color, palette, prints, render, simulate, standards, votes

CONTROLS = ("balanced", "agreement", "visual_agreement")
COMMON = ("agreement", "minimum", "middle")
SHARED = ("shared", "shared_neutral")
ESTIMATES = (*SHARED, "consensus", "consensus_neutral")
WEIGHT = [f"{channel}_to_{out}" for channel in ("r", "g", "b", "bias") for out in "rgb"]
HEAD = ["block", "effect", "arm", "target", "learner", "seed", "teachers", "selection"]
COLUMNS = HEAD + WEIGHT


@dataclass(frozen=True)
class Case:
    block: str
    effect: str
    arm: str
    target: str
    choices: tuple

    @property
    def complete(self):
        return len(self.choices) == COUNT

    @property
    def inspect(self):
        """Use the same first-seed cases in the visual and convolution checks."""
        return self.arm in ("clean", *COMMON) or (
            self.arm in CONTROLS and self.target in ("direct", "palette")
        )

    @property
    def selection(self):
        raw = json.dumps([self.block, self.effect, self.choices], separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()

    def attempts(self):
        block = prints.BLOCKS.index(self.block)
        style = palette.PRINTS.index(self.effect)
        start = 720000 + 1000 * block + 10 * style
        yield "fast", None
        for j in range(standards.REPLICATES):
            yield "stock", start + j

    def head(self, learner, seed):
        return [
            self.block,
            self.effect,
            self.arm,
            self.target,
            learner,
            "" if seed is None else str(seed),
            str(len(self.choices)),
            self.selection,
        ]


def design(groups, shard=None):
    for i, (b, e) in enumerate(votes.CELLS):
        if shard is not None and i != shard:
            continue
        yield Case(
            b, e, "clean", "exact", tuple((j, None) for j in prints.indices(b)[:COUNT])
        )
        for arm in prints.ARMS:
            pairs = tuple(groups[b, e, arm])
            for kind in ("direct", "palette"):
                yield Case(b, e, arm, kind, pairs)
            if arm in CONTROLS:
                for kind in ("neutral", "rotate"):
                    yield Case(b, e, arm, kind, pairs)
            if arm in COMMON:
                for kind in ESTIMATES:
                    yield Case(b, e, arm, kind, pairs)


def tensors(cache, case, goal=None):
    """Only the exact control receives its prescribed response."""
    require(case.complete, "underfilled collection")
    negatives = color.area_fields(cache, [(i, "off", 0) for i, _ in case.choices])
    x = color.inputs(negatives)
    if case.arm == "clean":
        require(goal is not None, "missing clean reference")
        return x, x @ goal
    require(goal is None, "reference leaked into observed targets")
    positives = (
        negatives
        if case.target in ("neutral", "shared_neutral", "consensus_neutral")
        else color.area_fields(cache, [(i, case.effect, k) for i, k in case.choices])
    )
    return x, color.targets(negatives, positives, case.target)


def fit(out, source, cache, shard):
    prints.verify(source)
    cases = design(votes.choices(source), shard)
    train(out / f"decoder-{shard}.csv", cases, source, cache)


def train(path, cases, source, cache):
    from ..field import fit as game

    config = standards.locked(source)["config"]
    goals = standards.standards(source)
    jobs = [job for b in prints.BLOCKS for job in prints.jobs(b)]
    require(
        render.verify_cache(cache, jobs) == archive.read(source / "print-source.json"),
        "different training images",
    )
    # A restored collection repeats the same ordered pairs and seed.
    trained = {}
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(COLUMNS)
        for case in cases:
            if case.complete:
                x, y = tensors(
                    cache, case, goals[case.effect] if case.arm == "clean" else None
                )
            for learner, seed in case.attempts():
                values = [""] * len(WEIGHT)
                key = (case.selection, case.target, learner, seed)
                if key in trained:
                    values = trained[key]
                elif case.complete:
                    w = (
                        color.linear(x, y)
                        if learner == "fast"
                        else game(x, y, width=4, seed=seed, **config)
                    )
                    require(
                        w.shape == (4, 3) and np.isfinite(w).all(),
                        "invalid decoder coefficients",
                    )
                    values = w.ravel().tolist()
                    trained[key] = values
                writer.writerow([*case.head(learner, seed), *values])
                file.flush()


def table(source, parts=None):
    paths = (
        [source / "color-parameters.csv"]
        if parts is None
        else [parts / f"decoder-{i}.csv" for i in range(len(votes.CELLS))]
    )
    return validated(paths, design(votes.choices(source)))


def validated(paths, cases):
    """Require the ordered, paired attempts for the specified teacher sets."""
    records = (row for path in paths for row in votes.records(path, COLUMNS))
    trials = (
        (case, learner, seed) for case in cases for learner, seed in case.attempts()
    )
    rows = []
    trained = {}
    for (case, learner, seed), row in zip(trials, records, strict=True):
        require(
            case.head(learner, seed) == row[: len(HEAD)],
            "wrong case, seed or teacher order",
        )
        values = row[len(HEAD) :]
        w = None
        if case.complete:
            w = np.asarray(values, dtype=float).reshape(4, 3)
            require(np.isfinite(w).all(), "invalid decoder coefficients")
            key = (case.selection, case.target, learner, seed)
            require(
                np.array_equal(trained.setdefault(key, w), w),
                "different fit on identical inputs",
            )
        else:
            require(not any(values), "unexpected fit on short collection")
        rows.append((case, learner, seed, w))
    return rows


def combine(out, source, parts):
    rows = table(source, parts)
    with (out / "color-parameters.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(COLUMNS)
        for case, learner, seed, w in rows:
            values = w.ravel() if case.complete else [""] * len(WEIGHT)
            writer.writerow([*case.head(learner, seed), *values])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "combine"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--parts", type=Path)
    parser.add_argument("--shard", type=int, choices=range(len(votes.CELLS)))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "combine":
        combine(args.out, args.source, args.parts or args.out)
    else:
        if args.shard is None or args.cache is None:
            parser.error("provide a shard index and a local image cache")
        fit(args.out, args.source, args.cache, args.shard)
