"""A blinded, eight-scene visual check on finished decoder edits at raw strength."""

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import color, decoder, readout, render, simulate, votes

SCENES = render.FOLDS["test"][:8]
HEAD = (
    "index",
    "scene",
    "block",
    "effect",
    "arm",
    "target",
    "representative",
    "pixels_sha256",
)


def trials(source, design=readout.ORIGINAL):
    """Retain fixed first-seed trials, including the ones without a completed fit."""
    table = design.table(source)
    for i, (case, learner, seed, w) in enumerate(table):
        if learner != "stock" or seed % 10 != 0:
            continue
        if case.inspect:
            yield i, case, w
    for j, (b, e) in enumerate(design.cells):
        yield (
            len(table) + j,
            decoder.Case(b, e, "identity", "zero", ()),
            np.zeros((4, 3)),
        )


def identity(negative, positive):
    return hashlib.sha256(negative.tobytes() + positive.tobytes()).hexdigest()


def display(cache, scene, w):
    base = render.load(cache, scene)
    return (
        color.codes(base).astype(np.uint8),
        color.codes(color.edit(base, w)).astype(np.uint8),
    )


def prepare(out, source, cache, design=readout.ORIGINAL):
    require(
        render.verify_cache(cache, render.requests(design.fold, ("off",)))
        == archive.read(source / f"{design.name}-test.json")["source"],
        "different evaluation images",
    )
    lookup = {}
    with (out / f"{design.name}-inspect.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(HEAD)
        for j, case, w in trials(source, design):
            for i in design.scenes:
                target = digest = ""
                if w is not None:
                    digest = identity(*display(cache, i, w))
                    target = lookup.setdefault((i, case.effect, digest), j)
                writer.writerow(
                    [
                        j,
                        i,
                        case.block,
                        case.effect,
                        case.arm,
                        case.target,
                        target,
                        digest,
                    ]
                )

    study.dump(out / f"{design.name}-inspect.json", inspection(source, out, design))


def inspection(source, out, design=readout.ORIGINAL):
    """Bind all trial numbers, including missing and deduplicated displays."""
    return {
        "parameters": archive.digest(
            (source / f"{design.name}-parameters.csv").read_bytes()
        ),
        "inputs": archive.digest((source / f"{design.name}-test.json").read_bytes()),
        "mapping": archive.digest((out / f"{design.name}-inspect.csv").read_bytes()),
    }


def receipt(source, out, design=readout.ORIGINAL):
    return {
        "inspection": archive.digest(
            (source / f"{design.name}-inspect.json").read_bytes()
        ),
        "votes": archive.digest((out / f"{design.name}-votes.csv").read_bytes()),
    }


def seal(source, out, design=readout.ORIGINAL):
    study.dump(out / f"{design.name}-votes.json", receipt(source, out, design))


def groups(source, design=readout.ORIGINAL):
    require(
        inspection(source, source, design)
        == archive.read(source / f"{design.name}-inspect.json"),
        "stale inspection",
    )
    lookup = {}
    sets = defaultdict(list)
    rows = votes.records(source / f"{design.name}-inspect.csv", HEAD)
    items = ((j, c, w, i) for j, c, w in trials(source, design) for i in design.scenes)
    for (j, c, w, i), r in zip(items, rows, strict=True):
        require(
            r[:6] == [str(j), str(i), c.block, c.effect, c.arm, c.target],
            "wrong output trial",
        )
        link, digest = r[-2:]
        group = sets[c.block, c.effect, c.arm, c.target]
        if w is None:
            require(not link and not digest, "missing fit produced an image")
            continue
        require(
            len(digest) == 64 and len(bytes.fromhex(digest)) == 32, "invalid digest"
        )
        representative = lookup.setdefault((i, c.effect, digest), j)
        require(int(link) == representative, "a displayed pair must be judged once")
        group.append((i, c.effect, representative))
    return sets


def evaluate(source, design=readout.ORIGINAL):
    assigned = groups(source, design)
    require(
        receipt(source, source, design)
        == archive.read(source / f"{design.name}-votes.json"),
        "stale votes",
    )
    union = {item for values in assigned.values() for item in values}
    received = votes.readings(source / f"{design.name}-votes.csv", union)

    def report(cells):
        by_arm = defaultdict(list)
        for (b, e, a, t), items in assigned.items():
            if (b, e) in cells:
                by_arm[a + "/" + t].extend(items)
        result = {}
        for k, items in by_arm.items():
            counts = [
                {
                    metric: sum(v[metric] for v in received[q].values())
                    for metric in ("visible", "match", "intact", "useful", "unknown")
                }
                for q in items
            ]
            result[k] = {
                "slots": len(design.scenes) * len(cells),
                "judged": len(items),
                **{
                    f: sum(r[f] >= 2 for r in counts)
                    for f in ("useful", "visible", "match", "intact")
                },
                "unknowns": sum(r["unknown"] for r in counts),
                "unanimous": sum(r["useful"] == 3 for r in counts),
                "individual": {
                    name: sum(received[item][name]["useful"] for item in items)
                    for name in votes.READERS
                },
            }
        return result

    return {
        "unique_pairs": len(union),
        "overall": report(design.cells),
        "styles": {
            e: report([c for c in design.cells if c[1] == e]) for e in design.styles
        },
        "cells": {f"{b}/{e}": report([(b, e)]) for b, e in design.cells},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "evaluate"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "evaluate":
        study.dump(args.out / "color-audit.json", evaluate(args.source))
    else:
        if not args.cache:
            parser.error("provide --cache")
        prepare(args.out, args.source, args.cache)
