"""A blinded, eight-scene visual check on finished decoder edits at raw strength."""

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import color, decoder, palette, prints, render, simulate, votes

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


def trials(source):
    """Retain fixed first-seed trials, including the ones without a completed fit."""
    table = decoder.table(source)
    for i, (case, learner, seed, w) in enumerate(table):
        if learner != "stock" or seed % 10 != 0:
            continue
        if (
            case.arm == "clean"
            or case.arm in ("agreement", "middle")
            or (case.arm in decoder.COMMON and case.target in decoder.ESTIMATES)
            or (case.arm in decoder.CONTROLS and case.target in ("direct", "palette"))
        ):
            yield i, case, w
    for j, (b, e) in enumerate(votes.CELLS):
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


def prepare(out, source, cache):
    require(
        render.verify_cache(cache, render.requests("test", ("off",)))
        == archive.read(source / "color-test.json")["source"],
        "different evaluation images",
    )
    lookup = {}
    with (out / "color-inspect.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(HEAD)
        for j, case, w in trials(source):
            for i in SCENES:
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

    study.dump(out / "color-inspect.json", inspection(source, out))


def inspection(source, out):
    """Bind all trial numbers, including missing and deduplicated displays."""
    return {
        "parameters": archive.digest((source / "color-parameters.csv").read_bytes()),
        "inputs": archive.digest((source / "color-test.json").read_bytes()),
        "mapping": archive.digest((out / "color-inspect.csv").read_bytes()),
    }


def receipt(source, out):
    return {
        "inspection": archive.digest((source / "color-inspect.json").read_bytes()),
        "votes": archive.digest((out / "color-votes.csv").read_bytes()),
    }


def seal(source, out):
    study.dump(out / "color-votes.json", receipt(source, out))


def groups(source):
    require(
        inspection(source, source) == archive.read(source / "color-inspect.json"),
        "stale inspection",
    )
    lookup = {}
    sets = defaultdict(list)
    rows = votes.records(source / "color-inspect.csv", HEAD)
    items = ((j, c, w, i) for j, c, w in trials(source) for i in SCENES)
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


def evaluate(source):
    assigned = groups(source)
    require(
        receipt(source, source) == archive.read(source / "color-votes.json"),
        "stale votes",
    )
    union = {item for values in assigned.values() for item in values}
    received = votes.readings(source / "color-votes.csv", union)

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
                "slots": len(SCENES) * len(cells),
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
        "overall": report(votes.CELLS),
        "styles": {e: report([(b, e) for b in prints.BLOCKS]) for e in palette.PRINTS},
        "cells": {f"{b}/{e}": report([(b, e)]) for b, e in votes.CELLS},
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
