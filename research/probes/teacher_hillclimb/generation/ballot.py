"""Build local, shuffled image packs, then validate votes and strip free text."""

import argparse
import csv
import hashlib
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from .. import archive
from ..archive import require
from . import (
    color,
    ink,
    iris,
    output_votes,
    portrait,
    print_review,
    prints,
    readout,
    render,
    simulate,
    votes,
)

DECODER_VOTES = (
    "color-votes",
    "confirm-votes",
    "charts-votes",
    "positive-votes",
    "distill-votes",
    "subjects-votes",
)
KINDS = (
    "print-votes",
    "review-reader",
    "review-votes",
    "ink-reader",
    "ink-votes",
    *DECODER_VOTES,
    "iris-reader",
    "iris-votes",
    "moonprint-votes",
    "donors-anima-votes",
    "donors-heldout-votes",
    "transfer-votes",
)
FORM = ("id", "off", "on", "match", "intact", "reason")
ROLES = ("off", "on")


def design_for(kind):
    if kind == "subjects-votes":
        from .subjects import DESIGN

        return DESIGN
    if kind == "distill-votes":
        from .distill_readout import DESIGN

        return DESIGN
    if kind == "positive-votes":
        from .positive_readout import DESIGN

        return DESIGN
    if kind == "charts-votes":
        from .chart_readout import DESIGN

        return DESIGN
    if kind == "confirm-votes":
        from .confirm_readout import DESIGN

        return DESIGN
    return readout.ORIGINAL


def material(source, cache, kind):
    """Only the coordinator receives the identities and exact private render cache."""
    if kind == "transfer-votes":
        from . import transfer_readout

        yield from transfer_readout.displays(source, cache)
        return
    if kind.startswith("donors-"):
        from . import donor_check

        yield from donor_check.displays(source, cache, kind.split("-")[1])
        return
    if kind == "moonprint-votes":
        from . import moonprint_readout

        yield from moonprint_readout.displays(source, cache)
        return
    if kind in DECODER_VOTES:
        design = design_for(kind)
        groups = output_votes.groups(source, design)
        weights = {j: w for j, _, w in output_votes.trials(source, design)}
        checks = {
            (int(r[1]), r[3], int(r[6])): r[7]
            for r in votes.records(
                source / f"{design.name}-inspect.csv", output_votes.HEAD
            )
            if r[6]
        }
        for i, e, j in sorted({q for cases in groups.values() for q in cases}):
            pair = output_votes.display(cache, i, weights[j])
            require(
                output_votes.identity(*pair) == checks[i, e, j], "different edited pair"
            )
            yield (i, e, j), pair
        return
    if kind == "print-votes":
        prints.verify(source)
        groups = votes.choices(source)
        items = {(i, e, k) for (_, e, _), rows in groups.items() for i, k in rows}
        jobs = [job for b in prints.BLOCKS for job in prints.jobs(b)]
        signature = "print-source.json"
    elif kind.startswith("review-"):
        pools = print_review.panels(source)
        if kind == "review-votes":
            print_review.verified(pools, source)
        items = print_review.union(pools, valid=kind == "review-reader")
        jobs = [job for b in prints.BLOCKS for job in prints.jobs(b)]
        signature = "print-source.json"
    elif kind.startswith("iris-"):
        jobs = iris.jobs()
        items = {k for k in jobs if k[1] != "off"}
        signature = "iris-source.json"
        if kind == "iris-votes":
            iris.verified(source)
    else:
        items = {job for b in prints.BLOCKS for job in ink.jobs(b)}
        jobs = [
            (i, "off", 0) for b in prints.BLOCKS for i in prints.indices(b)
        ] + sorted(items)
        signature = "ink-source.json"
    if kind not in ("ink-reader", "iris-reader"):
        require(
            render.verify_cache(cache, jobs) == archive.read(source / signature),
            "different private inputs",
        )
    else:
        render.verify_cache(cache, jobs)
    for i, e, k in sorted(items):
        pair = (render.load(cache, i), render.load(cache, i, e, k))
        yield (i, e, k), tuple(color.codes(x).astype(np.uint8) for x in pair)


def shuffled(items, kind, reader):
    def order(key):
        i, e, k = key
        prefix = f"ballot-20261226/{kind}/{reader}/{e}/{i}/{k}"
        return hashlib.sha256(prefix.encode()).digest()

    return {f"case-{j:03}": key for j, key in enumerate(sorted(items, key=order), 1)}


def unpack(folder, mapping, reader):
    rows = {}
    with (folder / "ratings.csv").open(newline="", encoding="utf-8-sig") as file:
        stream = csv.reader(file, strict=True)
        require(next(stream, []) == list(FORM), "wrong ballot header")
        for row in stream:
            require(
                len(row) == len(FORM) and row[0] in mapping and row[-1].strip(),
                "invalid ballot row",
            )
            key = mapping[row[0]]
            require(key not in rows, "duplicate vote")
            values = list(map(int, row[1:5]))
            require(
                all(
                    -1 <= x <= maximum
                    for x, maximum in zip(values, (2, 2, 1, 1), strict=True)
                ),
                "invalid grade",
            )
            rows[key] = [*key, reader, *values]
    require(set(rows) == set(mapping.values()), "missing votes")
    return list(rows.values())


def run(source, cache, private, kind, out=None):
    """Passing out collects grades. Otherwise only the private images are written."""
    readers = ("d",) if kind.endswith("-reader") else votes.READERS
    images = dict(material(source, cache, kind))
    encoded = {}
    rows = []
    styles = {
        "ink": ("ink",),
        "iris": portrait.PANELS,
        "moonprint": ("cyan",),
        "donors": ("cyan",),
        "transfer": ("cyan",),
    }
    for style in styles.get(kind.split("-")[0], design_for(kind).styles):
        keys = [q for q in images if q[1] == style]
        for reader in readers:
            folder = private / f"{style}-{reader}"
            mapping = shuffled(keys, kind, reader)
            if out is None:
                folder.mkdir(mode=0o700, parents=True, exist_ok=False)
            for name, key in mapping.items():
                for role, pixels in zip(ROLES, images[key], strict=True):
                    path = folder / f"{name}-{role}.png"
                    if out is None:
                        # Neutrals repeat across methods and readers. Encode once,
                        # then keep independent files in the shuffled directories.
                        pixels = np.ascontiguousarray(pixels)
                        key_id = (
                            pixels.shape,
                            pixels.dtype,
                            hashlib.sha256(pixels).digest(),
                        )
                        if key_id in encoded:
                            shutil.copyfile(encoded[key_id], path)
                        else:
                            Image.fromarray(pixels).save(path)
                            encoded[key_id] = path
                    else:
                        with Image.open(path) as img:
                            require(
                                img.mode == "RGB" and np.array_equal(img, pixels),
                                "different ballot image",
                            )
            if out is not None:
                rows.extend(unpack(folder, mapping, reader))
    if out is not None:
        out.mkdir(exist_ok=True, parents=True)
        with (out / f"{kind}.csv").open("w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(votes.HEAD)
            writer.writerows(sorted(rows))
        if kind in DECODER_VOTES:
            output_votes.seal(source, out, design_for(kind))
        if kind == "moonprint-votes":
            from . import moonprint_readout

            moonprint_readout.seal(source, out)
        if kind.startswith("donors-") or kind == "transfer-votes":
            from . import donor_check

            donor_check.study.dump(
                out / (kind + ".json"), donor_check.receipt(source, out, kind)
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("private", type=Path, help="Directory outside the repository")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    parser.add_argument(
        "--collect",
        type=Path,
        help="Validate and export anonymous numeric votes to this directory",
    )
    args = parser.parse_args()
    run(args.source, args.cache, args.private, args.kind, args.collect)
