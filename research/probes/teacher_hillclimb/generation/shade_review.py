"""Blind comparison of each named print with a broad preset and a nearby request."""

import argparse
import csv
import io
from collections import Counter
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import output_votes, render, simulate, swatches, votes
from . import shade_trial as trial

SCENES = render.FOLDS["subjects"][:12]
OTHERS = ("preset", "crossed")
INDEX = ("effect", "other", "scene", "specific_rgb", "alternative_rgb")
OPTIONS = ("left", "right", "tie", "neither", "unreadable")
FORM = ("id", "request", "choice")


@dataclass(frozen=True)
class Panel:
    name: str
    alternatives: tuple
    scenes: range
    seed: int

    @property
    def index(self):
        return self.name + "-inspect.csv"

    @property
    def votes(self):
        return self.name + "-votes.csv"

    @property
    def report(self):
        return self.name + "-review.json"

    def weights(self, source):
        if self == SHADES:
            return trial.paid(source)
        require(self == SWATCHES, "unknown set of comparisons")
        return swatches.compare(source)


SHADES = Panel("shade", OTHERS, SCENES, 1960000)
SWATCHES = Panel(
    "swatch", ("all", "preset", "direct"), render.FOLDS["subjects"][12:24], 1980000
)
INSPECT, VOTES, REPORT = SHADES.index, SHADES.votes, SHADES.report


def targets(test=SHADES):
    return product(trial.NAMES, test.alternatives, test.scenes)


def write(path, header, rows):
    f = io.StringIO()
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    path.write_text(f.getvalue())


def index(source, cache, weights, test=SHADES):
    require(
        render.verify_cache(cache, render.requests("subjects", ("off",)))
        == archive.read(source / "subjects-test.json")["source"],
        "different comparison images",
    )
    for e, arm, i in targets(test):
        digests = []
        for name in ("specific", arm):
            w = weights[e, name, "stock"]
            digests.append(
                ""
                if w is None
                else output_votes.identity(*output_votes.display(cache, i, w))
            )
        yield e, arm, i, *digests


def cases(path, weights, test=SHADES):
    """Classify missing and pixel-identical comparisons before assigning readers."""
    seen = {}
    for key, row in zip(targets(test), votes.records(path, INDEX), strict=True):
        e, arm, i = key
        require(row[:3] == [e, arm, str(i)], "different comparison order")
        for name, digest in zip(("specific", arm), row[3:], strict=True):
            complete = weights[e, name, "stock"] is not None
            good = len(digest) == 64 and set(digest) <= set("0123456789abcdef")
            require(good if complete else not digest, "incorrect display receipt")
        a, b = row[3:]
        seen[key] = "missing" if not a or not b else ("identical" if a == b else "ask")
    return seen


def randomize(catalog, reader, test=SHADES):
    rng = np.random.default_rng(test.seed + votes.READERS.index(reader))
    keys = [k for k, v in catalog.items() if v == "ask"]
    ids = rng.permutation(len(keys))
    if test == SWATCHES:
        # Balance within every request and comparator. Preserve the original shade shuffle.
        sides = {}
        for e, arm in product(trial.NAMES, test.alternatives):
            group = [k for k in keys if k[:2] == (e, arm)]
            positions = rng.permutation(np.arange(len(group)) % 2)
            sides.update(zip(group, positions, strict=True))
        return [
            (str(j + 1).zfill(3), keys[k], int(sides[keys[k]]))
            for j, k in enumerate(ids)
        ]
    # Balance first positions globally, then randomize them within reader.
    positions = rng.permutation(np.arange(len(keys)) % 2)
    return [
        (str(j + 1).zfill(3), keys[k], int(positions[j])) for j, k in enumerate(ids)
    ]


def prepare(out, source, cache, test=SHADES):
    from PIL import Image

    weights = test.weights(source)
    write(out / test.index, INDEX, index(source, cache, weights, test))
    catalog = cases(out / test.index, weights, test)
    for reader in votes.READERS:
        folder = out / reader
        folder.mkdir(mode=0o700, exist_ok=False)
        rows = []
        for j, (e, arm, i), pos in randomize(catalog, reader, test):
            off, a = output_votes.display(cache, i, weights[e, "specific", "stock"])
            _, b = output_votes.display(cache, i, weights[e, arm, "stock"])
            first, second = (a, b) if pos == 0 else (b, a)
            joined = np.concatenate([off, first, second], axis=1)
            Image.fromarray(joined).save(folder / (j + ".png"))
            rows.append((j, render.SHADES[e], ""))
        write(folder / "ratings.csv", FORM, rows)


def ballots(path, catalog, reader, test=SHADES):
    for (j, (e, arm, i), pos), row in zip(
        randomize(catalog, reader, test), votes.records(path, FORM), strict=True
    ):
        require(
            row[:2] == [j, render.SHADES[e]] and row[2] in OPTIONS,
            "different or unfinished ballot",
        )
        yield [reader, j, e, arm, i, pos, row[2]]


FIELDS = ("reader", "id", "effect", "other", "scene", "position", "choice")


def collect(out, source, private, test=SHADES):
    catalog = cases(source / test.index, test.weights(source), test)
    require(
        (private / test.index).read_bytes() == (source / test.index).read_bytes(),
        "different rating pack",
    )
    rows = []
    for reader in votes.READERS:
        rows.extend(ballots(private / reader / "ratings.csv", catalog, reader, test))
    write(out / test.votes, FIELDS, rows)


def result(choices):
    counts = Counter(choices)
    if counts["specific"] >= 2:
        return "win"
    if counts["alternative"] >= 2:
        return "loss"
    return "tie"


def evaluate(source, test=SHADES):
    catalog = cases(source / test.index, test.weights(source), test)
    saved = iter(votes.records(source / test.votes, FIELDS))
    panel = {k: [] for k in catalog}
    sides = Counter()
    for reader in votes.READERS:
        for j, key, pos in randomize(catalog, reader, test):
            ballot = next(saved, [])
            require(
                ballot[:-1] == list(map(str, [reader, j, *key, pos]))
                and ballot[-1] in OPTIONS,
                "wrong or missing ballot",
            )
            v = ballot[-1]
            sides[v] += 1
            if v in ("left", "right"):
                v = "specific" if OPTIONS[pos] == v else "alternative"
            panel[key].append(v)
    require(next(saved, None) is None, "extra votes")
    summaries = {}
    for arm in test.alternatives:
        totals, details = Counter(), {}
        for e in trial.NAMES:
            counts, raw = Counter(), Counter()
            for i in test.scenes:
                key = e, arm, i
                state = catalog[key]
                raw.update(panel[key])
                require(
                    len(panel[key]) == (3 if state == "ask" else 0),
                    "incomplete ratings",
                )
                if state == "missing":
                    counts["missing"] += 1
                elif state == "identical":
                    counts["identical"] += 1
                    counts["tie"] += 1
                else:
                    counts[result(panel[key])] += 1
            require(
                sum(counts.values()) - counts["identical"] == len(test.scenes),
                "incorrect count",
            )
            totals.update(counts)
            details[e] = {"counts": dict(counts), "votes": dict(raw)}
        summaries[arm] = {"totals": dict(totals), "details": details}
        if test == SWATCHES and arm != "direct":
            margin = [
                d["counts"].get("win", 0) - d["counts"].get("loss", 0)
                for d in details.values()
            ]
            summaries[arm]["preferred"] = (
                totals["win"] > 48
                and sum(m > 0 for m in margin) >= 6
                and min(margin) >= -2
            )
    return {
        "preferences": summaries,
        "responses": dict(sides),
        "ballots": sum(sides.values()),
        "index": archive.digest((source / test.index).read_bytes()),
        "votes": archive.digest((source / test.votes).read_bytes()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "collect", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--cache", type=Path)
    p.add_argument("--private", type=Path)
    p.add_argument(
        "--swatches",
        action="store_true",
        help="review the independently authored ink and paper",
    )
    a = p.parse_args()
    test = SWATCHES if a.swatches else SHADES
    a.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    if a.stage == "prepare" and a.cache:
        prepare(a.out, a.source, a.cache, test)
    elif a.stage == "collect" and a.private:
        collect(a.out, a.source, a.private, test)
    elif a.stage == "evaluate":
        study.dump(a.out / test.report, evaluate(a.source, test))
    else:
        p.error("prepare needs --cache and collect needs --private")
