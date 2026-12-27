"""Blind comparison of each named print with a broad preset and a nearby request."""

import argparse
import csv
import io
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import output_votes, render, simulate, votes
from . import shade_trial as trial

SCENES = render.FOLDS["subjects"][:12]
OTHERS = ("preset", "crossed")
INDEX = ("effect", "other", "scene", "specific_rgb", "alternative_rgb")
OPTIONS = ("left", "right", "tie", "neither", "unreadable")
FORM = ("id", "request", "choice")
INSPECT = "shade-inspect.csv"
VOTES = "shade-votes.csv"
REPORT = "shade-review.json"


def targets():
    return product(trial.NAMES, OTHERS, SCENES)


def write(path, header, rows):
    f = io.StringIO()
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    path.write_text(f.getvalue())


def index(source, cache, weights):
    require(
        render.verify_cache(cache, render.requests("subjects", ("off",)))
        == archive.read(source / "subjects-test.json")["source"],
        "different comparison images",
    )
    for e, arm, i in targets():
        digests = []
        for name in ("specific", arm):
            w = weights[e, name, "stock"]
            digests.append(
                ""
                if w is None
                else output_votes.identity(*output_votes.display(cache, i, w))
            )
        yield e, arm, i, *digests


def cases(path, weights):
    """Classify missing and pixel-identical comparisons before assigning readers."""
    seen = {}
    for key, row in zip(targets(), votes.records(path, INDEX), strict=True):
        e, arm, i = key
        require(row[:3] == [e, arm, str(i)], "different comparison order")
        for name, digest in zip(("specific", arm), row[3:], strict=True):
            complete = weights[e, name, "stock"] is not None
            good = len(digest) == 64 and set(digest) <= set("0123456789abcdef")
            require(good if complete else not digest, "incorrect display receipt")
        a, b = row[3:]
        seen[key] = "missing" if not a or not b else ("identical" if a == b else "ask")
    return seen


def randomize(catalog, reader):
    rng = np.random.default_rng(1960000 + votes.READERS.index(reader))
    keys = [k for k, v in catalog.items() if v == "ask"]
    ids = rng.permutation(len(keys))
    # Balance first positions globally, then randomize them within reader.
    positions = rng.permutation(np.arange(len(keys)) % 2)
    return [
        (str(j + 1).zfill(3), keys[k], int(positions[j])) for j, k in enumerate(ids)
    ]


def prepare(out, source, cache):
    from PIL import Image

    weights = trial.paid(source)
    write(out / INSPECT, INDEX, index(source, cache, weights))
    catalog = cases(out / INSPECT, weights)
    for reader in votes.READERS:
        folder = out / reader
        folder.mkdir(mode=0o700, exist_ok=False)
        rows = []
        for j, (e, arm, i), pos in randomize(catalog, reader):
            off, a = output_votes.display(cache, i, weights[e, "specific", "stock"])
            _, b = output_votes.display(cache, i, weights[e, arm, "stock"])
            first, second = (a, b) if pos == 0 else (b, a)
            joined = np.concatenate([off, first, second], axis=1)
            Image.fromarray(joined).save(folder / (j + ".png"))
            rows.append((j, render.SHADES[e], ""))
        write(folder / "ratings.csv", FORM, rows)


def ballots(path, catalog, reader):
    for (j, (e, arm, i), pos), row in zip(
        randomize(catalog, reader), votes.records(path, FORM), strict=True
    ):
        require(
            row[:2] == [j, render.SHADES[e]] and row[2] in OPTIONS,
            "different or unfinished ballot",
        )
        yield [reader, j, e, arm, i, pos, row[2]]


FIELDS = ("reader", "id", "effect", "other", "scene", "position", "choice")


def collect(out, source, private):
    catalog = cases(source / INSPECT, trial.paid(source))
    require(
        (private / INSPECT).read_bytes() == (source / INSPECT).read_bytes(),
        "different rating pack",
    )
    rows = []
    for reader in votes.READERS:
        rows.extend(ballots(private / reader / "ratings.csv", catalog, reader))
    write(out / VOTES, FIELDS, rows)


def result(choices):
    counts = Counter(choices)
    if counts["specific"] >= 2:
        return "win"
    if counts["alternative"] >= 2:
        return "loss"
    return "tie"


def evaluate(source):
    catalog = cases(source / INSPECT, trial.paid(source))
    saved = iter(votes.records(source / VOTES, FIELDS))
    panel = {k: [] for k in catalog}
    sides = Counter()
    for reader in votes.READERS:
        for j, key, pos in randomize(catalog, reader):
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
    for arm in OTHERS:
        totals, details = Counter(), {}
        for e in trial.NAMES:
            counts, raw = Counter(), Counter()
            for i in SCENES:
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
                sum(counts.values()) - counts["identical"] == len(SCENES),
                "incorrect count",
            )
            totals.update(counts)
            details[e] = {"counts": dict(counts), "votes": dict(raw)}
        summaries[arm] = {"totals": dict(totals), "details": details}
    return {
        "preferences": summaries,
        "responses": dict(sides),
        "ballots": sum(sides.values()),
        "index": archive.digest((source / INSPECT).read_bytes()),
        "votes": archive.digest((source / VOTES).read_bytes()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "collect", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--cache", type=Path)
    p.add_argument("--private", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    if a.stage == "prepare" and a.cache:
        prepare(a.out, a.source, a.cache)
    elif a.stage == "collect" and a.private:
        collect(a.out, a.source, a.private)
    elif a.stage == "evaluate":
        study.dump(a.out / REPORT, evaluate(a.source))
    else:
        p.error("prepare needs --cache and collect needs --private")
