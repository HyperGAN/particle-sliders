"""Can independent readers put the two shade names back on the right images?"""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import color, output_votes, render, shade_review, simulate, votes
from . import shade_trial as trial

LOOKS = trial.NAMES[::2]
MAPS = {
    "reference": ("exact", "direct"),
    "direct": ("specific", "direct"),
    "trained": ("specific", "stock"),
}
INDEX = "shade-names-index.csv"
RAW = "shade-names-votes.csv"
REPORT = "shade-names.json"
FIELDS = ("name", "view", "scene", "this_rgb", "other_rgb")
FORM = ("id", "first", "second", "choice")
BALLOTS = ("reader", "id", *FIELDS[:3], "name_swap", "image_swap", "choice")
OPTIONS = ("left", "right", "tie", "unreadable")


def subjects(view):
    if view == "generated":
        return render.FOLDS["shades"][-16:]
    return shade_review.SCENES


def targets():
    for e in LOOKS:
        for view in ("generated", *MAPS):
            for scene in subjects(view):
                yield e, view, scene


def weight(weights, e, view):
    return weights[(e, *MAPS[view])]


def frames(cache, weights, key):
    e, view, i = key
    for name in (e, trial.other(e)):
        if view == "generated":
            yield color.codes(render.load(cache, i, name)).astype(np.uint8)
        else:
            w = weight(weights, name, view)
            yield None if w is None else output_votes.display(cache, i, w)[1]


def index(source, cache, weights):
    for jobs, filename in (
        (render.requests("subjects", ("off",)), "subjects-test.json"),
        (trial.jobs(trial.CONTROL), trial.FILES[trial.CONTROL][0]),
    ):
        require(
            render.verify_cache(cache, jobs)
            == archive.read(source / filename)["source"],
            "changed photographs",
        )
    for key in targets():
        yield [
            *key,
            *[
                "" if x is None else archive.digest(x.tobytes())
                for x in frames(cache, weights, key)
            ],
        ]


def cases(path, weights):
    catalog = {}
    for key, row in zip(targets(), votes.records(path, FIELDS), strict=True):
        e, view, i = key
        require(row[:3] == [e, view, str(i)], "different pair or subject")
        for name, digest in zip((e, trial.other(e)), row[3:], strict=True):
            present = view == "generated" or weight(weights, name, view) is not None
            valid = len(digest) == 64 and set(digest) <= set("0123456789abcdef")
            require(valid if present else not digest, "invalid image receipt")
        a, b = row[3:]
        catalog[key] = (
            "missing" if not a or not b else ("identical" if a == b else "ask")
        )
    return catalog


def assignments(catalog, reader):
    """Balance both swaps and their combinations within each pair and stage."""
    rng = np.random.default_rng(1970000 + votes.READERS.index(reader))
    jobs = []
    for e in LOOKS:
        for view in ("generated", *MAPS):
            items = [
                (e, view, i) for i in subjects(view) if catalog[e, view, i] == "ask"
            ]
            positions = rng.permutation(4)[rng.permutation(len(items)) % 4]
            for j, key in enumerate(items):
                first, left = divmod(int(positions[j]), 2)
                jobs.append((*key, first, left))
    for j, k in enumerate(rng.permutation(len(jobs))):
        yield (f"{j + 1:03d}", *jobs[k])


def names(e, first):
    pair = render.SHADES[e], render.SHADES[trial.other(e)]
    return [pair[first], pair[1 - first]]


def available(source):
    return {**trial.fitted(source, trial.PAID), **trial.fitted(source, trial.CONTROL)}


def prepare(out, source, cache):
    from PIL import Image

    weights = available(source)
    shade_review.write(out / INDEX, FIELDS, index(source, cache, weights))
    catalog = cases(out / INDEX, weights)
    for reader in votes.READERS:
        folder = out / reader
        folder.mkdir(mode=0o700, exist_ok=False)
        rows = []
        for j, e, view, i, first, left in assignments(catalog, reader):
            pair = list(frames(cache, weights, (e, view, i)))
            frame = np.concatenate([pair[left], pair[1 - left]], axis=1)
            Image.fromarray(frame).save(folder / (j + ".png"))
            rows.append([j, *names(e, first), ""])
        shade_review.write(folder / "ratings.csv", FORM, rows)


def collect(out, source, private):
    catalog = cases(source / INDEX, available(source))
    require(
        (source / INDEX).read_bytes() == (private / INDEX).read_bytes(),
        "different assignment",
    )
    rows = []
    for reader in votes.READERS:
        records = votes.records(private / reader / "ratings.csv", FORM)
        for job, row in zip(assignments(catalog, reader), records, strict=True):
            j, e, _, _, first, _ = job
            require(
                row[:-1] == [j, *names(e, first)] and row[-1] in OPTIONS,
                "unfinished or changed ballot",
            )
            rows.append([reader, *job, row[-1]])
    shade_review.write(out / RAW, BALLOTS, rows)


def evaluate(source):
    catalog = cases(source / INDEX, available(source))
    ballots = votes.records(source / RAW, BALLOTS)
    values = {key: Counter() for key in catalog}
    raw = Counter()
    for reader in votes.READERS:
        for job in assignments(catalog, reader):
            row = next(ballots, [])
            require(
                row[:-1] == list(map(str, [reader, *job])) and row[-1] in OPTIONS,
                "different or missing vote",
            )
            _, e, view, i, first, left = job
            selected = row[-1]
            raw[selected] += 1
            if selected in ("left", "right"):
                selected = (
                    "correct" if selected == OPTIONS[first ^ left] else "reversed"
                )
            values[e, view, i][selected] += 1
    require(next(ballots, None) is None, "extra ballot")
    outcomes = {}
    for key, state in catalog.items():
        votes_here = values[key]
        require(
            sum(votes_here.values()) == (3 if state == "ask" else 0), "incomplete panel"
        )
        if state == "missing":
            value = "missing"
        elif votes_here["correct"] >= 2:
            value = "correct"
        elif votes_here["reversed"] >= 2:
            value = "reversed"
        else:
            value = "tie"
        outcomes[key] = value
    stages = {}
    for view in ("generated", *MAPS):
        details = {}
        totals = Counter()
        for e in LOOKS:
            keys = [(e, view, i) for i in subjects(view)]
            counts = Counter(outcomes[k] for k in keys)
            totals.update(counts)
            details[e] = {
                "counts": dict(counts),
                "identical": sum(catalog[k] == "identical" for k in keys),
                "votes": dict(sum((values[k] for k in keys), Counter())),
            }
        stages[view] = {"totals": dict(totals), "details": details}
    paired = {}
    for a, b in combinations(MAPS, 2):
        changes = Counter()
        for e in LOOKS:
            for i in subjects(a):
                x, y = outcomes[e, a, i], outcomes[e, b, i]
                changes[x + "/" + y] += 1
        paired[a + "/" + b] = dict(changes)
    return {
        "stages": stages,
        "paired": paired,
        "responses": dict(raw),
        "votes": archive.digest((source / RAW).read_bytes()),
        "index": archive.digest((source / INDEX).read_bytes()),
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
