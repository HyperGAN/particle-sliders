"""Ask which of four related shade names best fits one anonymous image."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import (
    collection_search,
    color,
    output_votes,
    render,
    shade_review,
    simulate,
    swatches,
    votes,
)
from . import shade_trial as trial

PLAN = "identify-plan.json"
WEIGHTS = "identify-parameters.csv"
INDEX = "identify-index.csv"
VOTES = "identify-votes.csv"
PLAN_HASH = "2fb7205f5d09fb6a8bdeaab18a8276fb7330da8e83531a123c8a612ddb113d86"
FIT_HASH = "07361615d62a95215a787b73097edd11c6d2b097ede990b5e6688e3ab9d5f3b9"
DISPLAY_HASH = "6d335058dfb50fe43a1d7b8065096a08e8a79102acfcb21b18e1bfe835f14594"
PHOTOS = render.FOLDS["subjects"][24:32]
DONORS = render.FOLDS["shades"][-8:]
MAPS = {
    "preset": ("preset", "stock"),
    "specific": ("specific", "stock"),
    "all": ("all", "stock"),
    "all_direct": ("all", "direct"),
    "four": ("four", "stock"),
    "four_direct": ("four", "direct"),
    "ink": ("swatch", "stock"),
    "ink_direct": ("swatch", "direct"),
}
INDEX_COLUMNS = ("method", "name", "scene", "image")
LABELS = ("a", "b", "c", "d")
FORM = ("id", *LABELS, "choice")
COLUMNS = ("reader", "id", "family", "image", *LABELS, "choice")


def four(readings):
    """First four measured positives, even those rejected by the broad print grade."""
    require(len(readings) == 4, "expected exactly four positive attempts")
    groups = collection_search.bands(
        [dict(row, grade=2) for row in readings if row is not None]
    )
    points = collection_search.knots(groups, "trim25")
    return [len(x) for x in groups], collection_search.weight(points, 1.0)


def plan(source):
    earlier = trial.locked(source, trial.PAID)
    data = archive.read(source / trial.FILES[trial.PAID][0])
    rows = []
    for i, e in enumerate(trial.NAMES):
        group = [(j, r) for j, k, _, r in data["rows"] if k == e][:4]
        indices = [j for j, _ in group]
        require(indices == list(render.FOLDS["shades"][:4]), "changed purchase order")
        n, w = four([r for _, r in group])
        rows.append(
            {
                "arm": "four",
                "effect": e,
                "subjects": indices,
                "measurements": n,
                "seed": 1950000 + i,
                "weight": None if w is None else w.tolist(),
            }
        )
    return {**earlier, "rows": rows}


def locked(source):
    path = source / PLAN
    recorded = archive.read(path)
    require(
        archive.digest(path.read_bytes()) == PLAN_HASH and recorded == plan(source),
        "different four-positive plan",
    )
    return recorded


def weights(source):
    path = source / WEIGHTS
    require(archive.digest(path.read_bytes()) == FIT_HASH, "different exports")
    return {
        **trial.paid(source),
        **swatches.fitted(source),
        **trial.read_plan(path, locked(source)),
    }


def targets():
    for method in (*MAPS, "generated"):
        for name in trial.NAMES:
            for scene in DONORS if method == "generated" else PHOTOS:
                yield method, name, scene


def displayed(cache, filters, method, name, scene):
    if method == "generated":
        return color.codes(render.load(cache, scene, name)).astype(np.uint8)
    w = filters[name, *MAPS[method]]
    return None if w is None else output_votes.display(cache, scene, w)[1]


def validate(source, folder):
    path = folder / INDEX
    require(archive.digest(path.read_bytes()) == DISPLAY_HASH, "changed display index")
    filters = weights(source)
    rows = {}
    for key, row in zip(targets(), votes.records(path, INDEX_COLUMNS), strict=True):
        method, name, _ = key
        available = method == "generated" or filters[name, *MAPS[method]] is not None
        require(
            row[:3] == list(map(str, key))
            and (len(row[3]) == 64 if available else not row[3]),
            "different output or missing display",
        )
        rows[key] = (trial.family(name), row[3])
    for scene in PHOTOS:
        for start in (0, 4):
            keys = {rows["preset", e, scene] for e in trial.NAMES[start : start + 4]}
            require(len(keys) == 1 and next(iter(keys))[1], "different broad presets")
    return rows


def assignments(keys, reader):
    rng = np.random.default_rng(2340000 + votes.READERS.index(reader))
    unique = list(dict.fromkeys((g, d) for g, d in keys if d))
    for j, i in enumerate(rng.permutation(len(unique))):
        family, digest = unique[i]
        options = [e for e in trial.NAMES if trial.family(e) == family]
        yield (
            f"{j + 1:03d}",
            family,
            digest,
            tuple(options[k] for k in rng.permutation(4)),
        )


def prepare(out, source, cache):
    from PIL import Image

    for jobs, filename in (
        (render.requests("subjects", ("off",)), "subjects-test.json"),
        (trial.jobs(trial.CONTROL), trial.FILES[trial.CONTROL][0]),
    ):
        require(
            render.verify_cache(cache, jobs)
            == archive.read(source / filename)["source"],
            "changed training or test photos",
        )
    filters = weights(source)
    index = []
    owners = {}
    for key in targets():
        rgb = displayed(cache, filters, *key)
        digest = "" if rgb is None else archive.digest(rgb.tobytes())
        index.append([*key, digest])
        owners.setdefault((trial.family(key[1]), digest), key)
    shade_review.write(out / INDEX, INDEX_COLUMNS, index)
    # Save each distinct PNG once. The ballot names and private paths are opaque.
    for reader in votes.READERS:
        folder = out / reader
        folder.mkdir(mode=0o700, exist_ok=False)
        form = []
        for j, _, digest, labels in assignments(owners, reader):
            form.append([j, *(render.SHADES[e] for e in labels), ""])
        shade_review.write(folder / "ratings.csv", FORM, form)
    destinations = {}
    for reader in votes.READERS:
        for j, g, d, _ in assignments(owners, reader):
            destinations.setdefault((g, d), []).append(out / reader / (j + ".png"))
    for (family, digest), paths in destinations.items():
        rgb = displayed(cache, filters, *owners[family, digest])
        require(
            archive.digest(rgb.tobytes()) == digest and len(paths) == 3,
            "changed display",
        )
        Image.fromarray(rgb).save(paths[0])
        data = paths[0].read_bytes()
        for path in paths[1:]:
            path.write_bytes(data)


def collect(out, source, private):
    catalog = validate(source, private)
    require(catalog == validate(source, source), "changed ballots")
    answers = []
    for reader in votes.READERS:
        rows = votes.records(private / reader / "ratings.csv", FORM)
        for (j, g, d, labels), row in zip(
            assignments(catalog.values(), reader), rows, strict=True
        ):
            require(
                row == [j, *(render.SHADES[k] for k in labels), row[-1]]
                and row[-1] in (*LABELS, "unsure", "unreadable"),
                "invalid or incomplete choice",
            )
            answers.append([reader, j, g, d, *labels, row[-1]])
    shade_review.write(out / VOTES, COLUMNS, answers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "fit", "prepare", "collect"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--cache", type=Path)
    p.add_argument("--private", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True, mode=0o700)
    if a.stage == "plan":
        study.dump(a.out / PLAN, plan(a.source))
    elif a.stage == "fit":
        trial.train_plan(a.out / WEIGHTS, locked(a.source))
    elif a.stage == "prepare" and a.cache:
        prepare(a.out, a.source, a.cache)
    elif a.stage == "collect" and a.private:
        collect(a.out, a.source, a.private)
    else:
        p.error("prepare needs --cache, collect needs --private")
