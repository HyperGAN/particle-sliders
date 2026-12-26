"""One archival transfer study. Learn global color changes on the 16 kept pairs."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from . import anima, color, decoder, marginal, prints, simulate, standards, votes

POOLS = ("prismatic", "iris", "gravity", "sunlight")
PLAN = "moonprint-plan.json"
PARAMETERS = "moonprint-parameters.csv"
TARGETS = (
    "exact",
    "direct",
    "palette",
    "rotate",
    "mean",
    "mean_neutral",
    "shared",
    "consensus",
)
SEEDS = (900000, 900001, 900002)


def training(source):
    original = [
        [r["scene"], r["option"]]
        for r in archive.load()
        if r["vibe"] == "cyanotype" and r["kept"]
    ]
    for arm in ("historical", "paired"):
        frozen = [
            [int(i), int(k)]
            for e, a, i, k in votes.records(source / "anima-choices.csv", anima.FIELDS)
            if e == "cyanotype" and a == arm
        ]
        require(
            original == frozen and len(frozen) == COUNT, "different Moonprint selection"
        )
    return original


def select(records, pairs):
    """Use scene identity and availability only. No prompt or image leaves the archive."""
    photos = records["cyanotype"]
    examples = [photos[i - 1] for i, _ in pairs]
    used = {r["scene"] for r in examples}
    require(len(used) == len(pairs) == COUNT, "need 16 distinct training scenes")
    freq = Counter(
        scene
        for v in POOLS
        for scene in {r["scene"] for r in records[v]}
        if scene not in used
    )
    candidates = len(freq)
    tests = []
    for _ in range(COUNT):
        for name in POOLS:
            rows = records[name]
            eligible = [i for i, r in enumerate(rows) if r["scene"] not in used]
            require(eligible, "insufficient distinct neutral scenes")
            j = min(eligible, key=lambda i: freq[rows[i]["scene"]])
            used.add(rows[j]["scene"])
            tests.append([name, j + 1])
    held = [records[v][i - 1] for v, i in tests]
    images = {r["neutral"]["sha256"] for r in (*examples, *held)}
    positive = {photos[i - 1]["options"][k - 1]["image"]["sha256"] for i, k in pairs}
    require(
        len(used) == len(images) == len({r["seed"] for r in (*examples, *held)}) == 80
        and not images & positive
        and len(positive) == COUNT,
        "overlapping scenes, images or seeds",
    )
    return {
        "sources": archive.source_hashes(),
        "training": pairs,
        "test": tests,
        "eligible_ids": candidates,
        "unselected_ids_seen_in_original_pool": len(
            {r["scene"] for r in photos} & {r["scene"] for r in held}
        ),
    }


def checked(source):
    require(
        archive.digest((source / PLAN).read_bytes())
        == "45bd65ef4807e719ebaf23abdf622830f33db257fa26e3b6e7c26130ce8d471c",
        "changed Moonprint plan",
    )
    meta = archive.read(source / PLAN)
    tests = meta["test"]
    limits = {v: r["starts"] for v, r in archive.read(archive.POOLS).items()}
    require(
        meta["sources"] == archive.source_hashes()
        and meta["training"] == training(source)
        and [v for v, _ in tests] == list(POOLS) * COUNT
        and len(set(map(tuple, tests))) == 64
        and all(1 <= i <= limits[v] for v, i in tests),
        "changed archive positions",
    )
    return meta


def private(root, source, *, first=False):
    folders, records = {}, {}
    for v, folder, rows in anima.sources(root):
        folders[v], records[v] = folder, rows
    plan = select(records, training(source))
    if not first:
        require(plan == checked(source), "different archived panels")

    def load(v, i, k=None):
        entry = records[v][i - 1]
        record = entry["neutral"] if k is None else entry["options"][k - 1]["image"]
        archive.verify_image(folders[v], record)
        path = folders[v] / "images" / Path(record["path"]).parent.name / "image.png"
        with Image.open(path) as img:
            require(img.size == (512, 512), "unexpected resolution")
            return np.asarray(img.convert("RGB"), dtype=np.float64) / 255

    return plan, load


class Case(decoder.Case):
    def attempts(self):
        yield "fast", None
        for seed in SEEDS:
            yield "stock", seed


def design(source):
    pairs = tuple(map(tuple, checked(source)["training"]))
    for name in TARGETS:
        yield Case("moonprint", "cyan", "historical", name, pairs)


def table(source):
    return decoder.validated([source / PARAMETERS], design(source))


def target(off, on, name):
    """Observed targets never receive the external reference."""
    if name in ("mean", "mean_neutral"):
        return marginal.average(off, on if name == "mean" else off)
    require(name in TARGETS[1:], "unexpected observed target")
    return color.targets(off, on, name)


def fit(out, source, root, game=None):
    if game is None:
        from ..field import fit as game
    plan, load = private(root, source)
    config = standards.locked(source)["config"]
    require(config == {"steps": 192, "lr": 0.005}, "different print budget")
    off = np.stack([prints.area(load("cyanotype", i)) for i, _ in plan["training"]])
    on = np.stack([prints.area(load("cyanotype", i, k)) for i, k in plan["training"]])
    x = color.inputs(off)
    with (out / PARAMETERS).open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(decoder.COLUMNS)
        for case in design(source):
            y = (
                x @ standards.standards(source)["cyan"]
                if case.target == "exact"
                else target(off, on, case.target)
            )
            for learner, seed in case.attempts():
                w = (
                    color.linear(x, y)
                    if learner == "fast"
                    else game(x, y, width=4, seed=seed, release="0.20.0", **config)
                )
                require(
                    w.shape == (4, 3) and np.isfinite(w).all(), "invalid fitted filter"
                )
                writer.writerow([*case.head(learner, seed), *w.ravel()])
                file.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("select", "fit"))
    p.add_argument("out", type=Path)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "select":
        plan, _ = private(args.inputs, args.source, first=True)
        study.dump(args.out / PLAN, plan)
    else:
        fit(args.out, args.source, args.inputs)
