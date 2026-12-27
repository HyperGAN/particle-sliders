"""Present, validate and score blinded assessments of full-resolution ink outputs."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import color, lines, output_votes, render, shade_review, simulate, votes
from . import pen_trial as trial

FOLDS = {trial.DEV: ("cal", "color-cal"), trial.TEST: ("subjects", "subjects-test")}
FORM = ("id", "ink", "match", "intact")
INDEX = ("arm", "scene", "pair", "representative")
HEADER = ("reader", "id", "pair", "ink", "match", "intact")
CHOICE = "pen-choice.json"
FROZEN = "a7e9eaf29d17e855c40faf448e1109845467073baaf3242062612ec0f2ebc924"
INDEX_HASH = {
    trial.DEV: "98b51e4d1f0eff7bc34a704a74c5827607b6181c292cc35fdfc450f8392df5ba",
    trial.TEST: "e75bcf992cae8928850f57b58ac33ea06131d4bf353fd0415b1f1b3a97eef04a",
}


def readers(stage):
    return votes.READERS[:2] if stage == trial.DEV else votes.READERS


def shuffled(identities, stage, reader):
    seed = (
        lines.BASE_SEED
        + 100 * (stage == trial.TEST)
        + 10
        + readers(stage).index(reader)
    )
    keys = list(identities)
    rng = np.random.default_rng(seed)
    return [(f"{n + 1:03}", keys[k]) for n, k in enumerate(rng.permutation(len(keys)))]


def images(source, cache, stage):
    fold, receipt = FOLDS[stage]
    require(
        render.verify_cache(cache, render.requests(fold, ("off",)))
        == archive.read(source / (receipt + ".json"))["source"],
        "different test photos",
    )
    versions = trial.methods(source, stage)
    for i in render.FOLDS[fold]:
        base = lines.rgb(cache, i)
        off = color.codes(base).astype(np.uint8)
        x = {
            tip: lines.fields(base, lines.ranks(base, tip))
            for tip in (*lines.TIPS, "tone")
        }
        for name, (tip, w) in versions.items():
            zero = lines.apply(base, x[tip], w, 0.0)
            require(np.array_equal(zero, base), "OFF drift")
            output = color.codes(lines.apply(base, x[tip], w)).astype(np.uint8)
            yield name, i, off, output


def prepare(out, source, cache, stage):
    from PIL import Image

    rows = []
    seen = {}
    for name, i, off, on in images(source, cache, stage):
        key = output_votes.identity(off, on)
        if key not in seen:
            panel = Image.fromarray(np.concatenate([off, on], axis=1))
            panel.save(out / (key + ".png"), compress_level=1)
            seen[key] = (name, i)
        master, scene = seen[key]
        require(i == scene, "repeated photograph")
        rows.append((name, i, key, master))
    shade_review.write(out / (trial.FILE[stage] + "-index.csv"), INDEX, rows)
    for reader in readers(stage):
        folder = out / reader
        folder.mkdir(mode=0o700, exist_ok=False)
        form = []
        for j, key in shuffled(seen, stage, reader):
            target = folder / (j + ".png")
            target.hardlink_to(out / (key + ".png"))
            form.append([j, "", "", ""])
        shade_review.write(folder / "ratings.csv", FORM, form)
    for key in seen:
        (out / (key + ".png")).unlink()


def catalog(source, stage):
    path = source / (trial.FILE[stage] + "-index.csv")
    require(archive.digest(path.read_bytes()) == INDEX_HASH[stage], "changed ink pairs")
    versions = trial.methods(source, stage)
    fold = FOLDS[stage][0]
    keys = ((a, i) for i in render.FOLDS[fold] for a in versions)
    groups = {}
    for (name, i), row in zip(keys, votes.records(path, INDEX), strict=True):
        arm, scene, code, master = row
        group = groups.setdefault(code, [])
        group.append((name, i))
        require(
            (arm, scene) == (name, str(i))
            and group[0] == (master, i)
            and len(code) == 64
            and code == bytes.fromhex(code).hex(),
            "incorrect card identity",
        )
    return groups


def valid(values):
    ink, match, intact = map(int, values)
    require(
        ink in (-1, 0, 1, 2) and match in (-1, 0, 1) and intact in (-1, 0, 1),
        "bad ink assessment",
    )
    return ink, match, intact


def collect(out, source, private, stage):
    from PIL import Image

    groups = catalog(source, stage)
    rows = []
    for reader in readers(stage):
        folder = private / reader
        entries = votes.records(folder / "ratings.csv", FORM)
        for (j, key), row in zip(shuffled(groups, stage, reader), entries, strict=True):
            require(row[0] == j, "misordered ink ballot")
            with Image.open(folder / (j + ".png")) as pic:
                require(pic.mode == "RGB" and pic.size == (1024, 512), "bad ink pair")
                off, on = np.split(np.asarray(pic), 2, axis=1)
                require(
                    output_votes.identity(off, on) == key, "changed displayed pixels"
                )
            rows.append([reader, j, key, *valid(row[1:])])
    shade_review.write(out / (trial.FILE[stage] + "-votes.csv"), HEADER, rows)


def answers(source, stage):
    groups = catalog(source, stage)
    expected = (
        (reader, j, key)
        for reader in readers(stage)
        for j, key in shuffled(groups, stage, reader)
    )
    result = {name: [] for name in trial.methods(source, stage)}
    by_pair = {k: [] for k in groups}
    rows = votes.records(source / (trial.FILE[stage] + "-votes.csv"), HEADER)
    for key, row in zip(expected, rows, strict=True):
        require(tuple(row[:3]) == key, "wrong question or reading")
        by_pair[key[2]].append(valid(row[3:]))
    for key, panels in groups.items():
        for a, i in panels:
            result[a].append((i, by_pair[key]))
    table = {
        a: np.asarray([z for _, z in sorted(records)]) for a, records in result.items()
    }
    if stage == trial.TEST:
        for name in trial.exports(source)["failed"]:
            table[name] = np.full((64, 3, 3), -1, dtype=int)
    return table


def count(x):
    useful = (x == [2, 1, 1]).all(-1)
    preservation = (x[..., 1:] == 1).all(-1)
    flags = useful.sum(1)
    return {
        "individual": useful.sum(0).tolist(),
        "clear": (x[..., 0] == 2).sum(0).tolist(),
        "failed_preservation": int((~preservation).sum()),
        "unknown": int((x < 0).any(-1).sum()),
        "unanimous": int((flags == x.shape[1]).sum()),
        "split": int(((flags > 0) & (flags < x.shape[1])).sum()),
    }


def select(table, options):
    def score(name):
        v = table[name]
        return min(v["individual"]), sum(v["individual"]), -v["failed_preservation"]

    return max(options, key=score)


def shortlist(source):
    counts = {a: count(v) for a, v in answers(source, trial.DEV).items()}
    return {
        "counts": counts,
        "teacher": select(counts, lines.CANDIDATES),
        "prior": select(counts, lines.PRIORS),
        "unique": len(catalog(source, trial.DEV)),
    }


def locked(source):
    path = source / CHOICE
    require(
        archive.digest(path.read_bytes()) == FROZEN
        and archive.read(path) == shortlist(source),
        "changed ink selection",
    )
    return archive.read(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "collect", "select"))
    p.add_argument("stage", choices=trial.FILE)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--cache", type=Path)
    p.add_argument("--private", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.mode == "prepare" and args.cache:
        prepare(args.out, args.source, args.cache, args.stage)
    elif args.mode == "collect" and args.private:
        collect(args.out, args.source, args.private, args.stage)
    elif args.mode == "select" and args.stage == trial.DEV:
        study.dump(args.out / CHOICE, shortlist(args.source))
    else:
        p.error(
            "prepare needs --cache, collect needs --private, select needs development"
        )
