"""Replay Soft evening light from anonymous scores.

Run without arguments to audit the archive, or pass OUT --select to apply
reader A alone. With OUT and no --select also join the held-out paired votes.
For a private source check supply --inputs RUN --qualification PUBLIC_JSON.
"""

import argparse
import csv
import io
import json
from pathlib import Path

from .. import archive, paired, replace
from ..archive import digest, require
from ..policy import COUNT
from ..study import dump

DATA = Path(__file__).with_name("results")
TABLE = DATA / "evening-options.csv"
TABLE_SHA256 = "97838dbde58f2e3570ec7684480f726564b25747c30b781d34dad5dfc4aee99e"
SOURCE = {
    "qualification": "https://github.com/HyperGAN/anima-particle-sliders/blob/"
    "31f8d4ac993908b3b15f7f8aea5d1243abf300ab/docs/vibe-regime/soft-evening-light-qualification.json",
    "qualification_sha256": "cb39736d99b6b8fd651b5ae3f97019c3bc544f088ed095e0ab6e1361f7812c20",
    "spec_sha256": "9430c9c1fa2ffd6f810d83b838e4eb9704633043e0b1c823861e666292396237",
    "teachers_sha256": "d5ae8bc4d016a6f1fbe27c0035a76079bfc1826944e337c67ea03c3e4b10cb1a",
    "options_sha256": TABLE_SHA256,
}
INDEX = ("start", "option", "prompt", "attempt", "framing", "measured")
FIELDS = (*INDEX, *archive.SCORES, *archive.STRUCTURE, *archive.FLAGS)


def key(row):
    return int(row["start"]), int(row["option"])


def rebuild(folder, qualification):
    """Check every render and bind retained pairs to the public qualification."""

    def verified(path, name):
        data = path.read_bytes()
        require(digest(data) == SOURCE[name + "_sha256"], name + " changed")
        return json.loads(data)

    public = verified(qualification, "qualification")
    spec = verified(folder / "spec.json", "spec")
    doc = verified(folder / "teachers.json", "teachers")
    require(
        public["spec"] == spec
        and public["prompt_spec_sha256"] == SOURCE["spec_sha256"],
        "different specification",
    )
    prompts = {r["id"]: (i, r) for i, r in enumerate(spec["teaching"], 1)}
    frames = sorted({r["framing"] for r in spec["teaching"]})
    retained = {r["id"]: r for r in public["teachers"]}
    require(
        len(retained) == COUNT and retained.keys() == doc["kept"].keys(),
        "wrong teachers",
    )
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(FIELDS)
    for start, r in enumerate(doc["record"], 1):
        prompt, scene = prompts[r["scene"]]
        archive.verify_image(folder, r["neutral"])
        require(r["seed"] == scene["seed"] + r["attempt"] * 104729, "seed mismatch")
        for j, o in enumerate(r["options"], 1):
            archive.verify_image(folder, o["image"])
            chosen = o["positive"] == r["chosen"]
            if chosen:
                q = retained[r["scene"]]
                require(
                    q["seed"] == r["seed"]
                    and q["neutral_image_sha256"] == r["neutral"]["sha256"]
                    and q["positive_image_sha256"] == o["image"]["sha256"]
                    and all(
                        q[k] == o[k]
                        for k in (
                            "original",
                            "boss",
                            "quality",
                            "matched",
                            *archive.STRUCTURE,
                        )
                    ),
                    "public teacher mismatch",
                )
            valid = archive.valid(o)
            writer.writerow(
                (
                    start,
                    j,
                    prompt,
                    r["attempt"],
                    frames.index(r["framing"]) + 1,
                    int(o["reading_status"] == "measured"),
                    *(o.get(k) for k in (*archive.SCORES, *archive.STRUCTURE)),
                    int(valid),
                    int(valid and o["boss"] >= 0.75),
                    int(chosen),
                )
            )
    return buffer.getvalue().encode()


def replay(rows):
    """All three positives were rendered up front. Rejected starts lack ON scores."""
    require(len(rows) == 486, "incomplete budget")
    best = {}
    for i, row in enumerate(rows):
        require(key(row) == (1 + i // 3, 1 + i % 3), "missing option")
        fixed = (
            "prompt",
            "attempt",
            "framing",
            "original",
            "off_broken",
            "baseline_structure",
        )
        require(all(row[k] == rows[i - i % 3][k] for k in fixed), "inconsistent start")
        measured = (
            row["baseline_structure"] == "pass"
            and row["original"] <= 0.35
            and row["off_broken"] <= 0.5
        )
        require(row["measured"] == measured, "OFF gate mismatch")
        for k in archive.SCORES:
            value = row[k]
            expected = measured or k in ("original", "off_broken")
            require(
                (value is not None and 0 <= value <= 1) if expected else value is None,
                "unexpected score",
            )
        require(bool(row["candidate_structure"]) == measured, "unexpected structure")
        valid = measured and archive.valid(row)
        eligible = valid and row["boss"] >= 0.75
        require(
            row["valid"] == valid and row["eligible"] == eligible, "admission mismatch"
        )
        p = row["prompt"]
        if eligible and (p not in best or row["boss"] > best[p]["boss"]):
            best[p] = row
    require(len(best) == COUNT, "wrong teacher count")
    require(
        all(r["kept"] == (r is best.get(r["prompt"])) for r in rows),
        "historical choice mismatch",
    )
    return {
        flag: {
            "options": len(pool),
            "starts": len({r["start"] for r in pool}),
            "prompts": len({r["prompt"] for r in pool}),
        }
        for flag, pool in [("attempted", rows)]
        + [(k, [r for r in rows if r[k]]) for k in ("measured", *archive.FLAGS)]
    }


def load(path=TABLE):
    raw = path.read_bytes()
    require(digest(raw) == TABLE_SHA256, "evening table changed")
    reader = csv.DictReader(io.StringIO(raw.decode()))
    require(tuple(reader.fieldnames) == FIELDS, "wrong columns")
    rows = list(reader)
    for r in rows:
        for k in (*INDEX, *archive.FLAGS):
            r[k] = int(r[k])
        for k in archive.SCORES:
            r[k] = float(r[k]) if r[k] else None
    replay(rows)
    return rows


def ratings(path, required, *, pairs=False):
    columns = ("reader", *paired.FIELDS) if pairs else ("grade",)
    raw = path.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode()))
    require(tuple(reader.fieldnames) == ("start", "option", *columns), "wrong columns")
    labels = {name: {} for name in (paired.READERS if pairs else ("a",))}
    for r in reader:
        item = key(r)
        name = r.get("reader", "a")
        require(
            name in labels and item not in labels[name],
            "duplicate or unexpected reader",
        )
        if pairs:
            off, on, match, intact = (int(r[k]) for k in paired.FIELDS)
            require(
                -1 <= off <= 2
                and -1 <= on <= 2
                and -1 <= match <= 1
                and -1 <= intact <= 1,
                "invalid vote",
            )
            effect = 0 <= off < 2 and on == 2
            labels[name][item] = {
                "effect": effect,
                "match": match == 1,
                "intact": intact == 1,
                "useful": effect and match == intact == 1,
                "unknown": min(off, on, match, intact) < 0,
            }
        else:
            grade = int(r["grade"])
            require(-1 <= grade <= 2, "invalid grade")
            labels[name][item] = grade
    require(
        all(t.keys() == required for t in labels.values()), "missing or extra ratings"
    )
    return labels, digest(raw)


def select(pool, grades):
    original = [key(r) for r in pool if r["kept"]]
    candidates = [
        (
            key(r),
            r["prompt"],
            grades[key(r)] == 2 and 0 <= grades[r["start"], 0] < 2,
            r["boss"],
        )
        for r in pool
    ]
    return replace.protect(candidates, original)


def evaluate(rows, data=DATA, *, select_only=False):
    pool = [r for r in rows if r["valid"]]
    options = {key(r) for r in pool}
    images = options | {(i, 0) for i, _ in options}
    labels, pin = ratings(data / "evening-reader.csv", images)
    arms = {"valid": pool, "eligible": [r for r in pool if r["eligible"]]}
    original = [key(r) for r in pool if r["kept"]]
    choices = {k: select(v, labels["a"]) for k, v in arms.items()}
    result = {
        "source": SOURCE,
        "counts": replay(rows),
        "reader_sha256": pin,
        "original": original,
        "revised": choices,
    }
    if select_only:
        return result
    paired_labels, result["paired_sha256"] = ratings(
        data / "evening-paired.csv", options, pairs=True
    )
    useful = {
        i for i in options if sum(t[i]["useful"] for t in paired_labels.values()) >= 2
    }
    for k, available in arms.items():
        stats = paired.assess(paired_labels, set(original), set(choices[k]))
        stats["distinct_useful_prompts"] = len(
            {r["prompt"] for r in available if key(r) in useful}
        )
        stats["max_useful"] = min(COUNT, stats["distinct_useful_prompts"])
        result[k] = stats
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--qualification", type=Path)
    parser.add_argument("--select", action="store_true")
    args = parser.parse_args()
    rows = load()
    if args.inputs or args.qualification:
        require(args.inputs and args.qualification, "need archive and qualification")
        require(
            rebuild(args.inputs, args.qualification) == TABLE.read_bytes(),
            "archive differs",
        )
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        dump(args.out / "evening.json", evaluate(rows, select_only=args.select))
    else:
        print(json.dumps({"source": SOURCE, "counts": replay(rows)}, indent=2))
