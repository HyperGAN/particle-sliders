"""Verify the frozen Anima teacher proposals, independently of any new labels.

Run without arguments for portable scalar replay. With --inputs, also rebuild the
table in memory from the private comparison-inputs directory and verify images.
Scene and option are one-based positions in the original record and treatment
list. Missing scenes failed the neutral gate before any positive was rendered.
Framing is a local categorical code and attempt is the original round number.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUDITS = HERE.parents[2] / "docs/formulation-leaderboard"
TABLE = HERE / "results/options.csv"
POOLS = HERE / "results/pools.json"
TABLE_SHA256 = "4b22849dac21be44fd281013072c249321543db1c83aa406be7ac7ebeb9d127c"
SCORES = ("original", "boss", "broken", "off_broken", "matched", "quality", "case")
STRUCTURE = ("baseline_structure", "candidate_structure")
FLAGS = ("valid", "eligible", "kept")
INDEX = ("scene", "option", "framing", "attempt")
FIELDS = ("vibe", *INDEX, *SCORES, *STRUCTURE, *FLAGS)


def require(condition, error):
    if not condition:
        raise ValueError(error)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_hashes():
    """Published identities of the original prepared manifests."""
    both = read(AUDITS / "anima-gravity-sunlight-teacher-reading.json")[
        "teacher_assessments"
    ]
    return {
        "gravity": both["Gravity reversal"]["receipt"]["inputs"],
        "sunlight": both["Stained-glass sunlight"]["receipt"]["inputs"],
        "iris": read(AUDITS / "anima-iris-teacher-eyewear-inspection.json")["inputs"],
        "cyanotype": read(AUDITS / "anima-moonprint-cyanotype-teacher-choice.json")[
            "teacher_assessment"
        ]["receipt"]["inputs"],
        "prismatic": read(AUDITS / "anima-prismatic-motion-echoes-teacher-choice.json")[
            "teacher_assessment"
        ]["receipt"]["inputs"],
    }


def valid(r):
    """Anima matched-scene-v2 admission with just the minimum positive score removed."""
    return (
        r["baseline_structure"] == r["candidate_structure"] == "pass"
        and r["original"] <= 0.35
        and r["boss"] > r["original"]
        and min(r["quality"], r["matched"]) >= 0.5
    )


def replay(rows):
    """Recover the historical floor and kept set for these fully measured pools.

    Each scene has one set of three options or a rejected start. Thus the highest
    qualifying option never changes as the cutoff falls. Ties keep proposal order.
    """
    groups = defaultdict(list)
    for r in rows:
        require(all(0 <= r[k] <= 1 for k in SCORES), "invalid score")
        require(r["valid"] == valid(r), "gate mismatch")
        groups[r["scene"]].append(r)
    best = {}
    for scene, group in groups.items():
        require([r["option"] for r in group] == [1, 2, 3], "incomplete options")
        fixed = ("framing", "attempt", "original", "off_broken", "baseline_structure")
        require(
            all(len({r[k] for r in group}) == 1 for k in fixed), "inconsistent scene"
        )
        passed = [r for r in group if valid(r)]
        if passed:
            best[scene] = max(passed, key=lambda r: r["boss"])

    # One five-point relaxation after each empty batch of eight measured starts.
    floor, previous = 75, 0
    scores = []
    for scene in range(1, max(groups) + 1):
        if scene in best:
            scores.append(best[scene]["boss"])
        if scene % 8 == 0:
            if sum(x >= floor / 100 for x in scores) == previous:
                floor = max(0, floor - 5)
            previous = sum(x >= floor / 100 for x in scores)
    for r in rows:
        eligible = valid(r) and r["boss"] >= floor / 100
        require(r["eligible"] == eligible, "historical floor mismatch")
        require(
            r["kept"] == (eligible and r is best[r["scene"]]),
            "historical choice mismatch",
        )
    summary = {"starts": max(groups), "options": len(rows), "final_floor": floor / 100}
    for key in FLAGS:
        selected = [r for r in rows if r[key]]
        summary[key] = len(selected)
        summary[key + "_scenes"] = len({r["scene"] for r in selected})
    require(summary["eligible_scenes"] == summary["kept"] == 16, "unexpected pool size")
    return summary


def load(path=TABLE):
    raw = path.read_bytes()
    require(digest(raw) == TABLE_SHA256, "teacher table changed")
    reader = csv.DictReader(io.StringIO(raw.decode()))
    require(tuple(reader.fieldnames) == FIELDS, "wrong columns")
    rows = list(reader)
    for r in rows:
        for key in (*INDEX, *FLAGS):
            r[key] = int(r[key])
        for key in SCORES:
            r[key] = float(r[key])
    pins = source_hashes()
    require({r["vibe"] for r in rows} == pins.keys(), "missing pool")
    counts = {
        vibe: dict(inputs=pin, **replay([r for r in rows if r["vibe"] == vibe]))
        for vibe, pin in pins.items()
    }
    require(counts == read(POOLS), "pool summary mismatch")
    return rows


def verify_image(folder, image):
    # Resolve relative to the supplied mount, never the archived absolute path.
    path = folder / "images" / Path(image["path"]).parent.name / "image.png"
    require(path.resolve().is_relative_to(folder.resolve()), "invalid image path")
    require(digest(path.read_bytes()) == image["sha256"], "image bytes changed")


def extract(folder, vibe, expected):
    path = folder / "teachers.json"
    require(digest(path.read_bytes()) == expected, "teachers changed")
    doc = read(path)
    floor = doc["admission"]["minimum_score"] / 100
    frames = sorted({r["framing"] for r in doc["record"]})
    require(
        [frames.index(r["framing"]) + 1 for r in doc["record"]]
        == read(TABLE.with_name("frames.json"))[vibe],
        "authored framing schedule changed",
    )
    for i, row in enumerate(doc["record"], 1):
        verify_image(folder, row["neutral"])
        require(
            len(row["options"]) == (3 if row["starting_status"] == "accepted" else 0),
            "different treatment budget",
        )
        for j, o in enumerate(row["options"], 1):
            verify_image(folder, o["image"])
            require(o["reading_status"] == "measured", "missing reading")
            kept = doc["kept"].get(row["scene"])
            chosen = kept is not None and o["positive"] == row["chosen"]
            if chosen:
                require(
                    kept["positive_image"]["sha256"] == o["image"]["sha256"]
                    and kept["neutral_image"]["sha256"] == row["neutral"]["sha256"],
                    "wrong pair",
                )
            yield (
                vibe,
                i,
                j,
                frames.index(row["framing"]) + 1,
                row["attempt"],
                *(o[k] for k in (*SCORES, *STRUCTURE)),
                int(valid(o)),
                int(valid(o) and o["boss"] >= floor),
                int(chosen),
            )


def rebuild(root):
    """Only export the declared numeric fields and structure verdicts."""
    names = {pin: vibe for vibe, pin in source_hashes().items()}
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(FIELDS)
    sources = {}
    for path in root.glob("*/*/prepared.json"):
        doc = read(path)
        pin = digest(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode())
        if pin in names:
            require(names[pin] not in sources, "duplicate source manifest")
            sources[names[pin]] = (path.parent, doc["files"]["teachers.json"])
    require(len(sources) == len(names), "missing source manifests")
    for vibe in ("prismatic", "iris", "sunlight", "cyanotype", "gravity"):
        folder, expected = sources[vibe]
        writer.writerows(extract(folder, vibe, expected))
    return out.getvalue().encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, help="Private Anima comparison-inputs directory"
    )
    args = parser.parse_args()
    load()
    if args.inputs:
        require(rebuild(args.inputs) == TABLE.read_bytes(), "archive replay differs")
    print(json.dumps(read(POOLS), indent=2))
