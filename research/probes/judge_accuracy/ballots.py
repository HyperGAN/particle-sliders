"""Make local blinded same-generator comparisons and score complete ballots."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from .panels import file_hash, read, require
from .rubrics import rubric
from .study import write_json

HERE = Path(__file__).parent
QUESTIONS = {
    "effect": "Which edit shows the requested change more clearly?",
    "preservation": "Which keeps more of what the request leaves unchanged?",
    "quality": "Which looks more visually coherent?",
    "overall": "Which finished edit would you keep for this request?",
}
CHOICES = ("left", "right", "tie", "unreadable")


def token(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, allow_nan=False).encode()).hexdigest()[
        :24
    ]


def native_cases(cache):
    """Convert the local Anima archive without loading its reader labels as scores."""
    cases = read(cache / "native.json")
    with (HERE / "results/transfer-predictions.csv").open() as f:
        values = {(r["panel"], r["item"]): r for r in csv.DictReader(f)}
    with (HERE / "results/native-scene-predictions.csv").open() as f:
        native = {(r["panel"], r["item"]): r for r in csv.DictReader(f)}
    require(
        len(cases) == 56 and sum(len(c["edits"]) for c in cases.values()) == 336,
        "incomplete native panels",
    )
    out = []
    for uid, p in cases.items():
        items = {}
        for label, entry in p["edits"].items():
            r = values[uid, label]
            require(
                entry["model"] == "anima"
                and abs(entry["studio"] - entry["off_score"] - float(r["control"])) < 1e-7,
                "unexpected native input",
            )
            fits = native[uid, label]
            scores = {
                k: float(r[k])
                for k in ("control", "literal", "effect_selected", "reference_selected")
            }
            scores.update({f"native_{k}": float(fits[k]) for k in ("shared", "vibe")})
            items[label] = dict(
                file=str(cache / "images" / entry["image"]),
                scores=scores,
            )
        out.append(
            dict(
                id=uid,
                group=str(p["seed"]),
                model="anima",
                request=p["request"],
                source=str(cache / "images" / p["off"]),
                edits=items,
            )
        )
    return out


def asset(path, folder):
    with Image.open(path) as im:
        require(im.format == "PNG" and not im.is_animated, "provide a static PNG")
        # Text, EXIF and generation settings can reveal the answer or disclose private information.
        im.load()
        require(
            not (set(im.info) - {"gamma", "srgb", "chromaticity", "dpi", "transparency"}),
            "provide a metadata-free PNG",
        )
    name = file_hash(path)
    if re.fullmatch(r"[0-9a-f]{64}", path.name):
        require(name == path.name, "original image changed")
    dest = folder / (name + ".png")
    if not dest.exists():
        dest.write_bytes(path.read_bytes())
    return dest.name


def prepare(cases, root, output, salt, *, pairs=1, reverse=False):
    require(pairs >= 1 and salt.strip() and cases, "need cases, a salt and at least one pair")
    require(len({p["id"] for p in cases}) == len(cases), "duplicate panel")
    require(not output.exists(), "choose a new output directory")
    folder = output / "review"
    folder.mkdir(parents=True)
    cards = []
    hidden = {}
    judges = {}
    for p in cases:
        uid = p["id"]
        request = rubric(p["request"])["request"]
        require(
            all(isinstance(p[k], str) and p[k].strip() for k in ("id", "group", "model")),
            "missing panel, group or model revision",
        )
        order = sorted(p["edits"], key=lambda k: token(salt, uid, k))
        require(len(order) >= 2 * pairs, "not enough distinct alternatives")
        source = asset(root / p["source"], folder)
        for i in range(pairs):
            left, right = order[2 * i : 2 * i + 2]
            if reverse:
                left, right = right, left
            a, b = (p["edits"][k] for k in (left, right))
            require(a["scores"] and a["scores"].keys() == b["scores"].keys(), "unmatched judges")
            contestants = set(a["scores"])
            require(
                judges.setdefault((p["model"], request), contestants) == contestants,
                "judge coverage changes within a model and request",
            )
            for item in (a, b):
                require(item.get("model", p["model"]) == p["model"], "mixed generator versions")
                require(all(math.isfinite(x) for x in item["scores"].values()), "invalid score")
            images = [asset(root / e["file"], folder) for e in (a, b)]
            identity = token(salt, uid, i, request, source, images)
            cards.append(dict(id=identity, request=request, images=[source, *images]))
            hidden[identity] = dict(
                panel=uid,
                group=p["group"],
                model=p["model"],
                request=request,
                items=[left, right],
                delta={k: a["scores"][k] - b["scores"][k] for k in a["scores"]},
            )
    cards.sort(key=lambda c: c["id"])
    batch = token(cards, QUESTIONS, CHOICES, hidden)
    payload = dict(batch=batch, cards=cards, questions=QUESTIONS, choices=CHOICES)
    template = (HERE / "review.html").read_text()
    # Requests are data, including when they happen to contain markup.
    html = template.replace("__STUDY__", json.dumps(payload).replace("<", r"\u003c"))
    (folder / "index.html").write_text(html)
    write_json(output / "key.json", dict(batch=batch, trials=hidden))
    return len(cards)


def summarize(key, ballots):
    require(
        ballots and len({b["reviewer"].strip().casefold() for b in ballots}) == len(ballots),
        "duplicate or missing reviewer",
    )
    trials = key["trials"]
    for b in ballots:
        require(b["batch"] == key["batch"] and b["reviewer"].strip(), "wrong or anonymous batch")
        require(b["answers"].keys() == trials.keys(), "missing or unexpected trials")
        for votes in b["answers"].values():
            require(
                votes.keys() == QUESTIONS.keys() and all(v in CHOICES for v in votes.values()),
                "invalid answer",
            )
    cells = defaultdict(Counter)
    groups = defaultdict(set)
    for card, t in trials.items():
        for axis in QUESTIONS:
            votes = Counter(b["answers"][card][axis] for b in ballots)
            choice, n = votes.most_common(1)[0]
            if n * 2 <= len(ballots):
                choice = "disputed"
            for judge, delta in t["delta"].items():
                unit = t["model"], t["request"], axis, judge
                groups[unit].add(t["group"])
                cell = cells[unit]
                cell["trials"] += 1
                if choice in ("left", "right"):
                    cell["ordered"] += 1
                    if abs(delta) <= 1e-10:
                        cell["judge_ties"] += 1
                        cell["points"] += 0.5
                    else:
                        cell["points"] += int((choice == "left") == (delta > 0))
                else:
                    cell[choice] += 1
    return [
        dict(
            model=model,
            request=request,
            question=axis,
            judge=judge,
            groups=len(groups[model, request, axis, judge]),
            **{
                k: c[k]
                for k in ("trials", "ordered", "tie", "unreadable", "disputed", "judge_ties")
            },
            agreement=c["points"] / c["ordered"] if c["ordered"] else None,
        )
        for (model, request, axis, judge), c in sorted(cells.items())
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="command", required=True)
    build = cmd.add_parser("prepare")
    src = build.add_mutually_exclusive_group(required=True)
    src.add_argument("--native", type=Path)
    src.add_argument("--manifest", type=Path)
    build.add_argument("--salt", required=True)
    build.add_argument("--pairs", type=int, default=1)
    build.add_argument("--reverse", action="store_true")
    build.add_argument("output", type=Path)
    score = cmd.add_parser("score")
    score.add_argument("key", type=Path)
    score.add_argument("ballots", type=Path, nargs="+")
    args = p.parse_args()
    if args.command == "prepare":
        if args.native:
            cases, root = native_cases(args.native.resolve()), Path(".")
        else:
            cases, root = read(args.manifest), args.manifest.parent
        print(
            prepare(cases, root, args.output, args.salt, pairs=args.pairs, reverse=args.reverse),
            "trials",
        )
    else:
        print(json.dumps(summarize(read(args.key), [read(b) for b in args.ballots]), indent=2))


if __name__ == "__main__":
    main()
