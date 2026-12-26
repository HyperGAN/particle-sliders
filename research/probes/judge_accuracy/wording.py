"""Post-hoc test of a pre-existing named contrast on the twelve sunlight scenes."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .evidence import observe, pixels, vectors
from .metrics import summary
from .panels import file_hash, read, require
from .ranking import Panels, read_rows
from .rubrics import rubric
from .study import write_json
from .transfer import RESULTS, predict

COLUMNS = tuple(
    m + "_" + key
    for m in ("siglip", "clip")
    for key in ("target", "contrast", "contrast_direction")
)
NAME = "Stained-glass sunlight"


def make_changes(cache, path):
    """Keep the original full request. Replace only the target and its near miss."""
    cases = read(cache / "native.json")
    images = {m: vectors(cache, "native-" + m) for m in ("siglip", "clip", "dino")}
    texts = {
        m: {**vectors(cache, "native-" + m + "-text"), **vectors(cache, "wording-" + m + "-text")}
        for m in ("siglip", "clip")
    }
    anchor = rubric(NAME)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["panel", "item", *COLUMNS], lineterminator="\n")
        writer.writeheader()
        for uid, c in sorted(cases.items()):
            if c["vibe"] != "sunlight":
                continue
            card = rubric(c["request"])
            require(
                card["kind"] == anchor["kind"]
                and card["request"].startswith(NAME + " ")
                and card["foil"] != anchor["foil"],
                "unexpected original rubric",
            )
            card.update(target=anchor["target"], foil=anchor["foil"])
            off = c["off"]
            original = pixels(cache, off)
            for label, e in sorted(c["edits"].items()):
                on = e["image"]
                values = observe(off, on, card, original, pixels(cache, on), images, texts)
                writer.writerow(dict(panel=uid, item=label, **{k: values[k] for k in COLUMNS}))


def evaluate(changes):
    original = [r for r in read_rows(RESULTS / "native.csv") if r["vibe"] == "sunlight"]
    with changes.open() as f:
        delta = list(csv.DictReader(f))
    require(len(delta) == len(original) == 72, "incomplete sunlight check")
    corrected = []
    for before, patch in zip(original, delta, strict=True):
        require(
            set(patch) == {"panel", "item", *COLUMNS}
            and (before["panel"], before["item"]) == (patch["panel"], patch["item"]),
            "unexpected candidate or changed columns",
        )
        corrected.append({**before, **patch})
    data = Panels(original)
    require(data.n == 12 and data.rows == original, "unexpected sunlight order")
    use = np.ones(data.n, bool)
    scores = dict(studio=data.control(), literal=data.x["siglip_gain"])
    for tag, rows in (("original", original), ("named", corrected)):
        predictions = predict(rows)
        for rule in ("reference_selected", "effect_selected"):
            scores[tag + "_" + rule] = predictions[rule]
        for feature in ("siglip_target", "siglip_contrast"):
            scores[tag + "_" + feature] = np.array([float(r[feature]) for r in rows])
    return dict(
        changes_sha256=file_hash(changes),
        lock_sha256=file_hash(RESULTS / "selection.json"),
        scores={k: summary(data, v, use) for k, v in scores.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--cache", type=Path, help="Re-extract the six changed columns from local vectors"
    )
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    changes = RESULTS / "wording.csv"
    if args.cache:
        changes = args.output / "wording.csv"
        make_changes(args.cache, changes)
    result = evaluate(changes)
    write_json(args.output / "wording-results.json", result)
    for name, row in result["scores"].items():
        print(name, round(100 * row["agreement"], 2), round(12 * row["top"], 2))
