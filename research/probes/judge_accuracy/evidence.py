"""Reduce local image and text embeddings to portable scalar judge readings."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .panels import file_hash
from .rubrics import QUALITY, family, rubric
from .splits import split

ORDINAL = {"absent": 0, "partial": 1, "clear": 2}


def vectors(cache, name):
    with np.load(cache / f"{name}.npz", allow_pickle=False) as z:
        keys, features = z["keys"].tolist(), z["vectors"]
    if len(keys) != len(set(keys)) or len(keys) != len(features) or not np.isfinite(features).all():
        raise ValueError("corrupt or duplicate embeddings")
    return dict(zip(keys, features, strict=True))


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-8)


def pixels(cache, digest):
    path = cache / "images" / digest
    if file_hash(path) != digest:
        raise ValueError("image bytes changed")
    with Image.open(path) as im:
        rgb = (
            ImageOps.exif_transpose(im).convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
        )
    return np.asarray(rgb, dtype=np.float32) / 255.0


def gradients(rgb):
    gray = rgb.mean(axis=2)
    return np.abs(np.diff(gray, axis=0)[:, 1:]) + np.abs(np.diff(gray, axis=1)[1:, :])


def observe(off, on, card, source, edited, images, texts):
    """Label-free inputs shared by calibration and scoring."""
    obs = {}
    for name in ("siglip", "clip"):
        base, candidate = images[name][off], images[name][on]
        text = texts[name]
        literal, target, foil = [text[card[k]] for k in ("request", "target", "foil")]
        change = candidate - base
        concept = unit(target - foil)
        obs.update(
            {
                name: candidate @ literal,
                name + "_gain": change @ literal,
                name + "_direction": unit(change) @ literal,
                name + "_match": candidate @ base,
                name + "_quality": candidate @ unit(text[QUALITY[0]] - text[QUALITY[1]]),
                name + "_target": change @ target,
                name + "_contrast": change @ concept,
                name + "_contrast_direction": unit(change) @ concept,
            }
        )
    dino = (images["dino"][off] * images["dino"][on]).sum(axis=-1)
    edge, original_edge = gradients(edited), gradients(source)
    obs.update(
        subject=dino[0],
        patch=dino[1:].mean(),
        low_patch=np.quantile(dino[1:], 0.1),
        change=np.abs(edited - source).mean(),
        edge_change=np.abs(edge - original_edge).mean(),
        detail=edge.mean(),
        contrast=edited.std(),
        overshoot=((edited < 0.01) | (edited > 0.99)).mean(),
    )
    return {key: round(float(value), 8) for key, value in obs.items()}


def extract(cache, corpus):
    cases = json.loads((cache / f"{corpus}.json").read_text())
    groups = split(cases, corpus)
    images = {m: vectors(cache, corpus + "-" + m) for m in ["siglip", "clip", "dino"]}
    texts = {m: vectors(cache, corpus + "-" + m + "-text") for m in ["siglip", "clip"]}
    for uid, case in sorted(cases.items()):
        group, fold = groups[uid]
        card = rubric(case["request"])
        src = pixels(cache, case["off"])
        for label, edit in sorted(case["edits"].items()):
            obs = observe(
                case["off"], edit["image"], card, src, pixels(cache, edit["image"]), images, texts
            )
            row = dict(
                panel=uid,
                group=group,
                fold=fold,
                item=label,
                kind=card["kind"],
                model=family(edit["model"]),
                vibe=case.get("vibe", ""),
                **obs,
            )
            if corpus == "native":
                row.update(
                    reference=ORDINAL[edit["level"]],
                    studio=edit["studio"],
                    studio_gain=round(edit["studio"] - edit["off_score"], 8),
                )
            else:
                row.update(
                    reference=edit["overall"], effect=edit["effect"], quality=edit["quality"]
                )
                # The score order must reproduce the published decision, including ties.
                for (a, b), sign in case["preferences"].items():
                    if np.sign(case["edits"][a]["overall"] - case["edits"][b]["overall"]) != sign:
                        raise ValueError("score order and human decision disagree")
            yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("corpus", choices=["native", "editreward"])
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = list(extract(args.cache, args.corpus))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows", file_hash(args.output))
