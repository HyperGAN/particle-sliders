"""Fresh full-field trials. Fit on paid pairs, then replay from the saved filters."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from .. import field_control, field_study, pixels, study
from ..archive import require
from ..policy import COUNT
from ..summarize import paired
from . import breadth, menu, retry
from . import simulate as s

N = 24
ARMS = ("clean", "balanced", "retry", "breadth")
CELLS = [(c, e) for c in s.CONDITIONS for e in pixels.EFFECTS]
SHARDS = 2 * len(CELLS)
HEAD = ["condition", "effect", "seed", "arm", "teachers", "selection_sha256"]
WEIGHTS = [*HEAD, *field_study.COEF]
OUTCOMES = ["learner", *HEAD, *field_study.METRICS, "raw_scenes", "raw_damage"]


def tasks(shard=None):
    for i, (c, e) in enumerate(CELLS):
        for j in range(N):
            if shard is None or i * 2 + j // (N // 2) == shard:
                yield c, e, 680000 + 1000 * i + j


def panel(shard=None):
    rule = study.locked()[1]
    plan, prior = breadth.locked(), retry.locked()
    for c, e, seed in tasks(shard):
        task = s.draw(e, c, seed, n=breadth.STREAM)
        first = breadth.prefix(task.menu, 24)
        ids, take = menu.collect(first, "balanced", rule, seed)
        seen = np.zeros_like(first.valid)
        seen[np.arange(24)[:, None], take] = True
        choices = {
            "clean": (None, None),
            "balanced": (ids, seen),
            "retry": retry.collect(first, prior, rule, seed),
            "breadth": breadth.collect(task.menu, plan, rule, seed),
        }
        for arm, (ids, seen) in choices.items():
            scenes, coef = s.teachers(task, ids)
            h = hashlib.sha256()
            if seen is not None:
                require(
                    len(seen) + seen.sum() == breadth.RENDERS
                    and seen.ravel()[ids].all(),
                    "unpaid teacher",
                )
                h.update(seen.tobytes())
                h.update(ids.astype("<i4").tobytes())
            h.update(task.indices[scenes].astype("<i4").tobytes())
            h.update(task.menu.frame[scenes].astype("<i4").tobytes())
            head = [c, e, seed, arm, len(scenes), h.hexdigest()]
            yield task, head, scenes, coef


def training(task, scenes, coef):
    """Produce the 16 complete color response fields seen by the fitter."""
    x = np.stack(
        [pixels.drawing(0, task.menu.frame[i], task.indices[i])[1] for i in scenes]
    )
    return x, x @ coef


def fit_shard(out, shard):
    from ..field import fit

    config = field_control.locked()
    with (out / f"game-{shard}.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(WEIGHTS)
        for task, head, scenes, coef in panel(shard):
            values = [""] * len(field_study.COEF)
            if len(scenes) == COUNT:
                w = fit(*training(task, scenes, coef), seed=task.seed, **config)
                require(np.isfinite(w).all(), "nonfinite export")
                values = w.ravel().tolist()
            writer.writerow([*head, *values])
            f.flush()


def read_exports(folder, shards):
    paths = (
        [folder / f"game-{i}.csv" for i in range(SHARDS)]
        if shards
        else [folder / "game-weights.csv"]
    )
    table = []
    for p in paths:
        with p.open() as file:
            reader = csv.reader(file)
            require(next(reader) == WEIGHTS, "wrong export columns")
            table.extend(reader)
    return table


def metrics(task, w):
    if w is None:
        return 0, 0, 0.0, 0, 0, 0, 0, 0
    goal = pixels.filters(task.effect)[0]
    g, spill = pixels.readings(task.test, w, goal)
    raw = pixels.passing(g, spill)
    gray, x = pixels.drawing(2, 0, 0)
    off = pixels.render(gray, x, w, 0)
    on = pixels.render(gray, x, w, 1)
    half = pixels.render(gray, x, w, 0.5)
    require(
        off.tobytes() == np.repeat(gray, 3, axis=1).tobytes()
        and np.allclose(2 * (half - off), on - off, rtol=0, atol=1e-12),
        "bad OFF or half strength",
    )
    return (
        *field_study.verdict(task, w, task.effect),
        int(raw.sum()),
        int((spill > pixels.SPILL_LIMIT).sum()),
    )


def report(rows):
    cells = {}
    for i, (c, e) in enumerate(CELLS):
        arms = {}
        for arm in ARMS:
            group = [
                r
                for r in rows
                if r["condition"] == c and r["effect"] == e and r["arm"] == arm
            ]
            require(
                [r["seed"] for r in group]
                == list(range(680000 + 1000 * i, 680000 + 1000 * i + N)),
                "trial order",
            )
            arms[arm] = {
                "incomplete": sum(r["teachers"] < COUNT for r in group),
                **{
                    k: sum(r[k] for r in group)
                    for k in (
                        "nominal",
                        "working",
                        "wrong",
                        "scenes",
                        "damage",
                        "raw_scenes",
                        "raw_damage",
                    )
                },
            }
        cells[c + "/" + e] = arms

    def values(arm, field):
        return np.array([r[field] for r in rows if r["arm"] == arm]).reshape(
            len(CELLS), N
        )

    def compare(other):
        both = (values("breadth", "teachers") == COUNT) & (
            values(other, "teachers") == COUNT
        )
        diff = values("breadth", "nominal") - values(other, "nominal")
        split = {}
        for name, mask in (("both_filled", both), ("other", ~both)):
            split[name] = {
                "requests": int(mask.sum()),
                "wins": int((diff[mask] > 0).sum()),
                "losses": int((diff[mask] < 0).sum()),
            }
        return {
            "raw": paired(diff),
            "raw_by_completion": split,
            "calibrated": paired(
                values("breadth", "working") - values(other, "working")
            ),
        }

    clean = values("clean", "nominal").sum(axis=1).min() >= 23
    wrong = sum(r["wrong"] for r in rows)
    comparisons = {a: compare(a) for a in ("balanced", "retry")}
    diff = values("breadth", "nominal") - values("balanced", "nominal")
    gate = (
        clean
        and wrong == 0
        and diff.mean() >= 0.05
        and diff.mean(1).min() >= -0.05
        and comparisons["balanced"]["raw"]["interval_pp"][0] > 0
    )
    return {
        "cells": cells,
        "breadth_against": comparisons,
        "qualified": bool(clean and wrong == 0),
        "gate": bool(gate),
    }


def evaluate(out, source, *, shards=False):
    saved = read_exports(source, shards)
    results = {"stock": [], "fast": []}
    for (task, head, scenes, coef), stored in zip(panel(), saved, strict=True):
        require(
            len(stored) == len(WEIGHTS) and stored[: len(HEAD)] == list(map(str, head)),
            "mismatched selection or trial",
        )
        coeff = stored[len(HEAD) :]
        if len(scenes) < COUNT:
            require(not any(coeff), "fit on incomplete request")
            weights = {"stock": None, "fast": None}
        else:
            w = np.asarray(coeff, dtype=float).reshape(13, 3)
            require(np.isfinite(w).all(), "nonfinite weights")
            weights = {"stock": w, "fast": pixels.fit(task.gram[scenes], coef)}
        for learner, w in weights.items():
            results[learner].append(
                dict(zip(OUTCOMES, [learner, *head, *metrics(task, w)], strict=True))
            )
    with (out / "game-weights.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(WEIGHTS)
        writer.writerows(saved)
    with (out / "game.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=OUTCOMES, lineterminator="\n")
        writer.writeheader()
        for group in results.values():
            writer.writerows(group)
    study.dump(
        out / "game.json", {key: report(group) for key, group in results.items()}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--shard", type=int, choices=range(SHARDS))
    parser.add_argument("--source", type=Path, default=s.DATA)
    parser.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "fit":
        if args.shard is None:
            parser.error("Specify --shard")
        fit_shard(args.out, args.shard)
    else:
        evaluate(args.out, args.source, shards=args.combine)
