"""Replayable full-image check. Torch is only needed for fitting the game."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import confirmation, field_control, pixels, study
from .admission import sequential
from .archive import require
from .policy import COUNT, TREATMENTS
from .summarize import paired

N = 24
SHARDS = 6
ARMS = ("clean", "sequential", "replacement", "review")
HEAD = ["effect", "seed", "arm", "paid_scenes", "teachers", "checks"]
COEF = [f"tap_{i}_{color}" for i in range(13) for color in ("r", "g", "b")]
METRICS = ["working", "scenes", "alpha", "nominal", "damage", "wrong"]


def tasks():
    for j in range(N):
        for i, effect in enumerate(pixels.EFFECTS):
            yield effect, 520000 + 1000 * i + j


def selections(draw):
    """Apply the frozen rules only to proposals paid for by the incumbent."""
    p = draw.pool
    ids, spent = sequential(np.where(p.valid, p.case, -np.inf)[:24])
    prefix = replace(p, valid=p.valid & (np.arange(len(p.frame))[:, None] < spent))
    new, (_, _, _, checks) = confirmation.selected(
        prefix, ids, draw.checks == 1, draw.checks, study.locked()
    )
    return {
        "clean": (None, 0, 0),
        "sequential": (ids, spent, 0),
        "replacement": (new["replacement"], spent, checks),
        "review": (new["review"], spent, checks),
    }


def training(draw, effect, ids):
    if ids is None:
        goal = pixels.filters(effect)[0]
        return np.arange(COUNT), np.broadcast_to(goal, (COUNT, *goal.shape))
    scenes = np.asarray(ids, dtype=int) // TREATMENTS
    require(
        len(set(scenes)) == len(scenes) <= COUNT and draw.pool.valid.ravel()[ids].all(),
        "bad selection",
    )
    return scenes, draw.coef.reshape(-1, 13, 3)[ids]


def maps(draw, scenes, coef):
    """Render the selected responses. Only image pairs reach the fitter."""
    x = np.stack(
        [pixels.drawing(0, draw.pool.frame[i], draw.indices[i])[1] for i in scenes]
    )
    return x, x @ coef


def fit_shard(out, shard):
    from .field import fit

    config = field_control.locked()
    with (out / f"field-{shard}.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow([*HEAD, *COEF])
        for i, (effect, seed) in enumerate(tasks()):
            if i % SHARDS != shard:
                continue
            draw = pixels.prepare(effect, seed)
            for name, (ids, spent, checks) in selections(draw).items():
                scenes, coef = training(draw, effect, ids)
                if len(scenes) < COUNT:
                    values = [""] * len(COEF)
                else:
                    w = fit(*maps(draw, scenes, coef), seed=seed, **config)
                    values = w.ravel().tolist()
                writer.writerow(
                    [effect, seed, name, spent, len(scenes), checks, *values]
                )
                file.flush()


def load(directory):
    table = {}
    for i in range(SHARDS):
        with (directory / f"field-{i}.csv").open() as file:
            rows = csv.DictReader(file)
            require(rows.fieldnames == HEAD + COEF, "wrong field columns")
            for row in rows:
                key = row["effect"], int(row["seed"]), row["arm"]
                require(key not in table, "duplicate export")
                table[key] = row
    require(
        set(table) == {(e, s, a) for e, s in tasks() for a in ARMS},
        "missing or extra exports",
    )
    return table


def verdict(draw, w, effect):
    goal = pixels.filters(effect)[0]
    wrong = field_control.wrong_effect(effect)
    result = pixels.score(draw.calibration, draw.test, w, goal, diagnostics=True)
    other = pixels.score(draw.calibration, draw.test, w, wrong)[0]
    return (*result, other)


def totals(records):
    arms = {}
    delta = []
    for effect in pixels.EFFECTS:
        by_arm = {}
        for a in ARMS:
            group = [r for r in records if r["arm"] == a and r["effect"] == effect]
            require(len(group) == N, "bad field denominator")
            by_arm[a] = np.array([r["working"] for r in group])
            arms.setdefault(effect, {})[a] = {
                **{
                    k: sum(r[k] for r in group)
                    for k in ("working", "nominal", "wrong", "scenes", "damage")
                },
                "incomplete": sum(r["teachers"] < COUNT for r in group),
            }
        delta.append(by_arm["replacement"] - by_arm["sequential"])
    valid = all(
        a["clean"]["working"] >= 23 and not any(v["wrong"] for v in a.values())
        for a in arms.values()
    )
    diff = np.array(delta)
    stats = paired(diff)
    return {
        "effects": arms,
        "paired": stats,
        "qualified": valid,
        "gate": bool(
            valid
            and diff.mean() >= 0.05
            and diff.mean(1).min() >= -0.05
            and stats["interval_pp"][0] > 0
        ),
    }


def evaluate(directory, out):
    """Replay exported weights and the fast fit on the identical request."""
    table = load(directory)
    records = {"stock": [], "fast": []}
    pictures = []
    for effect, seed in tasks():
        draw = pixels.prepare(effect, seed)
        preview = seed % 1000 == 0
        gray, x = pixels.drawing(2, 0, draw.first)
        goal = pixels.filters(effect)[0]
        if preview:
            show = {
                "off": pixels.render(gray, x, goal, 0),
                "goal": pixels.render(gray, x, goal, 1),
            }
            pictures.append(show)
        for name, (ids, spent, checks) in selections(draw).items():
            r = table[effect, seed, name]
            scenes, coef = training(draw, effect, ids)
            require(
                (int(r["paid_scenes"]), int(r["teachers"]), int(r["checks"]))
                == (spent, len(scenes), checks),
                "collection differs",
            )
            if len(scenes) < COUNT:
                require(
                    not any(r[k] for k in COEF), "weights present on failed request"
                )
                fits = {"stock": None, "fast": None}
            else:
                w = np.array([float(r[k]) for k in COEF]).reshape(13, 3)
                require(np.isfinite(w).all(), "invalid exported filter")
                fits = {"stock": w, "fast": pixels.fit(draw.gram[scenes], coef)}
            for learner, w in fits.items():
                values = (
                    verdict(draw, w, effect) if w is not None else (0, 0, 0.0, 0, 0, 0)
                )
                raw = [effect, seed, name, spent, len(scenes), checks, *values]
                records[learner].append(dict(zip(HEAD + METRICS, raw, strict=True)))
                if learner == "stock" and w is not None:
                    off = pixels.render(gray, x, w, 0)
                    on = pixels.render(gray, x, w, values[2])
                    half = pixels.render(gray, x, w, values[2] / 2)
                    require(
                        off.tobytes() == np.repeat(gray, 3, axis=1).tobytes(),
                        "OFF changed",
                    )
                    require(
                        np.allclose(2 * (half - off), on - off, rtol=0, atol=1e-12),
                        "nonlinear dose",
                    )
                    if preview:
                        show[name] = on
    with (out / "field.csv").open("w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=["learner", *HEAD, *METRICS], lineterminator="\n"
        )
        writer.writeheader()
        for learner, group in records.items():
            writer.writerows({"learner": learner, **r} for r in group)
    study.dump(out / "field.json", {k: totals(v) for k, v in records.items()})
    pixels.sheet(
        out / "field.png",
        pictures,
        ("off", "sequential", "replacement", "review", "clean", "goal"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--shard", type=int, choices=range(SHARDS))
    parser.add_argument("--source", type=Path, default=study.DATA)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "fit":
        if args.shard is None:
            parser.error("Specify --shard")
        fit_shard(args.out, args.shard)
    else:
        evaluate(args.source, args.out)
