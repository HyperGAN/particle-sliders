"""Measure the same decoder filters on both photo banks with independent targets."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from . import color, presets, readout, render, simulate, standards, votes
from . import shade_trial as trial
from .collections_review import FOLDS

DOSES = (0.0, 0.5, 1.0, 1.5)
METHODS = (*trial.ARMS, "preset", "exact")
FORECAST = "shade-fast.json"


def before(source):
    """Use the locked plans and old presets before any new parameter export."""
    maps = presets.locked(source)
    result = {
        (case.effect, case.target, "direct"): w
        for split in (trial.PAID, trial.CONTROL)
        for case, w in trial.design(trial.locked(source, split))
    }
    for e in trial.NAMES:
        result[e, "preset", "direct"] = maps[trial.family(e), "direct"]
    return result


def fast(source):
    gram = standards.bank(archive.read(source / "color-test.json"), "test")
    estimates = before(source)
    answer = {}
    for e in trial.NAMES:
        goal = estimates[e, "exact", "direct"]
        rows = {}
        for arm in METHODS:
            w = estimates[e, arm, "direct"]
            rows[arm] = None
            if goal is not None and w is not None:
                rows[arm] = color.summary(
                    pixels.passing(*pixels.readings(gram, w, goal))
                )
        answer[e] = rows
    return answer


def ordered(weights, goals, e):
    for a in METHODS:
        for k in presets.METHODS:
            yield f"{a}/{k}", weights[e, a, k]
    yield "crossed_reference", goals[trial.other(e)]
    if goals[e] is not None:
        for v in DOSES:
            yield f"dose/{v}", goals[e] * v


def exports(source):
    weights = {**trial.paid(source), **trial.fitted(source, trial.CONTROL)}
    return from_weights(weights)


def from_weights(weights):
    goals = {e: weights[e, "exact", "direct"] for e in trial.NAMES}
    selected = {}
    for e in trial.NAMES:
        for name, w in ordered(weights, goals, e):
            if goals[e] is not None and w is not None:
                selected[f"{e}/{name}"] = e, w
    return weights, {k: v for k, v in goals.items() if v is not None}, selected


def paths(root, fold, study_name="shade"):
    return (
        root / f"{study_name}-{fold}-test.json",
        root / f"{study_name}-{fold}-visible.csv",
    )


def measure(out, source, cache, fold):
    _, goals, selected = exports(source)
    measure_panel(out, cache, fold, goals, selected)


def measure_panel(out, cache, fold, goals, selected, study_name="shade"):
    panel, values = standards.observe(cache, fold, goals, selected)
    panel["receipt"] = readout.receipt(selected, goals, values, panel)
    info, path = paths(out, fold, study_name)
    study.dump(info, panel)
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(readout.MOMENTS)
        for key, measurements in values.items():
            for i, pair in zip(render.FOLDS[fold], measurements, strict=True):
                writer.writerow([key, i, *pair])


def replay(source, fold, goals, selected, study_name="shade"):
    info, path = paths(source, fold, study_name)
    panel = archive.read(info)
    prior = archive.read(source / FOLDS[fold])
    require(panel["source"] == prior["source"], "different photo bank")
    gram = standards.bank(panel, fold)
    require(np.array_equal(gram, standards.bank(prior, fold)), "different pixels")
    records = iter(votes.records(path, readout.MOMENTS))
    values = {}
    for key in selected:
        pairs = []
        for i in render.FOLDS[fold]:
            row = next(records, [])
            require(row[:2] == [key, str(i)], "wrong shade or missing photograph")
            pairs.append(list(map(int, row[2:])))
        values[key] = pairs
    require(
        next(records, None) is None
        and panel.pop("receipt") == readout.receipt(selected, goals, values, panel),
        "extra or incorrect visible responses",
    )
    return gram, {
        key: standards.visible(panel, e, values[key])
        for key, (e, _) in selected.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=(*FOLDS, "fast"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--cache", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == "fast":
        study.dump(a.out / FORECAST, fast(a.source))
    elif a.cache:
        measure(a.out, a.source, a.cache, a.stage)
    else:
        p.error("need image cache")
