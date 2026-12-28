"""Predict the paired texture effect using only the first bank of photographs."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..summarize import paired
from . import (
    amplitude,
    geometry,
    simulate,
    stock,
    texture_game,
    textures,
)
from . import strength_forecast as forecast

FILE = "texture-predictions.json"
MODELS = forecast.MODELS
COLUMNS = ("original", "texture")


def prediction(source, first):
    reference = archive.read(source / "color-test.json")["source"]
    check = geometry.bank(first, "test", reference)
    for e in pixels.EFFECTS:
        goal = pixels.filters(e)[0]
        require(
            ((goal * (check @ goal)).sum((-1, -2)) > 1e-12).all(),
            "empty development target",
        )
    history = forecast.library(source)
    new = textures.moments(textures.locked(source))
    rows = []
    for t, head, ids, coef in amplitude.panel(source=source):
        if head[3] != "upper":
            continue
        row = {"request": head[:3], "selection": head[-1]}
        for name, gram, scenes in (
            ("original", t.gram, ids),
            ("texture", new, np.arange(len(ids))),
        ):
            panel = replace(t, gram=gram, test=check)
            raw = simulate.evaluate(panel, scenes, coef, dev=True)[0]
            hits = forecast.hits(panel, scenes, coef, history[t.effect])
            row[name] = [raw, *hits]
        rows.append(row)
    return {"reference": reference["receipt"], "predictions": rows}


def estimate(actual, expected):
    require(
        actual.shape == expected.shape == (320, 2)
        and np.isin(actual, [0, 1]).all()
        and np.isfinite(expected).all()
        and np.all((expected >= 0) & (expected <= 1)),
        "unmatched texture comparison",
    )

    def change(a):
        return a[:, 1] - a[:, 0]

    delta = change(actual) - change(expected)
    error = paired(delta.reshape(len(stock.CELLS), amplitude.N))
    lo, hi = error["interval_pp"]
    return {
        "expected_working": expected.sum(0).tolist(),
        "prediction_pp": float(change(expected).mean() * 100),
        "game_minus_estimate": error,
        "by_effect": {
            e: float(100 * delta[[q[1] == e for q in amplitude.tasks()]].mean())
            for e in pixels.EFFECTS
        },
        "within_five_points": lo > -5 and hi < 5,
        "brier": float(((expected - actual) ** 2).mean()),
    }


def evaluate(source):
    images = geometry.banks(source)
    guesses = archive.read(source / FILE)
    require(
        guesses["reference"]
        == archive.read(source / "color-test.json")["source"]["receipt"],
        "different bank",
    )
    keys = list(amplitude.tasks())
    rows = guesses["predictions"]
    require([tuple(r["request"]) for r in rows] == keys, "different requests")
    data = []
    for tag, trials in [
        (amplitude.TAG, amplitude.panel),
        (texture_game.TAG, texture_game.panel),
    ]:
        selected = []
        weights = stock.read_exports(source, False, tag)
        for t, h, answers in stock.fitted(weights, trials(source=source)):
            if h[3] == "upper":
                row = rows[len(selected)]
                require(
                    h[:3] == row["request"] and h[-1] == row["selection"],
                    "different teachers",
                )
                selected.append(
                    geometry.decisions(images["heldout"], answers["stock"], t.effect)[1]
                )
        data.append(selected)
    actual = np.array(data).T
    base = archive.read(source / "texture.json")["stock"]["heldout"]["upper"]
    require(
        actual.sum(0).tolist() == [base["before"], base["after"]],
        "different texture score",
    )
    expected = np.array([[r[k] for k in COLUMNS] for r in rows]) / [1, 80, 24]
    results = {
        name: estimate(actual, expected[:, :, i]) for i, name in enumerate(MODELS)
    }
    matched = results["matched"]
    return {
        "models": results,
        "actual": actual.sum(0).tolist(),
        "difference_pp": base["difference_pp"],
        "passes": matched["within_five_points"]
        and matched["brier"] < results["raw"]["brier"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("predict", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--cache", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "predict":
        bank = (
            geometry.extract(args.cache, ("test",))
            if args.cache
            else archive.read(args.source / geometry.FILE)
        )
        study.dump(args.out / FILE, prediction(args.source, bank["test"]))
    else:
        study.dump(args.out / "texture-forecast.json", evaluate(args.source))
