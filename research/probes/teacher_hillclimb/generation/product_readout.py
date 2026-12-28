"""Compare paired training gains with four frozen forecasts on the same draws."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..policy import COUNT
from ..summarize import paired
from . import (
    few_game,
    product,
    retaught,
    simulate,
    staged_game,
    staged_readout,
    stock,
    votes,
)
from . import recovery_readout as rr

FIXED = tuple(product.PREFIX + a for a in product.ARMS)
METHODS = ("product", "direct", "clean", "pilot")
PRIMARY = ("teaching", "asking", "both")
TESTS = {
    "teaching": ("eight", "fixed_eight"),
    "asking": ("eight", "ungraded"),
    "both": ("eight", "fixed_ungraded"),
    "fixed_asking": ("fixed_eight", "fixed_ungraded"),
    "ungraded_teaching": ("ungraded", "fixed_ungraded"),
    "interaction": ("eight", "fixed_eight", "ungraded", "fixed_ungraded"),
}
STRESS = {"selection": ("agreement", "balanced")}
SHAPE = (len(stock.CELLS), few_game.N)


def eligible(gain, predicted, interval):
    return bool(gain >= 5 and predicted > 0 and interval[0] > -5 and interval[1] < 5)


def by_edit(delta):
    return {
        name: round(float(delta[[e == name for _, e in stock.CELLS]].mean()) * 100, 3)
        for name in pixels.EFFECTS
    }


def change(values, keys):
    a, b, *rest = keys
    result = values[a] - values[b]
    return result - change(values, rest) if rest else result


def error(actual, expected):
    residual = paired(actual - expected)
    predicted = round(float(expected.mean() * 100), 3)
    changed = actual != 0
    right = np.sign(expected) == np.sign(actual)
    return {
        "predicted_pp": predicted,
        "game_minus_prediction": residual,
        "error_by_edit_pp": by_edit(actual - expected),
        "accurate": eligible(
            round(float(actual.mean() * 100), 3), predicted, residual["interval_pp"]
        ),
        "sign_on_changes": int(right[changed].sum()),
        "sign_including_ties": int(right.sum()),
        "false_changes": int((~right & ~changed).sum()),
    }


def individual(trained, predicted):
    delta = trained - predicted
    return {
        "expected": float(predicted.sum()),
        "game_minus_prediction_pp": round(float(delta.mean() * 100), 3),
        "error_by_edit_pp": by_edit(delta),
        "brier": round(float(np.mean(delta**2)), 6),
        "half": int((predicted == 0.5).sum()),
        "false_positive": int(((predicted > 0.5) & (trained == 0)).sum()),
        "false_negative": int(((predicted <= 0.5) & (trained == 1)).sum()),
    }


def summarize(entries, tests, required):
    predictions = {k: {} for k in METHODS}
    joint, counts = {}, {}
    for arm, rows in entries.items():
        require(len(rows) == np.prod(SHAPE), "incomplete outcomes")
        data = np.array([row for _, row in rows], dtype=int).reshape(*SHAPE, 4)
        short = np.array([int(x["teachers"]) < COUNT for x, _ in rows]).reshape(SHAPE)
        hits = data[..., 2]
        require(
            np.isin(data, (0, 1)).all()
            and not data[short].any()
            and np.array_equal(data[..., 0] * data[..., 1], hits),
            "invalid game scores",
        )
        joint[arm] = hits
        stats = {}
        for k in METHODS:
            numbers = np.array([int(x[k]) for x, _ in rows]).reshape(SHAPE)
            prediction = numbers / (1 if k == "direct" else 2)
            require(
                np.isin(prediction, (0, 0.5, 1)).all() and not prediction[short].any(),
                "invalid prediction",
            )
            predictions[k][arm] = prediction
            stats[k] = individual(hits, prediction)
        counts[arm] = {
            **{m: int(data[..., i].sum()) for i, m in enumerate(rr.METRICS)},
            "short": int(short.sum()),
            "by_edit_pp": by_edit(hits),
            "forecasts": stats,
        }

    comparisons = {}
    for key, arms in tests.items():
        actual = change(joint, arms)
        comparisons[key] = {
            "game": paired(actual),
            "game_by_edit_pp": by_edit(actual),
            "forecasts": {
                k: error(actual, change(v, arms)) for k, v in predictions.items()
            },
        }
    return {
        "counts": counts,
        "tests": comparisons,
        "accurate": {
            k: all(comparisons[name]["forecasts"][k]["accurate"] for name in required)
            for k in METHODS
        },
    }


def main_panel(out, source, parts):
    tag = product.TAG
    trained, receipts, estimates = rr.replay(
        out, source, parts, tag, {tag: FIXED}, product.checked(source)
    )
    originals = staged_game.earlier(source)
    adaptive = staged_readout.load_fixed(source, originals, "")
    direct = staged_readout.load_fixed(source, originals, "-estimates")
    data = {a: [] for a in (*FIXED, *product.ARMS)}
    for a, b in zip(FIXED, product.ARMS, strict=True):
        for info, scores, before in zip(
            receipts[tag][a], trained[tag][a], estimates[tag][a], strict=True
        ):
            key = (int(info["seed"]), b)
            saved = originals[key]
            require(
                info["adaptive_selection"] == saved["selection_sha256"]
                and info["adaptive_pilot"] == saved["pilot"]
                and direct[key] == before,
                "changed previous estimate or outcome",
            )
            forecasts = {
                **saved,
                "product": info["adaptive_product"],
                "clean": info["adaptive_clean"],
            }
            data[a].append((info, scores))
            data[b].append((forecasts, adaptive[key]))
    result = summarize(data, TESTS, PRIMARY)
    result["reused"] = sum(bool(row["reuse"]) for row, _ in data[FIXED[1]])
    return result


def stress_panel(source):
    path = source / product.STRESS
    require(
        archive.digest(path.read_bytes()) == product.SECOND,
        "changed stress predictions",
    )
    prior = votes.records(path, product.STRESS_COLUMNS)
    trained = votes.records(source / "retaught.csv", [*stock.HEAD, *rr.METRICS])
    data = {a: [] for a in retaught.ARM_NAMES}
    for row, outcome in zip(prior, trained, strict=True):
        require(row[:6] == outcome[:6], "unpaired stress test")
        info = dict(zip(product.STRESS_COLUMNS, row, strict=True))
        data[info["arm"]].append((info, outcome[6:]))
    return summarize(data, STRESS, STRESS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    study.dump(
        a.out / "product.json",
        {
            "main": main_panel(a.out, a.source, a.parts),
            "stress": stress_panel(a.source),
        },
    )
