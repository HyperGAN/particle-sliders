"""Use explicit ink and paper colors to make a print or teach it to the game."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from . import color, equalize, palette, shade_measure, simulate
from . import shade_trial as trial

COLORS = {
    "rust": ("983B24", "FAF1DC"),
    "gold": ("D4971A", "FAF1DC"),
    "chocolate": ("482516", "F6E9D1"),
    "peach": ("EFA580", "FFFFFF"),
    "cobalt": ("123EA6", "FFFFFF"),
    "turquoise": ("007E7E", "FFFFFF"),
    "midnight": ("102043", "DDECF9"),
    "sky": ("7FC3E8", "FFFFFF"),
}
PLAN = "swatch-plan.json"
WEIGHTS = "swatch-parameters.csv"
REPORT = "swatch.json"
DIGEST = "7d4d11d054c60600f6718efe8a4512423f30b922ca8b0d5504fbb4217b4597cd"


def curve(ink, paper):
    """Convert two RGB hex strings into the residual for an affine duotone."""
    colors = []
    for text in (ink, paper):
        value = text.removeprefix("#")
        require(
            len(value) == 6 and set(value.lower()) <= set("0123456789abcdef"),
            "need six hex digits per color",
        )
        colors.append(np.frombuffer(bytes.fromhex(value), dtype=np.uint8) / 255.0)
    low, high = colors
    if palette.luma(low) > 0.35:
        low = low * (0.35 / palette.luma(low))
    require(palette.luma(high) > palette.luma(low), "need lighter paper than ink")
    return np.vstack([np.outer(palette.LUMA, high - low) - np.eye(3), low])


def center_map(w, level):
    """Center the training inputs on the target hue at unchanged brightness."""
    chroma = w - (w @ palette.LUMA)[:, None]
    gray = np.vstack([np.outer(palette.LUMA, np.ones(3)) - np.eye(3), np.zeros(3)])
    for fraction in (1.0, 0.5, 0.0):
        center = gray + fraction * (chroma - gray)
        _, _, tiles = equalize.patches(center, level)
        if tiles.min() >= 0 and tiles.max() <= 1:
            return center, fraction
    raise ValueError("no in-range training colors")


def chart(w, level):
    return equalize.fields(center_map(w, level)[0], level)


def plan(source):
    require(tuple(COLORS) == trial.NAMES, "different color requests")
    level = equalize.locked(source)
    return {
        "level": level,
        "config": equalize.budget(source),
        "rows": [
            {
                "effect": e,
                "arm": "swatch",
                "ink": ink,
                "paper": paper,
                "weight": curve(ink, paper).tolist(),
                "chart_chroma": center_map(curve(ink, paper), level)[1],
                "seed": 1950000 + i,
            }
            for i, (e, (ink, paper)) in enumerate(COLORS.items())
        ],
    }


def locked(source):
    path = source / PLAN
    record = plan(source)
    require(
        archive.digest(path.read_bytes()) == DIGEST and archive.read(path) == record,
        "different ink or paper",
    )
    return record


def fitted(source):
    return trial.read_plan(source / WEIGHTS, locked(source))


def exports(source):
    weights = fitted(source)
    goals = {e: weights[e, "swatch", "direct"] for e in trial.NAMES}
    measured = {}
    for e in goals:
        measured[e] = e, weights[e, "swatch", "stock"]
        for factor in (0.0, 0.5, 1.0):
            measured[f"{e}/{factor}"] = e, measured[e][1] * factor
    return goals, measured


def score(source):
    goals, tests = exports(source)
    result = {e: {} for e in goals}
    for fold in shade_measure.FOLDS:
        gram, visible = shade_measure.replay(source, fold, goals, tests, "swatch")
        for e, goal in goals.items():
            _, learned = tests[e]
            raw = color.summary(pixels.passing(*pixels.readings(gram, learned, goal)))
            require(visible[e] == visible[f"{e}/1.0"], "different 1x evaluation")
            require(visible[f"{e}/0.0"]["passing"] == 0, "OFF gave a visible pass")
            result[e][fold] = {
                "raw": raw,
                "display": visible[e],
                "half": visible[f"{e}/0.5"],
                "passed": bool(raw["working"] and visible[e]["working"]),
            }
    return {
        "rows": result,
        "joint": sum(all(row["passed"] for row in d.values()) for d in result.values()),
    }


def compare(source):
    """Offer all three alternatives to the same new swatch on each subject."""
    weights = fitted(source)
    before = trial.paid(source)
    result = {}
    for e in trial.NAMES:
        for arm in ("preset", "all"):
            result[e, arm, "stock"] = before[e, arm, "stock"]
        result[e, "direct", "stock"] = weights[e, "swatch", "direct"]
        result[e, "specific", "stock"] = weights[e, "swatch", "stock"]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "fit", *shade_measure.FOLDS, "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--cache", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.action == "plan":
        study.dump(a.out / PLAN, plan(a.source))
    elif a.action == "fit":
        trial.train_plan(a.out / WEIGHTS, locked(a.source), fields=chart)
    elif a.action == "evaluate":
        study.dump(a.out / REPORT, score(a.source))
    elif a.cache:
        shade_measure.measure_panel(
            a.out, a.cache, a.action, *exports(a.source), "swatch"
        )
    else:
        p.error("need --cache for photographs")
