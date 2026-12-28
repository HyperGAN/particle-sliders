"""Measure ink recognition and preservation on the same 64 blinded photographs."""

import argparse
from pathlib import Path

from .. import study
from ..archive import require
from ..summarize import paired
from . import pen_review as review
from . import pen_trial as trial
from . import simulate

CONTROL = ("off", "mono")
BENCHMARKS = ("paired", "authored", "prior", "neutral", "balanced", "first", "tone")
RIDGE = ("wide-ridge", "paired-ridge")
GROUPS = ("objects", "animals", "landscapes", "built")


def grouped(v):
    require(v.shape == (64,), "need 64 paired subjects")
    return v.reshape(16, 4).T


def contrast(a, b):
    change = grouped(a.astype(int) - b.astype(int))
    return {**paired(change), "groups": list(map(int, change.sum(1)))}


def decisions(x):
    require(x.shape == (64, 3, 3), "need three complete ink ballots on every photo")
    style = x[..., 0] == 2
    same = x[..., 1] == 1
    good = x[..., 2] == 1
    one = style & same & good

    def majority(v):
        return v.sum(1) >= 2

    useful = majority(one)
    by = grouped(useful).sum(1)
    return useful, {
        **review.count(x),
        "clear_majority": int(majority(style).sum()),
        "same_majority": int(majority(same).sum()),
        "intact_majority": int(majority(good).sum()),
        "joint": int(useful.sum()),
        "groups": list(map(int, by)),
        "passed": bool(useful.sum() >= 52 and by.min() >= 8),
    }


def evaluate(answers):
    require(set(answers) == {"wide", *BENCHMARKS, *CONTROL, *RIDGE}, "missing ink arm")
    binary = {}
    counts = {}
    for name, x in answers.items():
        binary[name], counts[name] = decisions(x)
    valid = all(counts[k]["joint"] <= 2 for k in CONTROL)
    absolute = valid and counts["wide"]["passed"]
    tests = {}
    for a in BENCHMARKS:
        v = contrast(binary["wide"], binary[a])
        tests[a] = {
            **v,
            "qualified": absolute
            and v["wins"] - v["losses"] >= 8
            and v["interval_pp"][0] > 0
            and min(v["groups"]) >= -2,
        }
    fast = contrast(binary[RIDGE[0]], binary[RIDGE[1]])
    error = grouped(
        binary["wide"].astype(int)
        - binary["paired"]
        - binary[RIDGE[0]]
        + binary[RIDGE[1]]
    )
    diff = paired(error)
    lo, hi = diff["interval_pp"]
    return {
        "groups": list(GROUPS),
        "counts": counts,
        "controls": valid,
        "wide_useful": absolute,
        "comparisons": tests,
        "better_than_raw": tests["paired"]["qualified"],
        "added_value": all(
            tests[key]["qualified"] for key in ("authored", "prior", "neutral")
        ),
        "ridge": {
            "prediction": fast,
            "game_minus_prediction": diff,
            "within_five_points": lo > -5 and hi < 5,
            "wide_game_vs_ridge": contrast(binary["wide"], binary["wide-ridge"]),
            "paired_game_vs_ridge": contrast(binary["paired"], binary["paired-ridge"]),
        },
    }


def report(source):
    return {
        "selection": review.locked(source),
        "failed_fits": trial.exports(source)["failed"],
        "unique": len(review.catalog(source, trial.TEST)),
        **evaluate(review.answers(source, trial.TEST)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    study.dump(args.out / "pen.json", report(args.source))
