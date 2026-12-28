"""Check the price, the errors and the basis dependence of coefficient deletion."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from . import (
    breadth,
    few_readout,
    geometry,
    menu,
    recovery,
    simulate,
    sparse,
    stock,
)
from . import recovery_readout as rr
from . import sparse_game as game

PAIRS = (
    ("eight", "reference"),
    ("six", "reference"),
    ("six", "eight"),
    ("twelve", "reference"),
    ("eight", "twelve"),
    ("eight", "plain"),
    ("ungraded", "eight"),
)
PRICES = {
    "eight/reference": 25,
    "six/reference": 40,
    "six/eight": 20,
    "eight/twelve": 25,
}


def price_review(data, ledger):
    result = few_readout.summarize(data, ledger, arms=game.ARMS, pairs=PAIRS)
    tests, counts = result["tests"], result["counts"]
    for k, trial in tests.items():
        a, b = k.split("/")
        allowed = trial["controls"] and counts[a]["max_grades"] <= 4
        trial["cleared_gain"] = allowed and trial["gain"]
        trial["saved"] = (
            k in PRICES
            and allowed
            and trial["preserved"]
            and 100 * counts[a]["renders"] <= (100 - PRICES[k]) * counts[b]["renders"]
        )
    primary = tests["eight/reference"]["saved"]
    skip = tests["ungraded/eight"]
    result["decisions"] = {
        "eight": primary,
        "six_vs_reference": primary and tests["six/reference"]["saved"],
        "six_vs_eight": primary and tests["six/eight"]["saved"],
        "skip_review": primary
        and skip["controls"]
        and skip["preserved"]
        and counts["ungraded"]["grades"] == 0,
    }
    return result


def failure(boards, e, w):
    """Which single requirement, if any, independently vetoed this request?"""
    if w is None:
        return "short", 0
    flags = np.ones(4, bool)
    goal = pixels.filters(e)[0]
    for gram in boards:
        # Flat inputs that leave no room for this edit count against every check.
        valid = (goal * (gram @ goal)).sum((-1, -2)) > 1e-12
        gain, spill = np.zeros(len(gram)), np.full(len(gram), np.inf)
        gain[valid], spill[valid] = pixels.readings(gram[valid], w, goal)
        strength = np.abs(gain - 1) <= pixels.GAIN_TOLERANCE
        clean = spill <= pixels.SPILL_LIMIT
        flags &= [
            simulate.works(mask)
            for mask in (strength, clean, strength & clean, strength & (spill <= 0.10))
        ]
    a, b, both, strict = flags
    verdict = (
        "pass"
        if both
        else {
            (True, True): "intersection",
            (True, False): "spill",
            (False, True): "dose",
            (False, False): "both",
        }[a, b]
    )
    return verdict, int(strict)


def rotate(gram, w, q):
    raw = q.T @ w
    require(
        np.allclose(q @ raw, w, rtol=0, atol=1e-12), "basis did not preserve the map"
    )
    return q @ sparse.prune(q.T @ gram @ q, raw)


def checked(rows, trials, photos, diagnostics, bases):
    q, _ = np.linalg.qr(np.random.default_rng(42).normal(size=(13, 13)))
    previous = None
    for (job, row, g), saved in zip(trials, rows, strict=True):
        _, head, _, coef = job
        c, e, seed, a = head[:4]
        panels = (g, photos)
        if row["reuse"]:
            require(
                previous is not None
                and previous[:3] == saved[:3]
                and previous[3] == row["reuse"] == "eight"
                and a == "ungraded"
                and previous[6:] == saved[6:],
                "changed a reused export",
            )
        previous = saved
        direct = None if coef is None else coef[0]
        learned = None if coef is None else np.asarray(saved[6:], float).reshape(13, 3)
        for name, w in (("direct", direct), ("game", learned)):
            key, strict = failure(panels, e, w)
            tally = diagnostics[name][a]
            tally[key] += 1
            tally["strict"] += strict
        if a == "plain":
            t = simulate.draw(e, c, seed, n=breadth.STREAM)
            ids = np.fromstring(row["selected"], sep=" ", dtype=int) // menu.ACTIONS
            h = t.gram[ids].mean(0)
            goal = pixels.filters(e)[0]
            maps = {
                "exact": sparse.prune(h, goal),
                "exact_rotated": rotate(h, goal, q),
                "rotated": None if direct is None else rotate(h, direct, q),
            }
            for key, w in maps.items():
                bases[key].append(recovery.score(panels, e, w))
        yield job, row, g


def evaluate(out, source, parts=None):
    raw = stock.read_exports(parts or source, parts is not None, game.TAG)
    photos = geometry.bank(
        archive.read(source / rr.FILE),
        rr.FOLD,
        archive.read(source / "subjects-test.json")["source"],
    )
    diagnostics = {key: {a: Counter() for a in game.ARMS} for key in ("direct", "game")}
    bases = {key: [] for key in ("exact", "exact_rotated", "rotated")}
    trials = checked(raw, game.checked(source), photos, diagnostics, bases)
    full, ledger, direct = rr.replay(
        out, source, parts, game.TAG, {game.TAG: game.ARMS}, trials
    )
    shape = (len(stock.CELLS), game.few_game.N, len(rr.METRICS))

    def reshape(x):
        return {a: np.asarray(v).reshape(shape) for a, v in x.items()}

    trained = reshape(full[game.TAG])
    supplied = reshape(direct[game.TAG])
    log = ledger[game.TAG]
    result = {
        "game": price_review(trained, log),
        "direct": price_review(supplied, log),
        "accuracy": few_readout.forecasts(trained, log, pairs=PAIRS),
        "errors": {
            k: {a: dict(x) for a, x in vals.items()} for k, vals in diagnostics.items()
        },
        "reused": sum(bool(r["reuse"]) for r in log["ungraded"]),
    }
    for k, errors in diagnostics.items():
        for a, row in errors.items():
            require(
                row["pass"] == result[k]["counts"][a]["joint"]
                and row["strict"] <= row["pass"]
                and sum(row.values()) - row["strict"] == shape[0] * shape[1],
                "inconsistent joint outcome",
            )
    rotated = reshape(bases)
    result["basis"] = {
        "counts": {
            a: dict(zip(rr.METRICS, map(int, v.sum((0, 1))), strict=True))
            for a, v in rotated.items()
        },
        "contrast": {
            f"{a}/{b}": rr.contrast(rotated[a], supplied[b], recovery.REGULAR)
            for a, b in (
                ("rotated", "plain"),
                ("rotated", "eight"),
                ("exact", "clean"),
                ("exact_rotated", "clean"),
            )
        },
    }
    result["direct_minus_game"] = {
        a: rr.contrast(supplied[a], trained[a], recovery.REGULAR) for a in game.ARMS
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    parser.add_argument("--parts", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    study.dump(args.out / "sparse.json", evaluate(args.out, args.source, args.parts))
