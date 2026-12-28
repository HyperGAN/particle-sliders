"""Test whether the same images show both the primary effect and the requested tint."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..summarize import paired
from . import (
    accent,
    accent_game,
    breadth,
    few_pairs,
    geometry,
    simulate,
    sparse_game,
    stock,
    votes,
)
from . import recovery_readout as rr
from .staged_readout import SHAPE


def strengths(gram, primary, tint, w):
    """Regress onto both RGB changes jointly, allowing correlation on the subject."""

    def dot(a, b):
        return (a * (gram @ b)).sum(axis=(-1, -2))

    xx, yy, xy = dot(primary, primary), dot(tint, tint), dot(primary, tint)
    u, v = dot(primary, w), dot(tint, w)
    det = xx * yy - xy * xy
    usable = (xx > 1e-12) & (yy > 1e-12) & (det > 1e-12 * xx * yy)
    denom = np.where(usable, det, 1)
    return usable, (u * yy - v * xy) / denom, (v * xx - u * xy) / denom


def decisions(gram, primary, tint, w):
    """Keep the original 52/64 and 8/16 tests. Apply the three conditions per image."""
    valid, first, second = strengths(gram, primary, tint, w)
    goal = primary + tint
    visible = (goal * (gram @ goal)).sum(axis=(-1, -2)) > 1e-12
    combined = np.zeros(len(gram), bool)
    combined[visible] = pixels.passing(*pixels.readings(gram[visible], w, goal))
    both = valid & combined & (abs(first - 1) <= 0.25) & (abs(second - 1) <= 0.25)
    return (
        int(simulate.works(combined)),
        int(simulate.works(both)),
        int((~(valid & visible)).sum()),
    )


def depends_on_singleton(row, source):
    """Did the tint survive solely because of the small-dispersion exception?"""
    c, e, seed = row["condition"], row["effect"], int(row["seed"])
    t = simulate.draw(e, c, seed, n=breadth.STREAM)
    modified, _ = accent.compound(t)
    _, groups, positions, _ = few_pairs.draw(modified, 8, source=source)
    direction, w, _ = few_pairs.estimate(groups, positions, accent.RULE)
    require(
        len(positions) == 1 and str(direction[0]) == row["direction"],
        "changed singleton",
    )
    big, response, size = accent.contributions(groups.gram.mean(0), w)
    i = 0 if e == "prismatic" else 1
    require(accent.evidence(groups, positions)[i] == 0, "single example has dispersion")
    return bool(not big[i] and 0.1 * size <= response[i] < 0.2 * size)


def summary(results):
    result = {}
    for name, rows in results.items():
        scores = {a: np.array(v).reshape(SHAPE) for a, v in rows.items()}
        result[name] = {
            "counts": {
                e: {
                    a: int(s[[k == e for _, k in stock.CELLS]].sum())
                    for a, s in scores.items()
                }
                for e in pixels.EFFECTS
            },
            "joint": {a: int(s.sum()) for a, s in scores.items()},
            "protected_over": {
                a: paired(scores["protected"] - scores[a]) for a in ("eight", "plain")
            },
        }
    return result


def evaluate(source, trained):
    photos = geometry.bank(
        archive.read(source / rr.FILE),
        rr.FOLD,
        archive.read(source / "subjects-test.json")["source"],
    )
    jobs = accent_game.checked(source)
    if trained:
        stored = iter(stock.read_exports(source, False, accent_game.TAG))
        answers = iter(votes.records(source / "accent.csv", [*stock.HEAD, *rr.METRICS]))
    results = {k: {a: [] for a in accent_game.ARMS[1:]} for k in ("combined", "both")}
    singleton = {}
    unusable = 0
    requests = iter(sparse_game.tasks())
    for job, row, drawings in jobs:
        _, head, _, coef = job
        c, e, seed, arm = head[:4]
        if trained:
            ((_, _, maps),) = stock.fitted([next(stored)], [job])
            w = maps["stock"]
            record = next(answers)
            require(record[:6] == list(map(str, head)), "changed game order")
        else:
            w = None if coef is None else coef[0]
        if arm == "ordinary":
            continue
        first = pixels.filters(e)[0]
        extra = accent.tint(e, seed)[0]
        boards = drawings, photos
        if arm == "clean":
            require((c, e, seed) == next(requests), "different request")
            current = seed
            for gram in boards:
                _, pass_both, missing = decisions(gram, first, extra, first + extra)
                unusable += missing
                require(
                    pass_both
                    and all(
                        not decisions(gram, first, extra, x)[1] for x in (first, extra)
                    ),
                    "invalid omission control",
                )
        require(current == seed, "unpaired estimates")
        if arm == "protected" and len(row["direction"].split()) == 1:
            singleton[str(seed)] = depends_on_singleton(row, source)
        scores = (
            [
                min(pair)
                for pair in zip(
                    *(decisions(g, first, extra, w)[:2] for g in boards), strict=True
                )
            ]
            if w is not None
            else [0, 0]
        )
        if trained:
            require(scores[0] == int(record[8]), "combined endpoint changed")
        for name, score in zip(results, scores, strict=True):
            results[name][arm].append(score)
    require(next(requests, None) is None, "missing requests")
    if trained:
        require(
            next(stored, None) is None and next(answers, None) is None, "extra attempts"
        )
    return {
        "singleton_exception": singleton,
        "unusable_images": unusable,
        **summary(results),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--trained", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    name = "game" if a.trained else "direct"
    study.dump(a.out / f"accent-parts-{name}.json", evaluate(a.source, a.trained))
