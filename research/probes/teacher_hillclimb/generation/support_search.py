"""Search for a direction estimator on 240 paired development draws."""

import argparse
from pathlib import Path

import numpy as np

from .. import pixels, study
from ..archive import require
from . import accent as acc
from . import (
    breadth,
    few_pairs,
    few_search,
    mode_game,
    simulate,
    stock,
    support,
    teaching,
)

FILE = "support-dev.json"
CHOICE = "whole/fit/old/whole/0.95"


def tests(boards, p, t, v, errors):
    """Score all maps on a batch of scenes, testing both strengths when a tint is present."""
    weight = np.concatenate([v] + [v + e for e in errors])
    joint = np.ones(len(weight), bool)
    both = joint.copy()

    def passing(ok):
        y = ok.reshape(len(weight), 4, 16).sum(2)
        return (y.sum(1) >= 52) & (y.min(1) >= 8)

    for gram in boards:
        goal = p + t
        good = pixels.passing(*few_search.batch_readings(gram, weight, goal, (1,)))
        joint &= passing(good)
        if np.any(t):
            left, right = gram @ p, gram @ t
            xx, xy, yy = (
                (p * left).sum((-1, -2)),
                (p * right).sum((-1, -2)),
                (t * right).sum((-1, -2)),
            )
            den = xx * yy - xy * xy
            use = (xx > 1e-12) & (yy > 1e-12) & (den > 1e-12 * xx * yy)
            den = np.where(use, den, 1)
            flat = weight.reshape(len(weight), -1)
            q, r = flat @ left.reshape(64, -1).T, flat @ right.reshape(64, -1).T
            first = (q * yy - r * xy) / den
            second = (r * xx - q * xy) / den
            both &= passing(
                good & use & (np.abs(first - 1) <= 0.25) & (np.abs(second - 1) <= 0.25)
            )
    require(len(errors) == 2, "expected two earlier errors")
    n = len(v)

    def forecast(ok):
        return 2 * ok[:n].astype(int), ok.reshape(-1, n)[1:].sum(0)

    return np.stack([*forecast(joint), *forecast(both)], axis=1)


def options(g, pos):
    """Read only the chosen examples, the eight products and their neutral energies."""
    _, a, _ = few_pairs.estimate(g, pos, acc.RULE)
    gram = g.gram.mean(0)
    yield "protected", acc.protect(gram, a, acc.evidence(g, pos))
    yield "plain", a
    _, raw, norm = support.components(g, pos)
    anchor = np.median(raw[pos], axis=0)
    main = np.linalg.norm(anchor, axis=1)
    main = main >= 0.5 * main.max()
    proj = (raw[:, main] * anchor[main]).sum((-1, -2)) / np.sum(anchor[main] ** 2)
    proj = np.maximum(proj, 0.15)
    for measure in ["whole", "main"]:
        amp = norm if measure == "whole" else proj
        rel = raw[pos] / amp[pos, None, None]
        avg = np.mean(rel, axis=0)
        med = np.median(rel, axis=0)
        least = (raw[pos] * amp[pos, None, None]).sum(axis=0) / (amp[pos] ** 2).sum()
        disp = np.linalg.norm(
            np.median(np.abs(rel - med), axis=0), axis=1
        ) / np.maximum(1e-9, np.linalg.norm(med, axis=1))
        spread = np.median(np.linalg.norm(rel - med, axis=2), axis=0) / np.maximum(
            1e-9, np.linalg.norm(med, axis=1)
        )
        for name, center in [("median", med), ("mean", avg), ("fit", least)]:
            big, resp, size = acc.contributions(gram, center)
            gap = resp / size
            for k, keep in [
                ("old", big | (gap >= 0.2) | ((gap >= 0.10) & (disp <= 0.25))),
                ("weak", big | ((gap >= 0.025) & (disp <= 0.25))),
                ("all", big | ((gap >= 0.0) & (disp <= 0.20))),
                ("small", big | ((gap >= 0.04) & (spread <= 0.2))),
                ("less", big | ((gap >= 0.06) & (spread <= 0.3))),
                ("threshold", big | (gap > 0.07)),
                ("broad", big | (gap > 0.15) | ((gap >= 0.035) & (disp <= 0.23))),
                ("ratio", big | (gap > 0.19) | ((gap >= 0.04) & (spread <= 0.24))),
            ]:
                v = center * keep[:, None]
                for scale in ["whole", "main"]:
                    if scale == "whole":
                        s = np.quantile(norm, 0.875) / acc.length(gram, v)
                    else:
                        s = np.quantile(proj, 0.875) * np.sqrt(
                            np.sum(anchor[main] ** 2) / np.sum(v[main] ** 2)
                        )
                    for factor in (0.9, 0.95, 1.0):
                        yield f"{measure}/{name}/{k}/{scale}/{factor}", v * (factor * s)


def develop(source):
    prior = teaching.locked(source)
    images = mode_game.first(source)
    totals = None
    clips = [0, 0]
    for j, (condition, effect) in enumerate(stock.CELLS):
        primary = pixels.filters(effect)[0]
        for i in range(24):
            t = simulate.draw(
                effect, condition, 2010000 + j * 1000 + i, n=breadth.STREAM
            )
            variant, goal = acc.compound(t)
            for kind, (task, extra) in enumerate(
                ((t, np.zeros_like(primary)), (variant, goal - primary))
            ):
                _, groups, pos, _ = few_pairs.draw(task, 8, source=source)
                labels, weights = zip(*options(groups, pos), strict=True)
                if totals is None:
                    names = labels
                    require(len(set(names)) == len(names) == 290, "incomplete sweep")
                    totals = np.zeros((2, len(names), 4), int)
                require(labels == names, "inconsistent candidates")
                _, w, limited = support.estimate(groups, pos)
                clips[kind] += int(limited)
                trial = (
                    support.estimate(groups, pos, bounded=False)[1] if limited else w
                )
                require(
                    np.array_equal(weights[names.index(CHOICE)], trial),
                    "proposal changed",
                )
                totals[kind] += tests(
                    (task.test, images),
                    primary,
                    extra,
                    np.array(weights),
                    prior.errors(effect, False) * 0.95,
                )
    score = totals[0, :, :2].sum(1) + totals[1].sum(1)
    best = 2 + int(np.argmax(score[2:]))
    require(names[best] == CHOICE, "development winner changed")
    return {
        "requests": 240,
        "chosen": names[best],
        "clips_on_replay": clips,
        "columns": [
            "ordinary",
            "ordinary_errors",
            "tinted",
            "tinted_errors",
            "separate",
            "separate_errors",
        ],
        "rows": [
            {
                "rule": name,
                "scores": [v / 2 for v in [*totals[0, k, :2], *totals[1, k]]],
                "sum": float(score[k] / 2),
            }
            for k, name in enumerate(names)
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    study.dump(a.out / FILE, develop(a.source))
