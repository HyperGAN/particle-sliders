"""Verify 1× answers by rendering every drawing. Check clipped 8-bit output separately."""

import argparse
from collections import Counter, defaultdict
from functools import cache
from itertools import chain
from pathlib import Path

import numpy as np

from .. import pixels, study
from ..archive import require
from ..policy import COUNT
from . import (
    amplitude,
    bridge,
    consensus_game,
    economize,
    factorial,
    middle_game,
    release,
    rescue_game,
    six,
    stock,
    stream_game,
    texture_game,
    votes,
)
from .simulate import DATA, works


def displayed(image):
    return np.rint(255 * image.clip(0, 1))


@cache
def drawing(frame, i):
    gray, x = pixels.drawing(2, frame, i)
    off = displayed(gray)
    requested = x @ np.stack([pixels.filters(e)[0] for e in pixels.EFFECTS])
    target = np.stack([requested, displayed(gray + requested) - off])
    return gray, x, off, target, (target * target).sum(axis=(-2, -1))


@cache
def indices(seed):
    rng = np.random.default_rng(seed)
    for _ in range(4):
        rng.choice(96, 6, replace=False)  # calibration
    return [(f, int(i)) for f in range(4) for i in rng.choice(96, 16, replace=False)]


def render(task, w):
    """Axes are precision, requested effect, and test drawing."""
    if w is None:
        return np.zeros((2, 2, 64), dtype=bool)
    require(w.shape == (13, 3) and np.isfinite(w).all(), "invalid response")
    check = np.empty((2, 2, 64), dtype=bool)
    for j, key in enumerate(indices(task.seed)):
        require(np.array_equal(task.test[j], pixels.scene(2, *key)[0]), "wrong drawing")
        gray, x, off, goal, energy = drawing(*key)
        on = gray + x @ w
        change = np.stack([on - gray, displayed(on) - off])[:, None]
        dose = np.einsum("...ij,...ij->...", change, goal) / energy
        error = change - dose[..., None, None] * goal
        spill = np.sqrt(np.einsum("...ij,...ij->...", error, error) / energy)
        check[:, :, j] = pixels.passing(dose, spill)
    return check if task.effect == pixels.EFFECTS[0] else check[:, ::-1]


def columns(tag):
    return stock.columns(
        tag
        in (
            consensus_game.TRIALS,
            middle_game.TRIALS,
            factorial.TAG,
            release.TAG,
            amplitude.TAG,
            texture_game.TAG,
            texture_game.INITIAL,
            stream_game.TAG,
            six.TAG,
        )
    )


def audit(source, tag, trials):
    """Replay only the exported game weights. Keep a record of every verdict change."""
    names = columns(tag)
    rows = votes.records(source / f"{tag}.csv", names)
    log = (dict(zip(names, r, strict=True)) for r in rows if r[0] != "fast")
    saved = stock.read_exports(source, False, tag)
    totals = defaultdict(Counter)
    changes = []
    for (task, head, _, _), weight, row in zip(trials, saved, log, strict=True):
        require(
            weight[: len(head)] == list(map(str, head)) == [row[k] for k in stock.HEAD]
            and row["learner"] == ("packed" if tag == "packed" else "stock"),
            "unmatched response",
        )
        coeff = weight[len(head) :]
        complete = head[4] == COUNT
        require(len(coeff) == 39 and (complete or not any(coeff)), "invalid export")
        w = np.array(coeff, float).reshape(13, 3) if complete else None
        (raw, wrong), (visible, other) = render(task, w)
        before, after, bad = map(int, map(works, (raw, visible, wrong)))
        require(
            before == int(row["nominal"])
            and raw.sum() == int(row["raw_scenes"])
            and bad == int(row.get("wrong_1x", bad)),
            "rendered verdict differs from stored 1× score",
        )
        totals[head[3]].update(
            {
                "attempts": 1,
                "complete": int(complete),
                "raw": before,
                "displayed": after,
                "gained": int(after > before),
                "lost": int(after < before),
                "wrong": bad,
                "wrong_displayed": int(works(other)),
                "different_scenes": int((raw != visible).sum()),
            }
        )
        if after != before:
            changes.append([*head[:4], int(raw.sum()), int(visible.sum())])
    return {"counts": dict(totals), "changes": changes}


def studies():
    yield "game", stock.panel()
    yield "ranking", stock.panel(supplement=True)
    yield "budget", economize.panel()
    yield rescue_game.TAG, rescue_game.panel()
    yield "packed", chain(bridge.panel(), bridge.panel(extra=True))
    yield consensus_game.TRIALS, consensus_game.panel()
    yield middle_game.TRIALS, middle_game.panel()
    yield factorial.TAG, factorial.panel()
    yield release.TAG, release.panel()
    yield amplitude.TAG, amplitude.panel()
    yield texture_game.TAG, texture_game.panel()
    yield texture_game.INITIAL, texture_game.panel(initial=True)
    yield stream_game.TAG, stream_game.panel()
    yield six.TAG, six.panel()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=DATA)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for tag, panel in studies():
        study.dump(args.out / f"pixels-{tag}.json", audit(args.source, tag, panel))
