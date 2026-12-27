"""Four edits with a convincing substitute of the same color on a disjoint area."""

import argparse
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..policy import COUNT
from . import consensus, geometry, menu, render, saving, stream

EFFECTS = ("interior", "rim", "displaced", "background")
PROBABILITY = {"common": 2 / 3, "rare": 1 / 3}
CELLS = tuple(product(PROBABILITY, EFFECTS))
N = 20
ARMS = ("clean", "all", "top", "prefer", "six", "shuffle", "coarse")
SOURCE = "region-photos.json"
PHOTO_DIGEST = "c0463f4ee4a0c9476758d49dbe970b515fc760d539054be54ff17ab4f8d34a04"


def goal(effect):
    # The amounts are fractions of remaining headroom in each pixel.
    w = np.zeros((13, 3))
    amber = np.array([0.82, 0.50, 0.06])
    green = np.array([0.06, 0.80, 0.48])
    if effect == "interior":
        w[4], w[5] = amber, -amber
    elif effect == "rim":
        w[5] = amber
    elif effect == "displaced":
        w[11] = green
    elif effect == "background":
        w[0], w[4], w[11] = green, -green, -green
    else:
        raise ValueError("unknown region")
    return w


def other(effect):
    return EFFECTS[EFFECTS.index(effect) ^ 1]


def energy(gram, w):
    return (w * (gram @ w)).sum((-1, -2))


def extract(cache):
    fold = "confirmation"
    manifest = render.verify_cache(cache, render.requests(fold, ("off",)))
    gram = []
    for i in render.FOLDS[fold]:
        x = geometry.features(render.load(cache, i))
        gram.append((x.T @ x).tolist())
    return {"source": manifest, "gram": gram}


def photos(source):
    require(
        archive.digest((source / SOURCE).read_bytes()) == PHOTO_DIGEST,
        "changed neutrals",
    )
    record = archive.read(source / SOURCE)
    gram = np.asarray(record["gram"])
    require(
        record["source"]["renders"] == 128
        and gram.shape == (128, 13, 13)
        and np.isfinite(gram).all()
        and np.array_equal(gram, gram.transpose(0, 2, 1))
        and np.linalg.eigvalsh(gram).min() >= -1e-8,
        "invalid neutral products",
    )
    return gram


@dataclass(frozen=True)
class Trial:
    seed: int
    menu: menu.Menu
    indices: np.ndarray
    gram: np.ndarray
    coef: np.ndarray
    correct: np.ndarray


def draw(bank, condition, effect, seed):
    rng = np.random.default_rng(seed)
    frame = np.hstack([rng.permutation(4) for _ in range(8)])
    indices = frame.copy()
    for i in range(4):
        indices[frame == i] += 4 * rng.choice(32, 8, replace=False)
    gram = bank[indices]
    shape = (32, menu.ACTIONS)
    correct = rng.random(shape) < PROBABILITY[condition]
    strength = np.clip(
        0.88 + rng.normal(0, 0.08, (32, 1)) + rng.normal(0, 0.16, shape), 0.45, 1.10
    )
    incidental = rng.uniform(0, 0.04, shape)
    target, wrong = goal(effect), goal(other(effect))
    coef = (
        np.where(correct, strength, incidental)[..., None, None] * target
        + np.where(correct, incidental, strength)[..., None, None] * wrong
    )
    coef *= rng.uniform(0.96, 1.04, (*shape, 1, 3))
    main = np.where(
        correct, energy(gram, target)[:, None], energy(gram, wrong)[:, None]
    )
    valid = (rng.random(shape) < 0.80) & (main > 1e-12)
    table = menu.Menu(
        frame,
        np.zeros(32),
        np.clip(strength + rng.normal(0, 0.10, shape), 0.01, 1),
        rng.uniform(0.8, 1, shape),
        rng.uniform(0.8, 1, shape),
        valid,
        (correct ^ (rng.random(shape) < 0.1)).astype(float),
    )
    return Trial(seed, table, indices, gram, coef, correct)


def drawings(seed):
    rng = np.random.default_rng([seed, 951])
    ids = np.hstack([rng.choice(96, 16, replace=False) for _ in range(4)])
    return pixels.bank(2, np.repeat(np.arange(4), 16), ids)[0]


def seen(task, paid, mode):
    if mode == "coarse":
        return saving.view(task, "coarse")
    if mode == "shuffle":
        selected = task.menu.valid[: len(paid)] & paid
        grades = np.zeros_like(task.menu.review)
        rng = np.random.default_rng([task.seed, 952])
        grades[: len(paid)][selected] = rng.permutation(
            task.menu.review[: len(paid)][selected]
        )
        return replace(task.menu, review=grades)
    require(mode == "targeted", "unknown reader")
    return task.menu


def choices(task, mask, scoring, rank):
    for mode, methods in [
        ("targeted", ARMS[1:5]),
        ("shuffle", ["shuffle"]),
        ("coarse", ["coarse"]),
    ]:
        pairs = stream.paid_pairs(task, seen(task, mask, mode), mask, scoring)
        ids = pairs.pick(rank)
        require(
            len(set(ids // menu.ACTIONS)) == len(ids) <= COUNT
            and mask.ravel()[ids].all()
            and task.menu.valid.ravel()[ids].all(),
            "unknown or duplicate teacher",
        )
        for arm in methods:
            if len(ids) < COUNT:
                yield arm, ids, [], None, False
                continue
            method = arm if arm in ("all", "top") else "review"
            pos = stream.direction(pairs, rank, ids, method=method)
            i, k = np.divmod(ids, menu.ACTIONS)
            g = task.gram[i]
            w, limited = consensus.scaled(
                g,
                g @ task.coef[i, k],
                [stream.RULE],
                direction=pos,
                scale_on_direction=arm in ("six", "shuffle", "coarse"),
            )
            yield arm, ids, ids[pos].tolist(), w[0], bool(limited[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    study.dump(args.out / SOURCE, extract(args.cache))
