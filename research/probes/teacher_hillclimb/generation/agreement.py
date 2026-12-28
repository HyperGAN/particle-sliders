"""Check whether a rendered edit resembles edits on unrelated training scenes."""

import argparse
import csv
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..policy import COUNT, TREATMENTS, Pool, Rule, choose
from . import breadth
from . import simulate as s

ARMS = ("clean", "original", "scores", "shuffled", "agreement")
GRID = {
    "match": (0.0, 0.25, 0.5, 1.0, 2.0, 4.0),
    "grade": (0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0),
    "power": (0.0, 0.5, 1.0, 2.0),
    "coverage": (0.0, 0.1, 0.25, 0.5, 1.0),
}
EXTRA = {
    "direction": (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
    "length": (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0),
}


@dataclass(frozen=True)
class Rank:
    match: float = 1.0
    grade: float = 0.25
    power: float = 1.0
    coverage: float = 0.5
    direction: float = 0.0
    length: float = 0.0

    def selector(self):
        return Rule(
            absolute=1.0,
            quality_power=self.power,
            match=self.match,
            coverage=self.coverage,
            review=1.0,
        )


@dataclass(frozen=True)
class Pairs:
    """Compact paid table with padding only for the original 3-column interface."""

    pool: Pool
    checks: np.ndarray
    keys: np.ndarray
    # Per valid cell, its distance to a leave-one-scene-out reference.
    gaps: np.ndarray

    def adjustment(self, rank):
        return self.checks * rank.grade - self.gaps @ np.array(
            [rank.direction, rank.length]
        )

    def pick(self, rank):
        choices = choose(self.pool, rank.selector(), self.adjustment(rank))
        ids = self.keys.ravel()[choices]
        require((ids >= 0).all(), "chose padding")
        return ids

    def shuffle(self, seed):
        rng = np.random.default_rng([seed, 1095])
        shuffled = self.gaps.copy()
        shuffled[self.pool.valid] = rng.permutation(shuffled[self.pool.valid])
        return replace(self, gaps=shuffled)


def gaps(gram, scene, cross, reference):
    """Each cross-product is X.T @ (positive - neutral) for one valid paid pair.

    Use the mean neutral Gram matrix as an inner-product metric, so response
    distance refers to pixels, independent of how correlated the taps are.
    """
    require(len(scene) == len(cross) == len(reference), "different observations")
    require(len(set(scene[reference])) == int(reference.sum()), "duplicate references")
    if reference.sum() < COUNT:
        return np.zeros((len(scene), 2))
    eye = np.eye(gram.shape[-1])
    w = np.linalg.solve(gram[scene] + 0.001 * eye, cross)
    metric = gram.mean(0)
    try:
        transform = np.linalg.cholesky(metric + 1e-12 * eye).T
    except np.linalg.LinAlgError:
        # On a large pixel grid the fixed increment can round to zero.
        # A repeated feature is redundant, but its pixel metric is still valid.
        scale = max(1.0, np.trace(metric))
        eps = 4 * np.finfo(float).eps * scale
        transform = np.linalg.cholesky(metric + eps * eye).T
    z = (transform @ w).reshape(len(scene), -1)
    amplitude = np.maximum(1e-12, np.linalg.norm(z, axis=1))
    unit = z / amplitude[:, None]
    # One reference per selected scene. A competing edit of that scene
    # also loses the reference, so it cannot simply match its own sibling.
    other = scene[:, None] != scene[reference][None, :]
    center = other.astype(float) @ unit[reference]
    center /= np.maximum(1e-12, np.linalg.norm(center, axis=1, keepdims=True))
    scale = np.nanmedian(np.where(other, amplitude[reference], np.nan), axis=1)
    return np.stack(
        (np.linalg.norm(unit - center, axis=1), np.abs(np.log(amplitude / scale))),
        axis=1,
    )


def paid(table, mask, gram, cross, rule, *, admitted=None):
    """Package visible measurements. Cross products follow row-major valid order."""
    if admitted is None:
        admitted = np.ones(len(mask), dtype=bool)
    require(
        mask.shape == table.valid.shape
        and mask.dtype == bool
        and admitted.dtype == bool
        and np.array_equal(mask.any(1), admitted)
        and (mask.sum(1) <= 3).all(),
        "need one to three per admitted scene",
    )
    n = len(mask)
    keys = np.full((n, TREATMENTS), -1, dtype=int)
    positions = np.arange(TREATMENTS)[None, :] < mask.sum(1, keepdims=True)
    keys[positions] = np.flatnonzero(mask)

    def observed(data):
        out = np.zeros_like(keys, dtype=data.dtype)
        out[positions] = data[mask]
        return out

    p = Pool(
        table.frame,
        table.off,
        observed(table.on),
        observed(table.quality),
        observed(table.matched),
        observed(table.valid),
    )
    checks = observed(table.review)
    reference = choose(p, rule, checks)
    indices = np.flatnonzero(p.valid)
    diff = np.zeros((*keys.shape, 2))
    diff[p.valid] = gaps(
        gram, indices // TREATMENTS, cross, np.isin(indices, reference)
    )
    return Pairs(p, checks, keys, diff)


def prepare(t, plan, rule, *, coarse=False):
    table = breadth.prefix(t.menu, plan.starts)
    if coarse:
        table = replace(table, review=np.digitize(table.on, [0.23, 0.75]) / 2)
    ids, mask = breadth.collect(table, plan, rule, t.seed)
    scenes, cols = np.nonzero(mask & table.valid)
    # Sufficient statistics for the RGB images, checked against direct
    # rendering in test_agreement. No oracle features enter the ranker.
    cross = t.gram[scenes] @ t.coef[scenes, cols]
    pairs = paid(table, mask, t.gram[: len(mask)], cross, rule)
    require(np.array_equal(ids, pairs.pick(Rank())), "different baseline")
    return pairs


def tasks(dev):
    for i, c in enumerate(s.CONDITIONS):
        for j, e in enumerate(s.pixels.EFFECTS):
            start = (690000 if dev else 700000) + 1000 * (2 * i + j)
            for k in range(32 if dev else s.N):
                yield c, e, start + k


def search(samples, first, axes):
    trace = []

    @lru_cache(None)
    def score(rank):
        wins = scenes = 0
        for t, pairs in samples:
            a, b = s.evaluate(t, *s.teachers(t, pairs.pick(rank)), dev=True)
            wins += a
            scenes += b
        trace.append({"rank": asdict(rank), "working": wins, "passing": scenes})
        return wins, scenes

    path = [first]
    while True:
        base = path[-1]
        moves = [replace(base, **{k: v}) for k, values in axes.items() for v in values]
        winner = max([base, *moves], key=score)
        if winner == base:
            return {
                "rule": asdict(base),
                "path": [asdict(x) for x in path],
                "trace": trace,
            }
        path.append(winner)


def develop():
    rule = study.locked()[1]
    plan = breadth.locked()
    samples = []
    for c, e, seed in tasks(True):
        t = s.draw(e, c, seed, n=breadth.STREAM)
        samples.append((t, prepare(t, plan, rule)))
    simple = search(samples, Rank(), GRID)
    full = search(samples, Rank(**simple["rule"]), {**GRID, **EXTRA})
    return {"requests": len(samples), "scores": simple, "agreement": full}


def ranks():
    lock = archive.read(s.DATA / "agreement.json")
    return Rank(**lock["scores"]["rule"]), Rank(**lock["agreement"]["rule"])


def selections(pairs, scores, full, seed):
    return {
        "clean": None,
        "original": pairs.pick(Rank()),
        "scores": pairs.pick(scores),
        "shuffled": pairs.shuffle(seed).pick(full),
        "agreement": pairs.pick(full),
    }


def summarize(rows):
    output = s.summarize(
        rows,
        arms=ARMS,
        reference="original",
        expected=tasks(False),
        subsets={
            "primary": slice(10),
            "stable": slice(6),
            "null": slice(6, 8),
            "reversal": slice(8, 10),
        },
    )
    comparisons = output["tests"]["primary"]["raw"]
    output["increment_over_scores"] = all(
        comparisons[k]["interval_pp"][0] > 0 for k in ("scores", "shuffled")
    )
    return output


def confirm(out, *, coarse):
    rule = study.locked()[1]
    plan = breadth.locked()
    scores, full = ranks()
    rows = []
    cols = ["condition", "effect", "seed", "arm", *s.METRICS]
    for c, e, seed in tasks(False):
        t = s.draw(e, c, seed, n=breadth.STREAM)
        pairs = prepare(t, plan, rule, coarse=coarse)
        for arm, ids in selections(pairs, scores, full, seed).items():
            r = [c, e, seed, arm, *s.evaluate(t, *s.teachers(t, ids))]
            rows.append(dict(zip(cols, r, strict=True)))
    name = "agreement-coarse" if coarse else "agreement-test"
    with (out / f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    study.dump(out / f"{name}.json", summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["dev", "test", "coarse"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "dev":
        study.dump(args.out / "agreement.json", develop())
    else:
        confirm(args.out, coarse=args.stage == "coarse")
