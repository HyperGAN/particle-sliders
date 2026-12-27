"""Choose how to aggregate a reviewed cluster using only development draws."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from . import (
    agreement,
    geometry,
    modes,
    region,
    region_game,
    simulate,
    stream,
    textures,
)

N = 32


def answer(value):
    require(
        isinstance(value, (int, float, np.integer, np.floating, np.bool_))
        and value in (0, 1),
        "need a binary location verdict",
    )
    return bool(value)


def ask(t, mask, answers, *, protect_minority=False, limit=5):
    i, k = np.nonzero(mask & t.menu.valid[: len(mask)])
    paid = dict(zip(zip(i, k, strict=True), t.gram[i] @ t.coef[i, k], strict=True))
    # The ranking receives intensities, never the answer sheet.
    table = replace(t.menu, review=np.zeros_like(t.menu.review))
    return modes.survey(
        table,
        mask,
        t.gram,
        paid,
        lambda j, a: answer(answers[j, a]),
        protect_minority=protect_minority,
        limit=limit,
    )


def full(t, mask):
    # Same full review rule as the preceding seven-arm comparison.
    paid = t.menu.valid[: len(mask)] & mask
    require(
        np.isin(t.menu.review[: len(mask)][paid], [0, 1]).all(), "need binary grades"
    )
    scoring, rank = study.locked()[1], agreement.ranks()[1]
    return next(v for v in region.choices(t, mask, scoring, rank) if v[0] == "six")


def fast(boards, effect, gram, w):
    if w is None:
        return region_game.score(boards, effect, None)
    coef = np.broadcast_to(w, (len(gram), *w.shape))
    return region_game.score(boards, effect, pixels.fit(gram, coef))


def develop(source):
    panel = archive.read(source / geometry.FILE)["test"]
    first = geometry.bank(
        panel, "test", archive.read(source / "color-test.json")["source"]
    )
    inputs = textures.moments(textures.locked(source))
    bank = region.photos(source)
    totals = np.zeros(
        (len(modes.GRID) + 1, len(region.CELLS), len(region_game.METRICS)),
        dtype=np.int64,
    )
    charges = []
    for j, (c, e) in enumerate(region.CELLS):
        for i in range(N):
            seed = 1010000 + 1000 * j + i
            t = region.draw(bank, c, e, seed)
            mask = stream.purchase(t, t.menu, 24)
            boards = (region.drawings(seed), first)
            selected = ask(t, mask, t.menu.review)
            options = [selected.estimate(r)[1] for r in modes.GRID] + [full(t, mask)[3]]
            totals[:, j] += np.array([fast(boards, e, inputs, w) for w in options])
            grades = int(np.count_nonzero(t.menu.valid[: len(mask)] & mask))
            charges.append([int(len(mask) + mask.sum()), len(selected.answers), grades])
    return select(totals, np.array(charges))


def select(totals, charges):
    require(
        totals.shape
        == (len(modes.GRID) + 1, len(region.CELLS), len(region_game.METRICS))
        and charges.shape == (N * len(region.CELLS), 3)
        and np.all(
            (charges[:, 1] >= 0)
            & (charges[:, 1] <= 5)
            & (charges[:, 1] <= charges[:, 2])
        ),
        "wrong partition experiment",
    )

    def row(k):
        values = dict(zip(region_game.METRICS, totals[k].sum(0).tolist(), strict=True))
        return {
            "rule": list(modes.GRID[k]) if k < len(modes.GRID) else "full",
            **values,
            "score": values["joint"] - 2 * values["wrong"],
            "joint_by_cell": totals[k, :, 2].tolist(),
            "wrong_by_cell": totals[k, :, 3].tolist(),
        }

    candidates = [row(i) for i in range(len(modes.GRID))]
    baseline = row(len(candidates))
    best = max(
        candidates,
        key=lambda x: (
            x["score"],
            -x["wrong"],
            x["drawing_scenes"] + x["photo_scenes"],
        ),
    )
    renders, queries, all_reviews = charges.sum(0).tolist()
    return {
        "draws": len(charges),
        "renders": renders,
        "queried": queries,
        "all_reviews": all_reviews,
        "queries_histogram": np.bincount(charges[:, 1], minlength=6).tolist(),
        "candidates": candidates,
        "baseline": baseline,
        "rule": best["rule"],
        "advance": best["joint"] >= baseline["joint"] and 3 * queries <= all_reviews,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    result = develop(args.source)
    study.dump(args.out / modes.LOCK, result)
    print(result["rule"], result["advance"])
