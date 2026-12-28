"""Repeat the exploratory price comparison before the nine-question extension."""

import argparse
from pathlib import Path

import numpy as np

from .. import study
from ..archive import require
from . import (
    graded,
    mode_game,
    modes,
    placement,
    recovery_game,
    region,
    simulate,
    stream,
    teaching,
)


def explore(t, effect, photos, errors):
    first = None
    rows = {}
    boards = (region.drawings(t.seed), photos)
    for n in placement.STAGES:
        mask = stream.purchase(t, t.menu, n, required=n)
        i, k = np.nonzero(mask & t.menu.valid[: len(mask)])
        inputs = dict(
            zip(zip(i, k, strict=True), t.gram[i] @ t.coef[i, k], strict=True)
        )
        g = graded.prepare(t.menu, mask, t.gram, inputs, False, required=n)
        require(
            len(g.ids) == n and g.partition is not None, "unexpected development draw"
        )
        # The original sweep truncated the vote at the largest affordable odd count.
        labels, centrality = g.partition
        tally = [0, 0]
        cap = min(n - 1, 9)
        for count, j in enumerate(modes.questions(labels, centrality)[:cap], 1):
            tally[int(labels[j]) ^ int(not t.menu.review.flat[g.ids[j]])] += 1
            # Exploration spent the remaining votes even if an early
            # majority would have sufficed. Match that expense too.
            if count == cap or abs(tally[1] - tally[0]) >= 3:
                break
        side = int(tally[1] > tally[0])
        w = placement.estimate(g, side)[1]
        fast, pilot = recovery_game.predict(boards, effect, w, errors)
        rows[n] = [fast, pilot / 2, len(mask) + int(mask.sum()), count]
        if first is None and (placement.represented(g) or n == 16):
            first = n
    return np.array([*rows.values(), rows[first]])


def develop(source):
    bank = region.photos(source)
    photos = mode_game.first(source)
    design = teaching.locked(source)
    totals = np.zeros((len(placement.STAGES) + 1, 4))
    for j, (c, e) in enumerate(region.CELLS):
        errors = design.errors(e, False)
        for i in range(96):
            t = region.draw(bank, c, e, 2480000 + 1000 * j + i)
            totals += explore(t, e, photos, errors)
    return {
        "requests": 96 * len(region.CELLS),
        "columns": ["direct", "two_errors", "renders", "questions"],
        "rows": dict(
            zip((*map(str, placement.STAGES), "both"), totals.tolist(), strict=True)
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    study.dump(a.out / "placement-dev.json", develop(a.source))
