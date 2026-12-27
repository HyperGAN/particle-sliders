"""Paired cost and teaching comparisons on fresh requests for four locations."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import study
from ..archive import require
from . import (
    graded,
    mode_game,
    mode_search,
    modes,
    placement,
    product,
    region,
    region_game,
    simulate,
    stock,
    stream,
    teaching,
)
from . import recovery as r
from . import recovery_game as game

TAG = "placement"
PLAN = TAG + "-plan.csv"
FROZEN = "1ca042d9713cdb8522b46a08ec322cdf293e0676891a1ccfca97a8c70edc938c"
ARMS = ("clean", "earlier", "sixteen", "eight", "both", "fixed_both")
N = 125
SIZE = len(ARMS) * len(region.CELLS) * N // stock.SHARDS
COLUMNS = [*game.COLUMNS, "stages", "clean", "product"]


def tasks(shard=None):
    for j, (c, e) in enumerate(region.CELLS):
        for i in range(N):
            idx = (j * N + i) * len(ARMS)
            if shard is None or idx // SIZE == shard:
                yield c, e, 2510000 + 1000 * j + i


def purchase(t, plan):
    view = replace(t.menu, review=np.zeros_like(t.menu.review))
    paid = None

    def buy(n):
        nonlocal paid
        paid = stream.purchase(t, view, n, required=n)
        i, k = np.nonzero(paid & view.valid[: len(paid)])
        products = dict(
            zip(zip(i, k, strict=True), t.gram[i] @ t.coef[i, k], strict=True)
        )
        return graded.prepare(view, paid, t.gram, products, False, required=n)

    def ask(i, k):
        require(paid[i, k] and view.valid[i, k], "asking about an unpaid pair")
        return mode_search.answer(t.menu.review[i, k])

    z = placement.decide(buy, ask, plan)
    item = r.estimate(
        t,
        paid,
        z.groups.ids,
        z.direction,
        z.weight,
        z.limited,
        z.answers,
        required=z.count,
    )
    return item, z.trace


def choices(t, e, source):
    exact = r.Estimate(0, (), (), (), (), region.goal(e))
    answers = {"clean": (exact, ())}
    for arm in placement.PRICES:
        answers[arm] = purchase(t, arm)
    first = answers["earlier"][0]
    later = answers["sixteen"][0]
    require(
        first.record()[:7] == later.record()[:7], "changed 16-pair purchase or reviews"
    )
    # Require the reference to repeat the earlier rule on these new requests.
    mask = stream.purchase(t, t.menu, 16)
    survey = mode_search.ask(t, mask, t.menu.review, protect_minority=True, limit=9)
    ids, w, limited = survey.estimate(modes.locked(source))
    require(
        np.array_equal(survey.ids, first.selected)
        and np.array_equal(ids, first.direction)
        and np.array_equal(w, first.weight)
        and limited == first.limited
        and tuple((survey.ids[i], v) for i, v in survey.answers) == first.checks,
        "different reference estimator",
    )
    for name in ("eight", "both"):
        paid = answers[name][0]
        require(
            paid.starts <= later.starts and set(paid.paid) <= set(later.paid),
            "non-nested purchases",
        )
    answers["fixed_both"] = answers["both"]
    return answers


def jobs(source, shard=None):
    bank = region.photos(source)
    photos = mode_game.first(source)
    design = teaching.locked(source)
    for c, e, seed in tasks(shard):
        t = region.draw(bank, c, e, seed)
        boards = region.drawings(seed), photos
        clean = {
            fix: product.clean_hits(design, boards, e, fix) for fix in (False, True)
        }
        for arm, (item, trace) in choices(t, e, source).items():
            job, meta, drawings = game.lesson(
                design, TAG, c, e, seed, arm, item, boards
            )
            info = dict(zip(game.COLUMNS, meta, strict=True))
            prediction = product.forecast(info, clean[arm == "fixed_both"])
            yield job, [*meta, region_game.encode(trace), *prediction], drawings


def plan(out, source):
    with (out / PLAN).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for _, row, _ in jobs(source):
            writer.writerow(row)


def checked(source, shard=None):
    return game.compare_plan(
        source / PLAN, FROZEN, COLUMNS, SIZE, shard, jobs(source, shard)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "fit", "calibrate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.stage == "plan":
        plan(a.out, a.source)
    elif a.stage == "calibrate":
        study.dump(
            a.out / "placement-calibration.json",
            product.calibrate(a.source, region.EFFECTS),
        )
    elif a.shard is None:
        p.error("need --shard")
    else:
        game.train(a.out, a.shard, TAG, checked(a.source, a.shard))
