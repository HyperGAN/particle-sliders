"""Buy one subject at a time and let a ranked subset define the direction."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, policy, study
from ..archive import require
from ..policy import COUNT
from . import (
    agreement,
    breadth,
    collect,
    consensus,
    menu,
    middle,
    retry,
    saving,
    simulate,
    stock,
)

FLOORS = (16, 20, 24, 28, 32)
LOCK = "stream-dev.json"
RULE = consensus.Rule(0, 0.75, 1)


def buy(order, start, acquire, *, floor, max_renders=96, required=COUNT):
    """Ask for the next neutral only if another start is still needed."""
    require(
        type(required) is int
        and required in (4, 6, 8, 10, 12, COUNT)
        and type(floor) is int
        and (floor in FLOORS if required == COUNT else floor == required)
        and type(max_renders) is int
        and 2 * floor <= max_renders <= 96,
        "bad minimum number of starts or render cap",
    )
    paid = np.zeros((32, menu.ACTIONS), dtype=bool)
    first, second = saving.attempts(paid, order)
    valid = 0
    failed = []
    n = 0
    for i, k in enumerate(first):
        if (i >= floor and valid >= required) or i + paid.sum() + 2 > max_renders:
            break
        n += 1
        if not start(i):
            continue
        paid[i, k] = True
        if acquire(i, int(k)):
            valid += 1
        else:
            failed.append(i)
    if n == 32:
        for i in failed:
            if valid >= required or n + paid.sum() == max_renders:
                break
            k = int(second[i])
            paid[i, k] = True
            valid += int(acquire(i, k))
    require(n >= floor and n + paid.sum() <= max_renders, "incorrect purchases")
    return paid[:n]


def direction(pairs, rank, ids, *, method="top", seed=None):
    """Return positions in the chosen 16, not scene or prompt IDs."""
    require(len(ids) == COUNT and len(set(ids)) == COUNT, "need 16 selected pairs")
    if method == "all":
        return np.arange(COUNT)
    if method == "random":
        require(seed is not None, "missing seed")
        return np.random.default_rng([seed, 930]).choice(COUNT, 6, replace=False)
    require(method in ("top", "review"), "unknown direction rule")
    scores = policy.scores(pairs.pool, rank.selector(), pairs.adjustment(rank))
    by_id = dict(zip(pairs.keys.flat, scores.flat, strict=True))
    values = np.array([by_id.get(i, -np.inf) for i in ids])
    require(np.isfinite(values).all(), "unknown teacher")
    if method == "review":
        grades = dict(zip(pairs.keys.flat, pairs.checks.flat, strict=True))
        accepted = np.array([grades[i] == 1 for i in ids])
        return np.lexsort((-values, ~accepted))[:6]
    return np.argsort(-values, kind="stable")[:6]


def run(
    start,
    edit,
    *,
    seed,
    floor=None,
    max_renders=96,
    actions=None,
    prefer_review=False,
    scale_on_direction=False,
):
    """Use collect.Neutral and collect.Edit, paying even for rejected renders.

    The common map is learned on the 16 chosen pairs. Six supply its
    direction, all 16 normally determine its length. To prefer a clear
    edit with an absent OFF, set prefer_review. To take the strength
    from the six as well, set scale_on_direction. If there are fewer
    than 16 teachers, return the partial collection and no common map.
    """
    require(
        type(prefer_review) is bool and type(scale_on_direction) is bool,
        "invalid direction controls",
    )
    if floor is None:
        floor = locked()
    inputs = collect.Purchases(start, edit)
    paid = buy(
        collect.prompts(seed, actions),
        inputs.open,
        inputs.acquire,
        floor=floor,
        max_renders=max_renders,
    )
    gram = inputs.gram()
    rank = agreement.ranks()[1]
    pairs = agreement.paid(
        breadth.prefix(inputs.table, len(paid)),
        paid,
        gram,
        inputs.products(),
        study.locked()[1],
        admitted=paid.any(1),
    )
    ids = pairs.pick(rank)
    chosen = tuple(divmod(int(k), menu.ACTIONS) for k in ids)
    common, selected, limited = None, (), False
    if len(ids) == COUNT:
        pos = direction(pairs, rank, ids, method="review" if prefer_review else "top")
        selected = tuple(chosen[i] for i in pos)
        w, limit = consensus.scaled(
            gram[ids // menu.ACTIONS],
            np.stack([inputs.cross[k] for k in chosen]),
            [RULE],
            direction=pos,
            scale_on_direction=scale_on_direction,
        )
        common, limited = w[0], bool(limit[0])
    return collect.Collection(
        tuple(inputs.bought),
        chosen,
        common,
        tuple(inputs.cross),
        len(paid),
        selected,
        limited,
    )


def paid_pairs(t, table, mask, scoring):
    """Use only the charged prefix, even for measuring the distance between edits."""
    n = len(mask)
    prefix = breadth.prefix(table, n)
    i, k = np.nonzero(mask & prefix.valid)
    return agreement.paid(prefix, mask, t.gram[:n], t.gram[i] @ t.coef[i, k], scoring)


def purchase(t, table, floor, cap=96, *, required=COUNT):
    return buy(
        retry.schedule(32, t.seed),
        lambda i: True,
        lambda i, k: table.valid[i, k],
        floor=floor,
        max_renders=cap,
        required=required,
    )


def target(t, ids, pairs, rank, method, *, scale_on_direction=False):
    scenes, coef = simulate.teachers(t, ids)
    if len(ids) < COUNT:
        return coef, [], False
    g = t.gram[scenes]
    pos = direction(pairs, rank, ids, method=method, seed=t.seed)
    w, limited = consensus.scaled(
        g, g @ coef, [RULE], direction=pos, scale_on_direction=scale_on_direction
    )
    return np.broadcast_to(w[0], coef.shape), ids[pos].tolist(), bool(limited[0])


def trial(t, pairs, rank, method):
    ids = pairs.pick(rank)
    coef, _, limited = target(t, ids, pairs, rank, method)
    hit, scenes = simulate.evaluate(t, ids // menu.ACTIONS, coef, dev=True)
    return [int(len(ids) == COUNT), hit, scenes, int(limited)]


def screen(data):
    options = []
    for floor in FLOORS:
        cells = data[str(floor)]
        good = cells["targeted"]
        if (
            good["working"] >= 0.98 * 320
            and min(good["by_cell"]) >= 30
            and cells["coarse"]["working"] >= 0.9 * 320
        ):
            options.append((good["renders"], floor))
    return min(options)[1] if options else None


def develop():
    scoring, rank = study.locked()[1], agreement.ranks()[1]
    totals = {
        f: {r: np.zeros((len(stock.CELLS), 5), dtype=int) for r in saving.READERS}
        for f in FLOORS
    }
    capped = {m: np.zeros(4, dtype=int) for m in ("all", "top")}
    for c, e, seed in middle.tasks(True):
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        j = stock.CELLS.index((c, e))
        for reader in saving.READERS:
            table = saving.view(t, reader)
            if reader == "targeted":
                mask = purchase(t, table, 32, 64)
                pairs = paid_pairs(t, table, mask, scoring)
                for method, result in capped.items():
                    result += trial(t, pairs, rank, method)
            for floor in FLOORS:
                mask = purchase(t, table, floor)
                pairs = paid_pairs(t, table, mask, scoring)
                totals[floor][reader][j] += [
                    *trial(t, pairs, rank, "top"),
                    len(mask) + mask.sum(),
                ]

    def summary(x):
        return dict(
            zip(
                ("complete", "working", "passing_scenes", "limited"),
                x[:4].tolist(),
                strict=True,
            )
        )

    rows = {
        str(f): {
            r: dict(
                summary(a.sum(0)), renders=int(a[:, 4].sum()), by_cell=a[:, 1].tolist()
            )
            for r, a in m.items()
        }
        for f, m in totals.items()
    }
    return {
        "strict64": {k: summary(a) for k, a in capped.items()},
        "floors": rows,
        "choice": screen(rows),
    }


def locked(source=simulate.DATA):
    result = archive.read(source / LOCK)
    choice = screen(result["floors"])
    require(choice is not None and choice == result["choice"], "no matching floor")
    return choice


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    study.dump(args.out / LOCK, develop())
