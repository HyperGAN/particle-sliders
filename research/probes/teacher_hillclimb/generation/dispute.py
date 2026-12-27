"""Prepare one complementary game fit for every two-way decision."""

import argparse
from dataclasses import replace
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .. import archive
from ..archive import require
from ..policy import COUNT
from . import mode_game as game
from . import (
    mode_search,
    modes,
    region,
    region_readout,
    release,
    simulate,
    stock,
    stream,
    texture_game,
    textures,
    votes,
)
from . import region_game as rg

TAG = "dispute"
PLAN = TAG + "-plan.csv"
FROZEN = "bbb1c1bbcd6023decfc87b94e73de046e1941edab3ec6f5e58ff76b32cd6c142"
COLUMNS = [
    *stock.HEAD,
    "first_selection",
    "order",
    "other_group",
    "correct",
    "extended_votes",
    "switched",
    "direction",
    "targets_sha256",
    *rg.METRICS,
]


def bits(row):
    return "".join(str(int(x)) for x in row)


def alternative(t, mask, rule, original, row):
    """Labels verify the trace and price the paths. Only questions pick the group."""
    choice = mode_search.ask(t, mask, t.menu.review, protect_minority=True)
    ids, w, _ = choice.estimate(rule)
    require(
        rg.encode(choice.ids) == row["selected"]
        and rg.encode(ids) == row["direction"]
        and rg.encode(choice.ids[j] for j, _ in choice.answers) == row["inspections"]
        and bits(a for _, a in choice.answers) == row["votes"]
        and np.array_equal(original, w),
        "different five-question policy",
    )
    if not choice.answers:
        return ["", "", "", "", 0, "", ""], None
    membership, central = modes.split(choice.gram, choice.cross)
    order = modes.questions(membership, central)[:9]
    selected = choice.ids[order]
    first = membership[choice.preferred[0]]
    other = membership != first
    complement = replace(choice, preferred=np.flatnonzero(other))
    direction, second, _ = complement.estimate(rule)
    extended = mode_search.ask(t, mask, t.menu.review, protect_minority=True, limit=9)
    changed = not np.array_equal(choice.preferred, extended.preferred)
    after = extended.estimate(rule)
    require(
        np.array_equal(choice.ids, extended.ids)
        and choice.answers == extended.answers[: len(choice.answers)]
        and order[: len(extended.answers)] == [j for j, _ in extended.answers]
        and np.array_equal(after[0], direction if changed else ids)
        and np.array_equal(after[1], second if changed else original),
        "third outcome or different purchase",
    )
    meta = [
        rg.encode(selected),
        bits(other[order]),
        bits(t.correct.ravel()[selected]),
        bits(a for _, a in extended.answers),
        int(changed),
        rg.encode(direction),
        archive.digest(second.astype("<f8").tobytes()),
    ]
    return meta, second


def trials(source, shard=None):
    photos = rg.heldout(source)
    bank = region.photos(source)
    rule = modes.locked(source)
    for (task, head, ids, coef), row, drawings in game.checked(source, shard):
        c, e, seed, arm = head[:4]
        if arm != "minority":
            continue
        t = region.draw(bank, c, e, seed)
        mask = stream.purchase(t, t.menu, 24)
        meta, other = alternative(t, mask, rule, None if coef is None else coef[0], row)
        n = COUNT if other is not None else 0
        target = np.broadcast_to(other, (COUNT, *other.shape)) if n else None
        digest = archive.digest(repr((head, meta)).encode())
        alt = [c, e, seed, TAG, n, digest]
        fast = mode_search.fast((drawings, photos), e, task.gram, other)
        job = (task, alt, np.arange(n), target)
        yield job, list(map(str, [*alt, head[-1], *meta, *fast])), drawings


def checked(source, shard=None):
    require(
        archive.digest((source / PLAN).read_bytes()) == FROZEN, "different voting plan"
    )
    rows = list(votes.records(source / PLAN, COLUMNS))
    require(len(rows) == game.SIZE * stock.SHARDS, "incomplete voting plan")
    if shard is not None:
        rows = rows[shard * game.SIZE : (shard + 1) * game.SIZE]
    for (job, meta, drawings), row in zip(trials(source, shard), rows, strict=True):
        require(meta == row, "different groups, answers or forecast")
        yield job, dict(zip(COLUMNS, row, strict=True)), drawings


def fit(out, source, shard):
    from .. import field

    require(all(version(k) == v for k, v in release.STACK.items()), "different release")
    stock.fit_trials(
        out,
        shard,
        TAG,
        (job for job, _, _ in checked(source, shard)),
        fit=partial(field.fit, release=release.VERSION),
        prepare=partial(texture_game.teaching, textures.locked(source)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("predict", "fit"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "predict":
        region_readout.write(
            args.out / PLAN, COLUMNS, (r for _, r, _ in trials(args.source))
        )
    elif args.shard is None:
        p.error("fit needs --shard")
    else:
        fit(args.out, args.source, args.shard)
