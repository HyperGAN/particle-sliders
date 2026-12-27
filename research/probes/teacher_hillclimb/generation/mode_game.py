"""Freeze paired location choices and fit all four controls and the minority check."""

import argparse
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .. import archive
from ..archive import require
from ..policy import COUNT
from . import (
    geometry,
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

TAG = "modes"
PLAN = TAG + "-plan.csv"
ARMS = ("clean", "full", "direct", "group", "minority")
N = 40
SIZE = N * len(region.CELLS) // stock.SHARDS
COLUMNS = [
    *stock.HEAD,
    "starts",
    "renders",
    "paid",
    "selected",
    "direction",
    "inspections",
    "votes",
    "limited",
    "available_correct",
    "chosen_correct",
    "targets_sha256",
    *rg.METRICS,
]


def tasks(shard=None):
    for j, (c, e) in enumerate(region.CELLS):
        for i in range(N):
            if shard is None or (N * j + i) // SIZE == shard:
                yield c, e, 1020000 + 1000 * j + i


def choices(t, mask, rule):
    _, ids, direction, w, limited = mode_search.full(t, mask)
    eligible = np.flatnonzero(t.menu.valid[: len(mask)] & mask)
    answers = tuple((j, mode_search.answer(t.menu.review.flat[j])) for j in eligible)
    yield "full", ids, direction, w, limited, answers
    for protect in (False, True):
        group = mode_search.ask(t, mask, t.menu.review, protect_minority=protect)
        checks = tuple((group.ids[i], answer) for i, answer in group.answers)
        for arm in ("minority",) if protect else ("direct", "group"):
            chosen, w, limited = group.estimate(rule, grouped=arm != "direct")
            yield arm, group.ids, chosen, w, limited, checks


def first(source):
    path = source / geometry.FILE
    panel = archive.read(path)["test"]
    return geometry.bank(
        panel, "test", archive.read(source / "color-test.json")["source"]
    )


def trials(source, shard=None):
    bank = region.photos(source)
    photos = first(source)
    features = textures.moments(textures.locked(source))
    rule = modes.locked(source)
    for c, e, seed in tasks(shard):
        t = region.draw(bank, c, e, seed)
        mask = stream.purchase(t, t.menu, 24)
        boards = (region.drawings(seed), photos)
        available = t.menu.valid[: len(mask)] & mask
        good = int((t.correct[: len(mask)] & available).sum())
        reference = ("clean", [], [], region.goal(e), False, ())
        options = [reference, *choices(t, mask, rule)]
        require(tuple(r[0] for r in options) == ARMS, "different attempts")
        for arm, ids, selected, w, limited, checks in options:
            clean = arm == "clean"
            n = COUNT if clean else len(ids)
            starts = 0 if clean else len(mask)
            paid = [] if clean else np.flatnonzero(mask)
            observed = [j for j, _ in checks]
            require(
                len(set(observed)) == len(checks)
                and len(set(np.asarray(ids, dtype=int) // mask.shape[1]))
                == len(ids)
                <= COUNT
                and all(available.flat[j] for j in ids)
                and set(selected) <= set(ids)
                and (
                    set(observed) == set(np.flatnonzero(available))
                    if arm == "full"
                    else set(observed) <= set(ids) and len(checks) <= 5
                )
                and (w is not None) == (n == COUNT),
                "invalid review schedule",
            )
            meta = [
                starts,
                starts + len(paid),
                rg.encode(paid),
                rg.encode(ids),
                rg.encode(selected),
                rg.encode(observed),
                "".join(str(int(v)) for _, v in checks),
                int(limited),
                0 if clean else good,
                int(t.correct.ravel()[ids].sum()) if len(ids) else 0,
            ]
            selection = archive.digest(
                repr((meta, t.indices[:starts].tolist())).encode()
            )
            head = [c, e, seed, arm, n, selection]
            digest = archive.digest(w.astype("<f8").tobytes()) if w is not None else ""
            cheap = mode_search.fast(boards, e, features, w)
            coef = np.broadcast_to(w, (COUNT, *w.shape)) if w is not None else None
            job = (rg.Inputs(seed, features), head, np.arange(n), coef)
            yield job, list(map(str, [*head, *meta, digest, *cheap])), boards[0]


def checked(source, shard=None):
    require(
        archive.digest((source / PLAN).read_bytes()) == FROZEN,
        "different grouping plan",
    )
    ordered = list(votes.records(source / PLAN, COLUMNS))
    width = SIZE * len(ARMS)
    require(len(ordered) == stock.SHARDS * width, "incorrect plan length")
    if shard is not None:
        ordered = ordered[shard * width : (shard + 1) * width]
    for (job, meta, drawings), row in zip(trials(source, shard), ordered, strict=True):
        require(row == meta, "different purchase, review, prediction or target")
        yield job, dict(zip(COLUMNS, meta, strict=True)), drawings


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


# 0c647ceb. Verify the whole plan, including query order, before each fit.
FROZEN = "61b09c1a13ef2237e8e6c580f8fdd176cb1236c580b676f10aacc8d7aa509c7c"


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
    elif args.shard is not None:
        fit(args.out, args.source, args.shard)
    else:
        p.error("fit needs --shard")
