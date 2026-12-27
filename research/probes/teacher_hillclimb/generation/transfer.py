"""Match archive colors and SD-Turbo colors on the same 16 charts and three seeds."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from . import charts, confirm, decoder, donors, positive, positive_game, simulate

PLAN = "transfer-plan.json"
PARAMETERS = "transfer-parameters.csv"
EXTRA = ("archive", "approved", "first16")
TARGETS = ("chart_exact", *EXTRA, "suffix", "neutral", "direct")


def plan(source):
    """Take the first 16 offers, without inspecting grades or replacing failures."""
    original = donors.plan(source)
    require(original == archive.read(source / donors.PLAN), "changed Anima donors")
    photo = {}
    for block, effect, observations in positive.catalog(source, False):
        if effect == "cyan":
            purchases = list(positive.jobs(block, effect, "suffix"))[:COUNT]
            bands = [observations[key]["bands"] for key in purchases]
            photo[block] = dict(
                donors.estimate(bands), subjects=[k[0] for k in purchases]
            )
    require(tuple(photo) == confirm.BLOCKS, "missing collection")
    return {
        "charts": charts.SHA256,
        "files": {
            k: archive.digest((source / k).read_bytes())
            for k in (donors.PLAN, positive.MEASUREMENTS, positive.PARAMETERS)
        },
        "curves": {
            "archive": original["curves"]["all"],
            "approved": original["curves"]["approved"],
            "first16": photo,
        },
    }


def design(source):
    locked = plan(source)
    require(locked == archive.read(source / PLAN), "different transfer inputs")
    for block in confirm.BLOCKS:
        for target in EXTRA:
            curve = locked["curves"][target]
            if target == "first16":
                curve = curve[block]
            w = curve["weight"]
            pairs = (
                tuple((i, charts.SHA256) for i in range(COUNT)) if w is not None else ()
            )
            case = charts.Case(block, "cyan", "transfer", target, pairs)
            yield case, None if w is None else np.asarray(w)


def training(source):
    x = charts.fields()
    for case, w in design(source):
        yield case, None if w is None else (x, x @ w)


def controls(source):
    return decoder.validated([source / PARAMETERS], (c for c, _ in design(source)))


def table(source):
    """Keep pre-existing filters unchanged. In particular the direct arm has one map."""
    rows = controls(source)
    for case, learner, seed, w in positive_game.table(source):
        if case.effect != "cyan":
            continue
        if case.arm == "positive" and case.target == "suffix":
            rows.append((replace(case, target="direct"), learner, seed, w))
        elif (case.arm == "distill" and case.target in ("suffix", "neutral")) or (
            case.arm,
            case.target,
        ) == positive_game.EXACT:
            rows.append((case, learner, seed, w))
    groups = {
        (c.block, c.target, seed): (c, learner, seed, w) for c, learner, seed, w in rows
    }
    ordered = []
    for block in confirm.BLOCKS:
        seeds = [s for _, s in charts.Case(block, "cyan", "", "", ()).attempts()]
        for method in TARGETS:
            for seed in [None] if method == "direct" else seeds:
                entry = groups[block, method, seed]
                require(
                    entry[1] == ("fast" if seed is None else "stock"), "wrong learner"
                )
                ordered.append(entry)
    require(len(ordered) == len(rows) == len(groups) == 76, "different transfer design")
    return ordered


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "fit"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "plan":
        study.dump(args.out / PLAN, plan(args.source))
    else:
        charts.fit_games(args.out / PARAMETERS, args.source, training(args.source))
