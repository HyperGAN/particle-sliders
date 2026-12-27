"""Cross 12 and 16 purchases with both shrinkage choices on the same draws."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..summarize import paired
from . import (
    breadth,
    few_readout,
    few_search,
    grade_game,
    mode_game,
    simulate,
    stock,
    teaching,
    votes,
)
from . import few_game as game
from . import few_pairs as few
from . import recovery as r
from . import recovery_game as training
from . import recovery_readout as rr

TAG = "shrink"
ARMS = ("plain", "shrunk")
PLAN = TAG + "-plan.csv"
FROZEN = "5d2f0f67da120b3bd577299ac5056ebc07a5ad14fa05305231a263543c3679dc"
SIZE = game.N
MATCH = {"plain": "small", "shrunk": "reference"}
COMPARISONS = (("plain", "reference"), ("small", "shrunk"))


def choices(source):
    winner = few_search.locked(source)
    require(winner == replace(few.SHRUNK, count=12), "different winning policy")
    return {"plain": replace(few.REFERENCE, count=12), "shrunk": few.SHRUNK}


def previous(source):
    path = source / game.PLAN
    require(archive.digest(path.read_bytes()) == game.FROZEN, "different paired plan")
    for row in votes.records(path, game.COLUMNS):
        if row[3] in ("clean", "small", "reference"):
            yield dict(zip(game.COLUMNS, row, strict=True))


def jobs(source, shard=None):
    design = teaching.locked(source)
    photos = mode_game.first(source)
    rules = choices(source)
    old = {(int(x["seed"]), x["arm"]): x for x in previous(source)}
    for c, e, seed in game.tasks(shard):
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        for arm, rule in rules.items():
            item = few.simulate_choice(t, rule, source=source)
            job, meta, g = training.lesson(
                design, TAG, c, e, seed, arm, item, (t.test, photos)
            )
            meta[-1] = str(
                training.predict(
                    (g, photos),
                    e,
                    item.weight,
                    design.errors(e, False) * rule.multiplier,
                )[1]
            )
            meta.extend(
                [str(rule.count), str(len(item.selected)), str(rule.multiplier)]
            )
            info = dict(zip(game.COLUMNS, meta, strict=True))
            original = old[seed, MATCH[arm]]
            require(
                all(
                    original[k] == info[k]
                    for k in (
                        "condition",
                        "effect",
                        "teachers",
                        "starts",
                        "renders",
                        "paid",
                        "selected",
                        "direction",
                        "inspections",
                        "votes",
                        "targeted_pairs",
                        "eligible_goal",
                        "supplied_pairs",
                        "multiplier",
                    )
                ),
                "different evidence at a fixed count",
            )
            yield job, meta, g


def plan(out, source):
    with (out / PLAN).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(game.COLUMNS)
        for _, meta, _ in jobs(source):
            writer.writerow(meta)


def checked(source, shard=None):
    return training.compare_plan(
        source / PLAN, FROZEN, game.COLUMNS, SIZE, shard, jobs(source, shard)
    )


def verify(source):
    design = teaching.locked(source)
    rules = choices(source)
    errors = []
    for (_, head, _, w), row, _ in checked(source):
        c, e, seed, a = head[:4]
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        errors.append(
            grade_game.verify_one(t, rules[a], row, w, design, runner=few.run)
        )
    require(len(errors) == stock.SHARDS * SIZE, "incomplete replay")
    return {"collections": len(errors), "max_abs": float(max(errors))}


def earlier(source, filename):
    rows = (
        v
        for v in votes.records(source / filename, [*stock.HEAD, *rr.METRICS])
        if v[3] in ("clean", "small", "reference")
    )
    ledger = {a: [] for a in ("clean", "small", "reference")}
    scores = {a: [] for a in ledger}
    for info, saved in zip(previous(source), rows, strict=True):
        a = info["arm"]
        require(saved[:-4] == [info[k] for k in stock.HEAD], "mismatched price arm")
        ledger[a].append(info)
        scores[a].append(list(map(int, saved[-4:])))
    return ledger, scores


def summarize(data, ledger):
    summary = few_readout.summarize(data, ledger, arms=tuple(data), pairs=COMPARISONS)
    effects = {}
    for a, b in (("small", "plain"), ("shrunk", "reference")):
        effects[a + "/" + b] = rr.contrast(data[a], data[b], r.REGULAR)
    delta = data["small"] - data["shrunk"] - data["plain"] + data["reference"]
    return {**summary, "effects": effects, "interaction": paired(delta[..., 2])}


def evaluate(out, source, parts=None):
    full, ledger, direct = rr.replay(
        out, source, parts, TAG, {TAG: ARMS}, checked(source)
    )
    shape = (len(stock.CELLS), game.N, len(rr.METRICS))
    result = {}
    for key, answers, filename in (
        ("game", full, "few.csv"),
        ("direct", direct, "few-estimates.csv"),
    ):
        log, history = earlier(source, filename)
        results = {**history, **answers[TAG]}
        converted = {a: np.asarray(x).reshape(shape) for a, x in results.items()}
        combined = {**log, **ledger[TAG]}
        seeds = [[z["seed"] for z in rows] for rows in combined.values()]
        require(all(s == seeds[0] for s in seeds), "different seed order")
        result[key] = summarize(converted, combined)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "fit", "verify", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    p.add_argument("--parts", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == "plan":
        plan(a.out, a.source)
    elif a.stage == "verify":
        study.dump(a.out / "shrink-callbacks.json", verify(a.source))
    elif a.stage == "evaluate":
        study.dump(a.out / "shrink.json", evaluate(a.out, a.source, a.parts))
    elif a.shard is None:
        p.error("need --shard")
    else:
        training.train(a.out, a.shard, TAG, checked(a.source, a.shard))
