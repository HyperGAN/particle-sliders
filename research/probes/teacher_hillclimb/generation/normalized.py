"""Hold the original texture IDs fixed and apply the new length rule alone."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import (
    length_forecast,
    mode_game,
    relative,
    simulate,
    stock,
    teaching,
    units,
    votes,
)
from . import recovery as r
from . import recovery_game as game
from . import recovery_readout as rr

TAG = "normalized"
PILOT = TAG + "-pilot.json"
PLAN = TAG + "-plan.csv"
FROZEN = "4b4174cf6d2a53ec64999047c8906157ce77e6b28686abe57e6cc79f547bd896"
ARMS = ("clean", "paid")
SHARD_SIZE = 48
LENGTH = 13


def pilot(out, source):
    units.fit(source, out, lengths=(LENGTH,), filename=PILOT)


def design(source):
    rows = archive.read(source / PILOT)
    relative.validate(rows, "units", (LENGTH,), units.SEEDS)
    fields = relative.fixed(source)
    x = teaching.inputs(fields)
    errors = {}
    for e in units.EFFECTS:
        w = units.goal(e)
        samples = [z for z in rows if z["effect"] == e]
        require(
            all(z["scale"] == units.multiplier(x @ w, LENGTH) for z in samples),
            "different pilot scale",
        )
        values = np.asarray([z["weight"] for z in samples])
        require(values.shape == (2, 13, 3) and np.isfinite(values).all(), "pilot")
        errors[e, False] = values - w
    return teaching.Design(source, "units", LENGTH, errors)


def fixed_rows(source, shard=None):
    for j, row in enumerate(length_forecast.plan(source)):
        if row["arm"].startswith("fixed_") and (
            shard is None or j // r.SHARD_SIZE == shard
        ):
            yield row


def jobs(source, shard=None):
    methods = design(source)
    photos = mode_game.first(source)
    earlier = iter(fixed_rows(source, shard))
    for panel, c, e, seed in r.tasks(shard):
        drawings, choices = r.collect(source, panel, c, e, seed)
        for arm in ARMS:
            job, meta, g = game.lesson(
                methods, panel, c, e, seed, arm, choices[arm], (drawings, photos)
            )
            old = next(earlier)
            cur = dict(zip(game.COLUMNS, meta, strict=True))
            require(
                old["arm"] == "fixed_" + arm
                and all(
                    cur[k] == old[k]
                    for k in game.COLUMNS
                    if k not in {"arm", "selection_sha256", "scale", "pilot"}
                ),
                "different inputs to the length control",
            )
            yield job, meta, g
    require(next(earlier, None) is None, "unmatched reference")


def plan(out, source):
    with (out / PLAN).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(game.COLUMNS)
        for _, meta, _ in jobs(source):
            writer.writerow(meta)


def checked(source, shard=None):
    return game.compare_plan(
        source / PLAN, FROZEN, game.COLUMNS, SHARD_SIZE, shard, jobs(source, shard)
    )


def fit(out, source, shard):
    game.train(out, shard, TAG, checked(source, shard))


def summarize(name, values, predictions, ledger):
    counts = rr.tally(ARMS, r.CELLS[name], r.N[name], values["normalized"], ledger)
    controls = {}
    for key, scores in values.items():
        valid = rr.passed_clean(scores["clean"])
        other = int(scores["paid"][..., 3].sum())
        limit = 1 if name == r.LOCATION else 0
        controls[key] = valid and other * 100 <= limit * scores["paid"][..., 3].size

    def compare(first, second):
        results = {
            a: rr.contrast(values[first][a], values[second][a], name) for a in ARMS
        }
        actual = values[first]["paid"][..., 2] - values[second]["paid"][..., 2]
        pred = predictions[first] - predictions[second]
        paid = results["paid"]
        return {
            **results,
            "gain": controls[first] and paid["gain"],
            "preserved": controls[first] and paid["preserved"],
            "prediction": rr.miss(actual, pred),
        }

    return {
        "counts": counts,
        "controls": controls,
        "units": compare("normalized", "original"),
        "fields": compare("adaptive", "normalized"),
        "simpler": compare("normalized", "adaptive"),
    }


def evaluate(out, source, parts=None):
    full, ledger, estimates = rr.replay(
        out, source, parts, TAG, dict.fromkeys(r.PANELS, ARMS), checked(source)
    )
    effects = {}
    key = [*stock.HEAD, *rr.METRICS]
    raw = votes.records(source / "recovery.csv", key)
    direct = votes.records(source / "recovery-estimates.csv", key)
    for row, score, estimate in zip(
        length_forecast.plan(source), raw, direct, strict=True
    ):
        require(
            score[:6] == estimate[:6] == [row[k] for k in stock.HEAD], "unpaired games"
        )
        index = row["seed"], row["arm"]
        require(index not in effects, "duplicate fit")
        effects[index] = (
            list(map(int, score[6:])),
            list(map(int, estimate[6:])),
            int(row["pilot"]),
        )

    result = {}
    for name in r.PANELS:
        shape = len(r.CELLS[name]), r.N[name]
        observed = {
            TAG: {a: np.asarray(full[name][a]).reshape(*shape, 4) for a in ARMS}
        }
        pred = {
            TAG: np.array([int(z["pilot"]) for z in ledger[name]["paid"]]).reshape(
                shape
            )
            / 2
        }
        for option, prefix in (("original", "fixed_"), ("adaptive", "")):
            observed[option] = {}
            for a in ARMS:
                rows = [effects[z["seed"], prefix + a] for z in ledger[name][a]]
                require(
                    [v[1] for v in rows] == estimates[name][a],
                    "different direct results",
                )
                observed[option][a] = np.array([v[0] for v in rows]).reshape(*shape, 4)
                if a == "paid":
                    pred[option] = np.array([v[2] for v in rows]).reshape(shape) / 2
        result[name] = summarize(name, observed, pred, ledger[name])
    study.dump(out / (TAG + ".json"), result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "plan", "fit", "evaluate"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    parser.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    parser.add_argument("--parts", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "pilot":
        pilot(args.out, args.source)
    elif args.stage == "plan":
        plan(args.out, args.source)
    elif args.stage == "evaluate":
        evaluate(args.out, args.source, args.parts)
    elif args.shard is None:
        parser.error("need --shard")
    else:
        fit(args.out, args.source, args.shard)
