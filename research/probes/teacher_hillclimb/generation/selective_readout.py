"""Freeze selective questions and score their exact matches to earlier lessons."""

import argparse
import csv
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import (
    breadth,
    few_pairs,
    few_readout,
    grade_game,
    recovery,
    recovery_game,
    simulate,
    sparse,
    sparse_game,
    staged_game,
    staged_readout,
    teaching,
    votes,
)
from . import recovery_readout as rr
from . import selective as q

PLAN = "selective-plan.csv"
FROZEN = "f50c3e04d2a5d475bdd497a36db7411a32abc76f3f70fed0fc0b0aa364511f36"
COLUMNS = (
    "condition",
    "effect",
    "seed",
    "arm",
    "winner",
    "chosen_sha256",
    "inspections",
    "votes",
)
ARMS = ("clean", "eight", "ungraded", *q.CUTS)
PAIRS = tuple((a, "eight") for a in q.CUTS)


def collect(start, edit, ask, *, seed, rule, policy):
    require(rule == q.RULE, "unexpected purchase")
    return q.run(start, edit, ask, seed=seed, policy=policy)


def decision(t, source, earlier, design):
    mask, g, _, answers = few_pairs.draw(t, q.N, source=source)
    for name, cut in q.CUTS.items():
        selected, used = q.replay(g, answers, cut)
        direction, w, limited = few_pairs.estimate(
            g, selected, q.RULE, refine=sparse.prune
        )
        item = recovery.estimate(
            t, mask, g.ids, direction, w, limited, used, required=q.N
        )
        winner = "ungraded" if len(used) <= 1 else "eight"
        original = earlier[t.seed, winner]
        keys = recovery_game.COLUMNS[7:17]
        details = dict(zip(keys, map(str, item.record()), strict=True))
        require(
            all(
                original[k] == v
                for k, v in details.items()
                if k not in ("inspections", "votes")
            ),
            "different choice, purchase or estimate",
        )
        receipt = {**original, **details}
        delta = grade_game.verify_one(
            t, q.RULE, receipt, w, design, runner=partial(collect, policy=name)
        )
        yield (
            [
                name,
                winner,
                original["selection_sha256"],
                receipt["inspections"],
                receipt["votes"],
            ],
            delta,
        )


def plan(out, source):
    q.verify_rules(source)
    earlier = staged_game.earlier(source)
    design = teaching.locked(source)
    errors = []
    with (out / PLAN).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for c, e, seed in sparse_game.tasks():
            t = simulate.draw(e, c, seed, n=breadth.STREAM)
            for row, error in decision(t, source, earlier, design):
                writer.writerow([c, e, seed, *row])
                errors.append(float(error))
    study.dump(
        out / "selective-callbacks.json",
        {"purchases": len(errors), "max_abs": max(errors)},
    )


def join(source):
    earlier = staged_game.earlier(source)
    game, direct = (
        staged_readout.load_fixed(source, earlier, s) for s in ("", "-estimates")
    )
    path = source / PLAN
    require(archive.digest(path.read_bytes()) == FROZEN, "different selective choices")
    choices = iter(votes.records(path, COLUMNS))
    records, full, supplied = ({a: [] for a in ARMS} for _ in range(3))
    for c, e, seed in sparse_game.tasks():
        for a in ARMS:
            if a in q.CUTS:
                row = next(choices)
                _, _, _, _, winner, digest, ids, grades = row
                require(
                    tuple(row[:4]) == (c, e, str(seed), a)
                    and winner == ("ungraded" if len(grades) <= 1 else "eight")
                    and digest == earlier[seed, winner]["selection_sha256"]
                    and grades == earlier[seed, "eight"]["votes"][: len(grades)]
                    and ids.split()
                    == earlier[seed, "eight"]["inspections"].split()[: len(grades)],
                    "different questions or demonstration",
                )
                info = {
                    **earlier[seed, winner],
                    "arm": a,
                    "votes": grades,
                    "inspections": ids,
                }
            else:
                winner = a
                info = earlier[seed, a]
            records[a].append(info)
            full[a].append(game[seed, winner])
            supplied[a].append(direct[seed, winner])
    require(next(choices, None) is None, "extra choice")

    def reshape(table):
        return {
            a: np.array(v).reshape(*staged_readout.SHAPE, len(rr.METRICS))
            for a, v in table.items()
        }

    return reshape(full), reshape(supplied), records


def mixture(grades, success):
    """Match the expected bill of the last arm by assigning attention at random."""
    require(
        grades.shape == success.shape
        and grades.shape[-1] == 3
        and np.all(grades[..., 1] == 0)
        and np.all((grades[..., 2] >= 0) & (grades[..., 2] <= grades[..., 0])),
        "unmatched question prices",
    )
    totals = staged_readout.draws(np.stack([grades, success], axis=-1))
    cost = totals[:, :, 0]
    score = totals[:, :, 1]
    require(np.all(cost[:, 0] > 0), "empty grade budget")
    use = cost[:, 2] / cost[:, 0]
    expected = use * score[:, 0] + (1 - use) * score[:, 1]
    gain = 100 * (score[:, 2] - expected) / np.prod(success.shape[:2])
    return {
        "fraction": float(use[0]),
        "joint": float(expected[0]),
        "gain_pp": float(gain[0]),
        "interval_pp": staged_readout.interval(gain),
    }


def summarize(data, records):
    result = few_readout.summarize(data, records, arms=ARMS, pairs=PAIRS)
    counts = result["counts"]
    for a, cut in (("selective", 50), ("first", 25)):
        trial = result["tests"][a + "/eight"]
        before, after = counts["eight"], counts[a]
        trial["saved"] = (
            trial["controls"]
            and trial["preserved"]
            and after["max_grades"] <= 4
            and after["renders"] == before["renders"]
            and 100 * after["grades"] <= (100 - cut) * before["grades"]
        )
        names = ("eight", "ungraded", a)
        grades = np.array([[len(row["votes"]) for row in records[k]] for k in names]).T
        success = np.stack([data[k][..., 2] for k in names], axis=-1)
        trial["random"] = mixture(grades.reshape(success.shape), success)
        changed = np.array(
            [
                u["targets_sha256"] != v["targets_sha256"]
                for u, v in zip(records["eight"], records[a], strict=True)
            ]
        )
        require(
            np.array_equal(
                data["eight"].reshape(len(changed), -1)[~changed],
                data[a].reshape(len(changed), -1)[~changed],
            ),
            "different outcomes on identical lessons",
        )
        trial["filters_changed"] = int(changed.sum())
        trial["questions"] = dict(Counter(str(n) for n in grades[:, -1]))
    return result


def evaluate(source):
    game, direct, records = join(source)
    return {
        "game": summarize(game, records),
        "direct": summarize(direct, records),
        "accuracy": few_readout.forecasts(game, records, pairs=PAIRS),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "plan":
        plan(args.out, args.source)
    else:
        study.dump(args.out / "selective.json", evaluate(args.source))
