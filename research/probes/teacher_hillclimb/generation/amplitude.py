"""Change just the strength of a common teacher. Confirm on new 0.20.1 trials."""

import argparse
import csv
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import (
    agreement,
    breadth,
    consensus,
    consensus_game,
    forecast,
    middle,
    release,
    saving,
    simulate,
    stock,
    votes,
)

TAG = "amplitude"
PLAN = TAG + "-plan.csv"
COLUMNS = [*stock.HEAD, "renders", "targets_sha256", "fast_1x"]
N = 32
SUBSET = 8
UPPER = consensus.Rule(0, 0.75, 1)
TARGETED = (
    "clean",
    "agreement",
    "full_common",
    "full_upper",
    "minimum_upper",
    "middle",
    "upper",
)
COARSE = (
    "clean",
    "coarse_agreement",
    "coarse_full_common",
    "coarse_middle",
    "coarse_upper",
)
GATES = (
    ("middle", "gain_gate"),
    ("agreement", "cost_gate"),
    ("full_common", "cost_gate"),
)


def tasks(shard=None):
    for i, (c, e) in enumerate(stock.CELLS):
        for j in range(N):
            if shard is None or shard == 2 * i + j // (N // 2):
                yield c, e, 860000 + 1000 * i + j


def purchases(task, scoring, rank, plan):
    yield "clean", None, None, None
    rule = consensus.locked()
    require(rule == consensus.Rule(0, 0.5, 1), "different median rule")
    for reader in saving.READERS:
        coarse = reader == "coarse"
        if coarse and task.seed % 1000 >= SUBSET:
            continue
        table, full, second = middle.setup(task, reader, scoring, rank)
        prefix = "coarse_" if coarse else ""

        def pick(paid, table=table):
            return saving.choose(task, table, paid, scoring, rank)

        ids = pick(full)
        yield prefix + "agreement", ids, full, None
        yield prefix + "full_common", ids, full, rule
        if not coarse:
            yield "full_upper", ids, full, UPPER
            yield "minimum_upper", pick(second.initial), second.initial, UPPER
        paid = second.pay(plan)
        ids = pick(paid)
        yield prefix + "middle", ids, paid, rule
        yield prefix + "upper", ids, paid, UPPER


def trials(shard=None):
    scoring, rank, plan = study.locked()[1], agreement.ranks()[1], middle.locked()[0]
    for c, e, seed in tasks(shard):
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        for arm, ids, paid, rule in purchases(t, scoring, rank, plan):
            cost = 0 if paid is None else len(paid) + int(paid.sum())
            _, head, scenes, coef = stock.packet(t, c, arm, ids, paid, cost=cost)
            if rule is not None:
                coef, _ = consensus.targets(t.gram[scenes], coef, rule)
            yield t, head, scenes, coef, cost


def receipt(trial):
    t, head, scenes, coef, cost = trial
    digest = archive.digest(np.asarray(coef, dtype="<f8").tobytes())
    return [*head, cost, digest, simulate.evaluate(t, scenes, coef, dev=True)[0]]


def predict(out):
    with (out / PLAN).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(map(receipt, trials()))


def panel(shard=None, *, source=simulate.DATA, ledger=None):
    keys = set(tasks(shard))
    orders = (
        r
        for r in votes.records(source / PLAN, COLUMNS)
        if (r[0], r[1], int(r[2])) in keys
    )
    for job, row in zip(trials(shard), orders, strict=True):
        observation = receipt(job)
        require(
            list(map(str, observation)) == row,
            "different purchase, target or fast forecast",
        )
        if ledger is not None:
            ledger.append(observation)
        yield job[:4]


def fit(out, shard, source):
    from .. import field

    require(all(version(k) == v for k, v in release.STACK.items()), "wrong release")
    stock.fit_trials(
        out,
        shard,
        TAG,
        panel(shard, source=source),
        fit=partial(field.fit, release=release.VERSION),
    )


def gate(qualified, comparisons):
    """Only count successes up to the first missed requirement."""
    credit = {}
    for baseline, key in GATES:
        qualified = qualified and comparisons[baseline][key]
        credit[baseline] = bool(qualified)
    return credit


def summarize(data, ledger, *, coarse=False):
    plans, n = (COARSE, SUBSET) if coarse else (TARGETED, N)
    shape = (len(stock.CELLS), n)
    keys = [k for k in tasks() if k[2] % 1000 < n]
    charges, records = {}, {}
    for arm in plans:
        rows = [r for r in ledger if r[3] == arm and r[2] % 1000 < n]
        require([tuple(r[:3]) for r in rows] == keys, "different requests")
        records[arm] = [r[4:7] for r in rows]
        charges[arm] = np.array([r[6] for r in rows]).reshape(shape)
        cost = charges[arm]
        if arm == "clean":
            require(not cost.any(), "unexpected clean purchases")
        elif arm == plans[1]:
            require((cost == 96).all(), "wrong full cost")
        else:
            require(((cost >= 64) & (cost <= 96)).all(), "invalid render cost")
    require(records[plans[-1]] == records[plans[-2]], "different ten-retry purchases")
    require(records[plans[1]] == records[plans[2]], "different full selection")
    if not coarse:
        require(
            records["full_upper"] == records["agreement"],
            "different third full selection",
        )
        require(
            (charges["minimum_upper"] <= charges["upper"]).all(), "minimum overspends"
        )
    require((charges[plans[-1]] >= 74).all(), "missing retries")

    counts, changes = {}, {}
    for learner in forecast.LEARNERS:
        group = data[learner]
        checks = consensus_game.checked(group, plans, n, keys)
        values = {}
        for a in plans:
            rows = [r for r in group if r["arm"] == a and r["seed"] % 1000 < n]
            column = [r["nominal"] for r in rows]
            if learner == "fast":
                expected = [r[-1] for r in ledger if r[3] == a and r[2] % 1000 < n]
                require(column == expected, "replayed fast answers changed")
            values[a] = np.array(column).reshape(shape)
        primary = plans[-1]
        comparisons = {a: (primary, a) for a in plans[1:-1]}
        comparisons["full_common_vs_direct"] = (plans[2], plans[1])
        if not coarse:
            comparisons["upper_at_full"] = ("full_upper", "full_common")
        changes[learner] = {
            k: values[a] - values[b] for k, (a, b) in comparisons.items()
        }
        results = {
            k: consensus.compare(charges[comparisons[k][0]], delta)
            for k, delta in changes[learner].items()
        }
        counts[learner] = {
            "raw": {a: int(column.sum()) for a, column in values.items()},
            "comparisons": results,
            "checks": checks,
        }
        if learner == "stock" and not coarse:
            counts[learner]["ordered_passes"] = gate(checks["qualified"], results)
    return {
        **counts,
        "requests": len(keys),
        "mean_renders": {a: float(c.mean()) for a, c in charges.items()},
        "forecasts": {
            a: forecast.matrix(changes["fast"][a], changes["stock"][a])
            for a in comparisons
        },
    }


def evaluate(out, source, parts=None):
    ledger = []
    data = stock.replay(
        out,
        parts or source,
        TAG,
        panel(source=source, ledger=ledger),
        shards=parts is not None,
        raw_wrong=True,
    )
    study.dump(
        out / (TAG + ".json"),
        {k: summarize(data, ledger, coarse=k == "coarse") for k in saving.READERS},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("predict", "fit", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    p.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "predict":
        predict(args.out)
    elif args.stage == "fit":
        if args.shard is None:
            p.error("need --shard for training")
        fit(args.out, args.shard, args.source)
    else:
        evaluate(args.out, args.source, args.parts)
