"""Forecast the last 22 renders from paid median teachers and a historical library."""

import argparse
import csv
from math import comb
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from ..policy import COUNT
from ..summarize import SAMPLES, paired
from . import (
    agreement,
    amplitude,
    breadth,
    consensus,
    consensus_game,
    middle,
    middle_game,
    saving,
    simulate,
    stock,
    uncertainty,
    votes,
)

FILE = "upgrade-plan.csv"
HEADER = (*stock.HEAD, "renders", "length", "local_net_24", "effect_net_80", "upgrade")
CAPACITY = 40
TEN = "middle"
FULL = "full_common"


def responses(source, name, tasks, arms):
    """One game answer per requested arm and request, without mixing in cheap fits."""
    cols = stock.columns(True)
    results = {}
    for row in votes.records(source / (name + ".csv"), cols):
        who, c, e, seed, arm = row[:5]
        if who == "stock" and arm in arms:
            key = c, e, int(seed), arm
            require(key not in results, "duplicate game answer")
            results[key] = int(row[cols.index("nominal")])
    require(
        set(results) == {(*k, a) for k in tasks for a in arms}
        and set(results.values()) <= {0, 1},
        "wrong game answers",
    )
    return {a: np.array([results[*k, a] for k in tasks]) for a in arms}


def length(gram, targets):
    """Only the selected 16 neutral feature products and the shared training target."""
    return float(np.linalg.norm(uncertainty.observe(gram, targets).response))


def history(source):
    tasks = list(consensus_game.tasks())
    answers = responses(source, middle_game.TRIALS, tasks, (FULL, TEN))
    sizes = []
    for task, head, scenes, coef in middle_game.panel():
        if head[3] == TEN:
            require(
                tuple(head[:3]) == tasks[len(sizes)] and len(scenes) == COUNT,
                "incomplete history",
            )
            sizes.append(length(task.gram[scenes], coef))
    require(len(sizes) == len(tasks), "incomplete ten-retry records")
    net = answers[FULL] - answers[TEN]
    return {
        e: np.array(
            [
                (s, t)
                for (_, effect, _), s, t in zip(tasks, sizes, net, strict=True)
                if effect == e
            ]
        )
        for e in pixels.EFFECTS
    }


def predict(size, history):
    require(
        history.shape == (80, 2) and np.isfinite(history).all(), "incomplete library"
    )
    baseline = int(history[:, 1].sum())
    if size is None:
        return 0, baseline
    require(np.isfinite(size) and size >= 0, "bad response length")
    indices = np.argsort(np.abs(history[:, 0] - size), kind="stable")[:24]
    return int(history[indices, 1].sum()), baseline


def slots(scores):
    """Apply the same tie order to the positions in every new panel."""
    order = np.random.default_rng(875000).permutation(320)
    return order[
        np.argsort(-scores[..., order], axis=-1, kind="stable")[..., :CAPACITY]
    ]


def keep(scores):
    scores = np.asarray(scores, dtype=float)
    require(
        scores.shape == (320,) and np.isfinite(scores).all(), "wrong capacity panel"
    )
    flags = np.zeros(len(scores), int)
    flags[slots(scores)] = 1
    return flags


def sensitivity(scores, changes, flags):
    """Repeat the allocation inside the bootstrap, preserving the actual capacity."""
    require(
        np.array_equal(flags, keep(scores)) and changes.shape == flags.shape,
        "mismatched batch assignment",
    )
    n = amplitude.N
    rng = np.random.default_rng(20261226)
    samples = np.hstack(
        [i * n + rng.integers(n, size=(SAMPLES, n)) for i in range(len(stock.CELLS))]
    )
    assigned = flags[samples].sum(1)
    observed = changes[samples]
    added = np.take_along_axis(observed, slots(scores[samples]), axis=1).sum(1)
    d = (added - observed.sum(1)) * (100 / len(changes))
    return {
        "fixed_flags_capacity_interval": np.quantile(assigned, [0.025, 0.975]).tolist(),
        "fixed_flags_over_capacity": float((assigned > CAPACITY).mean()),
        "reassigned_interval_pp": np.quantile(d, [0.025, 0.975]).tolist(),
    }


def plan(source):
    prior = history(source)
    rank, scoring = agreement.ranks()[1], study.locked()[1]
    budget, rule = middle.locked()[0], consensus.locked()
    receipts = [
        r
        for r in votes.records(source / amplitude.PLAN, amplitude.COLUMNS)
        if r[3] == TEN
    ]
    forecasts = []
    for (c, e, seed), r in zip(amplitude.tasks(), receipts, strict=True):
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        table, _, second = middle.setup(t, "targeted", scoring, rank)
        paid = second.pay(budget)
        ids = saving.choose(t, table, paid, scoring, rank)
        cost = 32 + int(paid.sum())
        _, head, scenes, coef = stock.packet(t, c, TEN, ids, paid, cost=cost)
        gram = t.gram[scenes]
        targets, _ = consensus.targets(gram, coef, rule)
        stamp = archive.digest(np.asarray(targets, dtype="<f8").tobytes())
        require(
            list(map(str, [*head, cost, stamp])) == r[:-1],
            "different initial purchases or targets",
        )
        size = length(gram, targets) if len(scenes) == COUNT else None
        forecasts.append([*head, cost, size, *predict(size, prior[e])])
    return [
        [*r, flag]
        for r, flag in zip(forecasts, keep([x[-2] for x in forecasts]), strict=True)
    ]


def random_tail(changes, n, observed):
    """Chance a uniformly chosen subset delivers at least this net gain, exactly."""
    require(
        changes.ndim == 1
        and np.isin(changes, (-1, 0, 1)).all()
        and 0 <= n <= len(changes),
        "invalid paired subset",
    )
    wins = int((changes > 0).sum())
    losses = int((changes < 0).sum())
    ties = len(changes) - wins - losses
    total = sum(
        comb(wins, w) * comb(losses, l) * comb(ties, n - w - l)
        for w in range(min(n, wins) + 1)
        for l in range(min(n - w, losses) + 1)
        if w - l >= observed
    )
    return total / comb(len(changes), n)


def evaluate(source):
    rows = list(votes.records(source / FILE, HEADER))
    require(
        rows == [["" if x is None else str(x) for x in r] for r in plan(source)],
        "different forecast",
    )
    actual = responses(
        source, amplitude.TAG, list(amplitude.tasks()), amplitude.TARGETED
    )
    y = actual[FULL] - actual[TEN]
    costs, local, base, use = (
        np.array([int(r[i]) for r in rows]) for i in (-5, -3, -2, -1)
    )
    require(use.sum() == CAPACITY, "wrong upgrade count")
    forecasts = {"nearest": local / 24, "effect": base / 80, "zero": np.zeros(len(y))}
    squared = {k: (z - y) ** 2 for k, z in forecasts.items()}
    shape = (len(stock.CELLS), amplitude.N)
    results = {}
    for k, z in forecasts.items():
        results[k] = {
            "forecast_pp": 100 * float(z.mean()),
            "error": paired((z - y).reshape(shape)),
            "mse": float(squared[k].mean()),
            "mse_vs_nearest_pp": paired(
                (squared[k] - squared["nearest"]).reshape(shape)
            ),
        }
    lo, hi = results["nearest"]["error"]["interval_pp"]
    improved = all(
        results[k]["mse"] > results["nearest"]["mse"] for k in ("zero", "effect")
    )
    added = int(use @ y)
    p = random_tail(y, CAPACITY, added)
    policy = actual[TEN] + use * y
    comparison = consensus.compare(
        np.where(use, 96, costs).reshape(shape), (policy - actual[FULL]).reshape(shape)
    )
    table = archive.read(source / (amplitude.TAG + ".json"))["targeted"]["stock"]
    require(
        table["raw"] == {k: int(v.sum()) for k, v in actual.items()},
        "different training scores",
    )
    controls = table["checks"]["qualified"]
    limits = sensitivity(local, y, use)
    outlines = np.array([r[1] == "prismatic" for r in rows])
    require(outlines.sum() == 160 and not use[~outlines].any(), "different effect mix")
    within = random_tail(y[outlines], CAPACITY, added)
    cheaper = comparison["cost_gate"] and controls and added > 0 and p <= 0.025
    return {
        "predictions": results,
        "changes": paired(y.reshape(shape)),
        "prediction_passes": lo > -5 and hi < 5 and improved,
        "upgrades": int(use.sum()),
        "added": added,
        "added_at_random": CAPACITY * float(y.mean()),
        "random_tail": p,
        "purchase_passes": added > 0 and p <= 0.025,
        "vs_full": comparison,
        "controls": controls,
        "cheaper_replacement": cheaper,
        "sensitivity": {
            **limits,
            "added_random_outline": CAPACITY * float(y[outlines].mean()),
            "outline_tail": within,
            "beats_outline_only": added > 0 and within <= 0.025,
            "cheaper_at_fixed_capacity": cheaper
            and limits["reassigned_interval_pp"][0] > -2,
        },
        "working": {
            "upgraded": int(policy.sum()),
            **{k: int(v.sum()) for k, v in actual.items()},
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "evaluate"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "plan":
        with (args.out / FILE).open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(HEADER)
            writer.writerows(plan(args.source))
    else:
        study.dump(args.out / "upgrade.json", evaluate(args.source))
