"""Score the four low-cost comparisons and test correlated reader errors."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import study
from ..archive import require
from ..policy import COUNT
from ..summarize import paired
from . import mode_game as game
from . import (
    mode_search,
    modes,
    region,
    region_readout,
    simulate,
    stock,
    stream,
    textures,
)
from . import region_game as rg

CHECKS = (
    ("group", "full"),
    ("group", "direct"),
    ("minority", "full"),
    ("minority", "group"),
)


def costs(ledger):
    result = {}
    for arm in game.ARMS[1:]:
        rows = [r for r in ledger if r["arm"] == arm]
        require(len(rows) == game.N * len(region.CELLS), "missing policy")
        paid = [int(r["renders"]) for r in rows]
        counts = [len(r["votes"]) for r in rows]
        result[arm] = {
            "renders": sum(paid),
            "reviews": sum(counts),
            "max_reviews": max(counts),
            "review_histogram": np.bincount(counts).tolist(),
            "lost_all": sum(
                int(r["available_correct"]) > 0 and int(r["chosen_correct"]) == 0
                for r in rows
            ),
            "short": sum(int(r["teachers"]) < COUNT for r in rows),
        }
    for key in ("paid", "renders", "starts", "available_correct"):
        require(
            all(
                len(
                    {
                        r[key]
                        for r in ledger
                        if r["seed"] == seed and r["arm"] != "clean"
                    }
                )
                == 1
                for seed in {r["seed"] for r in ledger}
            ),
            "mismatched purchases",
        )

    def sparse(arm):
        return [
            [r[k] for k in ("seed", "selected", "inspections", "votes")]
            for r in ledger
            if r["arm"] == arm
        ]

    require(sparse("direct") == sparse("group"), "changed votes in direct control")
    return result


def delta(data, left, right):
    return data[left][..., 2] - data[right][..., 2]


def contrast(data, left, right):
    diff = delta(data, left, right)
    r = paired(diff)
    return {
        **r,
        "worst_cell_pp": float(100 * diff.mean(1).min()),
        "wrong_delta": int(data[left][..., 3].sum() - data[right][..., 3].sum()),
    }


def summary(data):
    totals = {}
    for arm, a in data.items():
        require(
            a.shape == (len(region.CELLS), game.N, len(rg.METRICS)),
            "missing location trials",
        )
        totals[arm] = {
            **dict(zip(rg.METRICS, a.sum((0, 1)).tolist(), strict=True)),
            "joint_by_cell": a[:, :, 2].sum(1).tolist(),
            "wrong_by_cell": a[:, :, 3].sum(1).tolist(),
        }
    return {
        "totals": totals,
        "comparisons": {f"{l}_vs_{r}": contrast(data, l, r) for l, r in CHECKS},
    }


def decision(result, prices):
    scores = result["totals"]
    checks = result["comparisons"]
    clean = min(scores["clean"]["joint_by_cell"]) >= 38 and not scores["clean"]["wrong"]
    full = prices["full"]

    def qualifies(arm):
        comparison = checks[arm + "_vs_full"]
        cost = prices[arm]
        return (
            clean
            and cost["renders"] == full["renders"]
            and cost["max_reviews"] <= 5
            and 3 * cost["reviews"] <= full["reviews"]
            and comparison["interval_pp"][0] > -2
            and comparison["worst_cell_pp"] >= -5
            and 100 * scores[arm]["wrong"] <= len(region.CELLS) * game.N
            and comparison["wrong_delta"] <= 0
        )

    direct = checks["group_vs_direct"]
    change = checks["minority_vs_group"]
    return {
        "clean": clean,
        "group_vs_full": qualifies("group"),
        "grouping_helped": clean
        and direct["difference_pp"] >= 5
        and direct["interval_pp"][0] > 0
        and direct["wrong_delta"] <= 0,
        "minority_vs_full": qualifies("minority"),
        "minority_helped": clean
        and change["difference_pp"] > 0
        and change["interval_pp"][0] > 0
        and change["worst_cell_pp"] >= -5
        and change["wrong_delta"] < 0,
    }


def accuracy(actual, forecasts, *, clean):
    stats = {}
    for a, b in CHECKS:
        target, guess = delta(actual, a, b), delta(forecasts, a, b)
        err = paired(target - guess)
        lo, hi = err["interval_pp"]
        stats[f"{a}_vs_{b}"] = {
            "game_minus_forecast": err,
            "changed": int(np.count_nonzero(target)),
            "right_on_changes": int(
                np.count_nonzero((target != 0) & (target == guess))
            ),
            "passes": lo > -5 and hi < 5,
        }
    return {
        "pairs": stats,
        "passes": clean and all(stats[f"{a}_vs_{b}"]["passes"] for a, b in CHECKS[:2]),
        "secondary_passes": clean
        and all(stats[f"{a}_vs_{b}"]["passes"] for a, b in CHECKS[2:]),
    }


def correlated(source):
    """With the same marginal 10% chance of error, change all judgments together."""
    bank = region.photos(source)
    inputs = textures.moments(textures.locked(source))
    photos = rg.heldout(source)
    rule = modes.locked(source)
    result = {a: np.zeros((2, 2), int) for a in game.ARMS[1:]}
    for c, e, seed in game.tasks():
        t = region.draw(bank, c, e, seed)
        mask = stream.purchase(t, t.menu, 24)
        boards = (region.drawings(seed), photos)
        for j, labels in enumerate([t.correct, ~t.correct]):
            trial = replace(t, menu=replace(t.menu, review=labels.astype(float)))
            for arm, _, _, w, _, _ in game.choices(trial, mask, rule):
                result[arm][j] += mode_search.fast(boards, e, inputs, w)[2:4]
    return {
        arm: {
            "right": a[0].tolist(),
            "wrong": a[1].tolist(),
            "expected_joint_and_wrong": ((9 * a[0] + a[1]) / 10).tolist(),
        }
        for arm, a in result.items()
    }


def evaluate(out, source, parts=None):
    weights = stock.read_exports(parts or source, parts is not None, game.TAG)
    photo = rg.heldout(source)
    ledger, details = [], []
    results = {
        k: {a: [] for a in game.ARMS} for k in ("stock", "predicted", "same_bank")
    }
    for (job, r, drawings), row in zip(game.checked(source), weights, strict=True):
        request, head, ids, coef = job
        require(row[: len(head)] == list(map(str, head)), "changed trial")
        valid = len(ids) == COUNT
        values = row[len(head) :]
        fit = None
        if valid:
            fit = np.asarray(values, dtype=float).reshape(13, 3)
            require(np.isfinite(fit).all(), "invalid game fit")
        else:
            require(not any(values), "fit on a short collection")
        arm, e = head[3], head[1]
        boards = (drawings, photo)
        measured = rg.score(boards, e, fit)
        results["stock"][arm].append(measured)
        results["predicted"][arm].append([int(r[k]) for k in rg.METRICS])
        results["same_bank"][arm].append(
            mode_search.fast(boards, e, request.gram, coef[0] if valid else None)
        )
        details.append([*head, *measured])
        ledger.append(r)
    panels = {
        name: {
            a: np.asarray(rows).reshape(len(region.CELLS), game.N, -1)
            for a, rows in sets.items()
        }
        for name, sets in results.items()
    }
    data = {name: summary(p) for name, p in panels.items()}
    data["costs"] = costs(ledger)
    data["decision"] = decision(data["stock"], data["costs"])
    data["accuracy"] = accuracy(
        panels["stock"], panels["predicted"], clean=data["decision"]["clean"]
    )
    data["correlated"] = correlated(source)
    if out is not None:
        if parts is not None:
            region_readout.write(out / "modes-weights.csv", stock.WEIGHTS, weights)
        region_readout.write(out / "modes.csv", [*stock.HEAD, *rg.METRICS], details)
        study.dump(out / "modes.json", data)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    evaluate(args.out, args.source, args.parts)
