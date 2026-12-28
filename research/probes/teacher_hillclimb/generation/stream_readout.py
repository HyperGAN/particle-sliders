"""Compare acquisition prices on fresh requests, including the failures to fill."""

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .. import study
from ..archive import require
from ..policy import COUNT
from . import forecast, geometry, simulate, stock, texture_forecast, texture_game
from . import stream_game as sg

BANKS = ("drawings", "heldout")
SCREENS = (*BANKS, "joint", "strict")


def loss_bound(losses, n):
    """Conservative 95% upper limit on the chance of a loss, in points."""
    require(0 <= losses <= n and n > 0, "bad loss count")
    if losses == n:
        return 100.0
    p = losses / n
    if not losses:
        return -100.0 * math.expm1(math.log(0.05) / n)
    lo, hi = p, 1.0
    for _ in range(60):
        x = (lo + hi) / 2
        if x >= hi or x <= lo:
            break
        divergence = p * math.log(p / x) + (1 - p) * math.log((1 - p) / (1 - x))
        if n * divergence > math.log(20.0):
            hi = x
        else:
            lo = x
    return hi * 100.0


def panel(data, learner, names=(*sg.TARGETED, *sg.COARSE)):
    table = {}
    for name in names:
        n = sg.SUBSET if name in sg.COARSE else sg.N
        tasks = [k for k in sg.tasks() if k[2] % 1000 < n]
        by_bank = {}
        for bank in BANKS:
            rows = np.array([data[*key, name, learner][bank] for key in tasks])
            require(
                rows.shape == (n * len(stock.CELLS), 4) and np.isin(rows, [0, 1]).all(),
                "incomplete scores",
            )
            by_bank[bank] = rows.reshape(len(stock.CELLS), n, 4)
        a, b = by_bank.values()
        table[name] = {
            "drawings": a[..., 1],
            "heldout": b[..., 1],
            "joint": np.minimum(a[..., 1], b[..., 1]),
            "strict": np.minimum(a[..., 0], b[..., 0]),
            "wrong": int(a[..., 3].sum() + b[..., 3].sum()),
        }
    return table


def prices(ledger):
    rows = defaultdict(list)
    for r in ledger:
        rows[r["arm"]].append(r)
    result = {}
    require(set(rows) == {*sg.TARGETED, *sg.COARSE}, "wrong treatments")
    for key, v in rows.items():
        n = sg.SUBSET if key in sg.COARSE else sg.N
        require(len(v) == len(stock.CELLS) * n, "incomplete costs")
        charges = [int(r["renders"]) for r in v]
        result[key] = {
            "n": len(v),
            "mean": sum(charges) / len(v),
            "range": [min(charges), max(charges)],
            "total": sum(charges),
            "short": sum(int(r["teachers"]) < COUNT for r in v),
            "limited": sum(int(r["limited"]) for r in v),
            "starts": sum(int(r["starts"]) for r in v) / len(v),
        }
    return result


def compare(table, cost, left, right):
    a, b = table[left], table[right]
    result = {}
    for bank in SCREENS:
        change = texture_game.contrast(b[bank], a[bank])
        change["loss_upper_pp"] = loss_bound(change["losses"], a[bank].size)
        result[bank] = change
    require(cost[left]["n"] == cost[right]["n"], "unmatched prices")
    paid, reference = cost[left]["total"], cost[right]["total"]
    result["saved_pct"] = 100 * (reference - paid) / reference
    retained = all(result[s]["preserved"] for s in BANKS)
    result["cheaper"] = (
        retained and result["joint"]["preserved"] and 10 * paid <= 9 * reference
    )
    result["better"] = retained and result["joint"]["gain"]
    return result


def report(table, cost):
    stages = {}
    passed = all(table["clean"][s].sum(1).min() >= 31 for s in BANKS)
    wrong = sum(table[name]["wrong"] for name in sg.TARGETED)
    coarse_wrong = sum(table[name]["wrong"] for name in sg.COARSE)
    controls = bool(passed and wrong == 0)
    passed = controls
    earlier = {}
    for key in sg.BASELINES:
        check = compare(table, cost, "stopped", key)
        earlier[key] = check
        passed = passed and check["cheaper"]
        stages[key] = passed
    ranking = {
        key: compare(table, cost, "stopped", key) for key in ("stopped_all", "random")
    }
    additional = {"stopped_vs_minimum": compare(table, cost, "stopped", "minimum")}
    for baseline in ("coarse_stopped_all", "coarse_ten", "coarse_ten_all"):
        additional[baseline] = compare(table, cost, "coarse_stopped", baseline)
    return {
        "totals": {
            k: {**{s: int(v[s].sum()) for s in SCREENS}, "wrong": v["wrong"]}
            for k, v in table.items()
        },
        "clean_minimum": {b: int(table["clean"][b].sum(1).min()) for b in BANKS},
        "wrong": wrong,
        "coarse_wrong": coarse_wrong,
        "qualified_including_coarse": controls and not coarse_wrong,
        "qualified": controls,
        "price_tests": earlier,
        "ordered_passes": stages,
        "ranking_tests": ranking,
        "ranking_passes": controls and all(r["better"] for r in ranking.values()),
        "other": additional,
    }


def forecast_check(table, ledger):
    predictions = {
        (r["condition"], r["effect"], int(r["seed"]), r["arm"]): (
            int(r["raw_joint"]),
            int(r["matched_joint_of_24"]),
        )
        for r in ledger
    }
    result = {}
    for b in ("ten_all", "stopped_all"):
        keys = (b, "stopped")
        games = np.stack([table[k]["joint"].ravel() for k in keys], axis=1)
        estimates = np.array(
            [[predictions[*t, k] for k in keys] for t in sg.tasks()]
        ) / [1, 24]
        models = {
            name: texture_forecast.estimate(games, estimates[:, :, i])
            for i, name in enumerate(("raw", "matched"))
        }
        true = games[:, 1] - games[:, 0]
        guess = estimates[:, 1, 0] - estimates[:, 0, 0]
        result[b] = {
            "game": games.sum(0).tolist(),
            "change_pp": 100 * float(true.mean()),
            "changed": int(np.count_nonzero(true)),
            "raw_right_on_changes": int(((true != 0) & (true == guess)).sum()),
            "models": models,
        }
    return result


def calculate(source, scored):
    ledger = []
    banks = geometry.banks(source)
    data = geometry.replay(
        scored,
        sg.TAG,
        sg.panel(source=source, ledger=ledger),
        {"heldout": banks["heldout"]},
    )
    cost = prices(ledger)
    tables = {k: panel(data, k) for k in forecast.LEARNERS}
    result = {k: report(v, cost) for k, v in tables.items()}
    return {
        "costs": cost,
        **result,
        "predictions": forecast_check(tables["stock"], ledger),
    }


def evaluate(out, source, parts):
    stock.replay(
        out,
        parts or source,
        sg.TAG,
        sg.panel(source=source),
        shards=parts is not None,
        raw_wrong=True,
    )
    study.dump(out / (sg.TAG + ".json"), calculate(source, out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    evaluate(args.out, args.source, args.parts)
