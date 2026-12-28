"""Use the adaptive exact control for comparisons with a common teaching method."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from . import (
    combined_readout,
    few_game,
    minimum_readout,
    recovery,
    retaught,
    simulate,
    stock,
    votes,
)
from . import recovery_readout as rr

PAIRS = (
    ("agreement", "balanced"),
    ("breadth", "balanced"),
    ("agreement", "breadth"),
    ("full", "balanced"),
    ("full", "agreement"),
    ("small", "balanced"),
)
NAMES = (*few_game.ARMS[few_game.TAG], *retaught.ARM_NAMES)


def earlier(source, filename):
    plan = source / few_game.PLAN
    require(archive.digest(plan.read_bytes()) == few_game.FROZEN, "different finalists")
    records = votes.records(plan, few_game.COLUMNS)
    answers = votes.records(source / filename, [*stock.HEAD, *rr.METRICS])
    arms = few_game.ARMS[few_game.TAG]
    ledger, scores = ({a: [] for a in arms} for _ in range(2))
    for row, previous in zip(records, answers, strict=True):
        require(row[:6] == previous[:6], "different finalist result")
        if row[3] in arms:
            ledger[row[3]].append(dict(zip(few_game.COLUMNS, row, strict=True)))
            scores[row[3]].append(list(map(int, previous[6:])))
    return ledger, scores


def forecast(data, ledger):
    result = {}
    for name, size in (("direct", 1), ("pilot", 2)):
        predicted, matched = {}, {}
        for a in NAMES:
            raw = np.array([int(r[name]) for r in ledger[a]])
            require(
                np.isin(raw, np.arange(size + 1)).all(), "invalid success prediction"
            )
            predicted[a] = raw.reshape(data[a].shape[:2]) / size
            matched[a] = int(((predicted[a] > 0.5) == data[a][..., 2]).sum())
        tests = {}
        for a, b in PAIRS:
            actual = data[a][..., 2] - data[b][..., 2]
            gain = predicted[a] - predicted[b]
            rates = minimum_readout.accuracy(
                stock.CELLS, actual, gain[..., None], calibrated=False
            )
            calls = (predicted[a] > 0.5).astype(int) - (predicted[b] > 0.5).astype(int)
            changed = int(np.count_nonzero(actual))
            correct = int(((actual != 0) & (actual == calls)).sum())
            tests[a + "/" + b] = {
                **rates,
                "changed": changed,
                "correct": correct,
                "individual": bool(
                    changed
                    and 5 * correct >= 4 * changed
                    and 100 * min(matched[a], matched[b]) >= 95 * actual.size
                ),
            }
        result[name] = {"matched": matched, "tests": tests}
    return result


def summarize(data, ledger):
    complete, prices, stats = {}, {}, {}
    for a in NAMES:
        entries = ledger[a]
        require(
            [(r["condition"], r["effect"], int(r["seed"])) for r in entries]
            == list(few_game.tasks()),
            "different comparison group",
        )
        x = data[a]
        complete[a] = np.array([int(r["teachers"]) == COUNT for r in entries]).reshape(
            x.shape[:2]
        )
        require(
            np.isin(x, [0, 1]).all()
            and not x[~complete[a]].any()
            and np.array_equal(x[..., 0] * x[..., 1], x[..., 2]),
            "invalid paired outcomes",
        )
        prices[a] = sum(int(r["renders"]) for r in entries)
        stats[a] = {
            **dict(zip(rr.METRICS, map(int, x.sum((0, 1))), strict=True)),
            "short": int((~complete[a]).sum()),
            "renders": prices[a],
            "minimum": int(x[..., 2].sum(axis=1).min()),
        }
    controls = rr.passed_clean(data["clean"])
    tests = {}
    for a, b in PAIRS:
        new, old = data[a], data[b]
        change = rr.contrast(new, old, recovery.REGULAR)
        price = (
            5 * prices[a] <= 4 * prices[b]
            if a == "small"
            else prices[a] == prices[b] == 96000
        )
        tests[a + "/" + b] = {
            **change,
            "coverage": combined_readout.coverage(
                complete[a], complete[b], new[..., 2], old[..., 2]
            ),
            "credited": controls and change["gain"] and price,
        }
    return {"counts": stats, "controls": controls, "tests": tests}


def evaluate(out, source, parts=None):
    tag = retaught.TAG
    full, ledger, direct = rr.replay(
        out, source, parts, tag, {tag: retaught.ARM_NAMES}, retaught.checked(source)
    )
    result = {}
    shape = (len(stock.CELLS), few_game.N, len(rr.METRICS))
    for key, answers, name in (
        ("game", full, "few.csv"),
        ("direct", direct, "few-estimates.csv"),
    ):
        decisions, counts = earlier(source, name)
        log = {**decisions, **ledger[tag]}
        data = {
            a: np.asarray(x).reshape(shape)
            for a, x in {**counts, **answers[tag]}.items()
        }
        result[key] = summarize(data, log)
        if key == "game":
            result["forecasts"] = forecast(data, log)
    study.dump(out / "retaught.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    evaluate(a.out, a.source, a.parts)
