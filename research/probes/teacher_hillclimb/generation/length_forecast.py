"""Carry calibration errors across training examples in decorrelated coordinates."""

import argparse
import csv
from functools import cache
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..summarize import paired
from . import mode_game, simulate, stock, teaching, units, votes
from . import recovery as r
from . import recovery_game as game
from . import recovery_readout as rr

FILE = "length-forecast.csv"
COLUMNS = [*stock.HEAD, "first", "second"]
FROZEN = "4bb1410055d19ce64fcb108692f0f16c8f8318a957c0b7878878612d4dc20de9"


def transform(design, fields, scale):
    gram = design.gram(fields).mean(0) * scale**2
    return np.linalg.cholesky(gram + 1e-8 * np.eye(13)).T


def transport(w, matrix, norm, errors):
    """Use a common training length while preserving the new target direction."""
    signal = matrix @ w
    length = np.linalg.norm(signal)
    if length <= 1.0e-12:
        return None
    return np.linalg.solve(matrix, signal * (norm / length) + errors)


def plan(source):
    require(
        archive.digest((source / game.PLAN).read_bytes()) == game.FROZEN,
        "changed demonstrations or calibration forecasts",
    )
    for row in votes.records(source / game.PLAN, game.COLUMNS):
        yield dict(zip(game.COLUMNS, row, strict=True))


def predict(out, source):
    design = teaching.locked(source)
    photos = mode_game.first(source)

    @cache
    def calibration(e, fixed):
        w = units.goal(e)
        t = transform(design, *design.schedule(w, fixed))
        return np.linalg.norm(t @ w), t @ design.errors(e, fixed)

    rows = iter(plan(source))
    with (out / FILE).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for panel, c, e, seed in r.tasks():
            drawings, estimates = r.collect(source, panel, c, e, seed)
            for arm in r.ARMS[panel]:
                row = next(rows)
                meta = [row[k] for k in stock.HEAD]
                item = estimates[arm]
                require(
                    meta[:4] == [c, e, str(seed), arm]
                    and row["targets_sha256"] == item.record()[-1]
                    and row["panel"] == panel,
                    "different collection or estimate",
                )
                pred = None
                if item.weight is not None:
                    ids = tuple(map(int, row["fields"].split()))
                    t = transform(design, ids, float(row["scale"]))
                    pred = transport(
                        item.weight, t, *calibration(e, arm.startswith("fixed_"))
                    )
                bits = (
                    [0, 0]
                    if pred is None
                    else [r.score((drawings, photos), e, w)[2] for w in pred]
                )
                writer.writerow([*meta, *bits])
    require(next(rows, None) is None, "extra forecasts")


def quality(panel, data, ledger):
    result = rr.forecast(panel, data, ledger, (("length", 2),))["length"]
    errors = []
    for arm in ("paid", "fixed_paid"):
        y = data[arm][..., 2]
        a, b = (
            np.array([int(row[k]) for row in ledger[arm]]).reshape(y.shape) / 2
            for k in ("pilot", "length")
        )
        errors.append((a - y) ** 2 - (b - y) ** 2)
    # A request carries both answers. Converting to points keeps the same paired utility.
    delta = paired(np.mean(errors, axis=0))
    result["mse_reduction"] = delta["difference_pp"] / 100
    result["interval"] = [x / 100 for x in delta["interval_pp"]]
    result["better_individual"] = delta["interval_pp"][0] > 0
    return result


def evaluate(out, source):
    require(archive.digest((source / FILE).read_bytes()) == FROZEN, "changed forecast")
    outcomes = votes.records(source / "recovery.csv", [*stock.HEAD, *rr.METRICS])
    rows = votes.records(source / FILE, COLUMNS)
    data = {k: {a: [] for a in r.ARMS[k]} for k in r.PANELS}
    ledger = {k: {a: [] for a in r.ARMS[k]} for k in r.PANELS}
    for row, score, info in zip(rows, outcomes, plan(source), strict=True):
        k, arm = info["panel"], info["arm"]
        head = [info[tag] for tag in stock.HEAD]
        require(
            row[:-2] == score[: -len(rr.METRICS)] == head
            and set(row[-2:]) <= {"0", "1"},
            "mismatched or invalid forecast",
        )
        ledger[k][arm].append({**info, "length": int(row[-2]) + int(row[-1])})
        data[k][arm].append(list(map(int, score[-len(rr.METRICS) :])))
    results = {}
    for k in r.PANELS:
        shape = (len(r.CELLS[k]), r.N[k], len(rr.METRICS))
        answers = {a: np.asarray(y).reshape(shape) for a, y in data[k].items()}
        results[k] = quality(k, answers, ledger[k])
    study.dump(out / "length-forecast.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("predict", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (predict if args.stage == "predict" else evaluate)(args.out, args.source)
