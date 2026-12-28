"""Recheck prices and test two scaled predictions on displayed 8-bit RGB."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from . import display_check as display
from . import few_game as game
from . import few_readout, simulate, stock, votes
from . import recovery_readout as rr
from .stream_readout import loss_bound

EXTRA = "few-scaled-display.csv"
COLUMNS = [*stock.HEAD, *rr.METRICS]


def generate(out, source, cache):
    rules = {a: ("small", v) for a, v in game.RATIO.items()}
    values = display.generate(out, source, cache, game, scale_from=rules)
    with (out / EXTRA).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        w.writerows(values)


def check(saved, extra, complete):
    require(
        saved[:6] == extra[:6]
        and set(extra[6:]) <= set("01")
        and int(extra[8]) == int(extra[6]) * int(extra[7]),
        "wrong scaled answer",
    )
    if not complete:
        require(not any(map(int, extra[6:])), "scaled a missing fit")
        return None
    return [v == w for v, w in zip(saved[6:10], extra[6:], strict=True)]


def evaluate(source):
    path = source / game.PLAN
    require(archive.digest(path.read_bytes()) == game.FROZEN, "different test")
    plan = votes.records(path, game.COLUMNS)
    actual = votes.records(source / "few-display.csv", display.COLUMNS)
    raw = [
        votes.records(source / name, COLUMNS)
        for name in ("few.csv", "few-estimates.csv")
    ]
    extra = iter(votes.records(source / EXTRA, COLUMNS))
    ledger = {a: [] for a in game.ARMS[game.TAG]}
    rows = {a: [] for a in ledger}
    agree = {a: [] for a in game.RATIO}
    for info, saved, y, z in zip(plan, actual, *raw, strict=True):
        require(info[:6] == saved[:6] == y[:6] == z[:6], "different display order")
        row = dict(zip(game.COLUMNS, info, strict=True))
        a = row["arm"]
        v = np.asarray([y[6:], z[6:], saved[6:10], saved[10:]], int)
        complete = int(row["teachers"]) == COUNT
        require(
            np.isin(v, (0, 1)).all()
            and np.array_equal(v[:, 0] * v[:, 1], v[:, 2])
            and (complete or not v.any()),
            "invalid displayed result",
        )
        if a in agree:
            agree[a].append(check(saved, next(extra), complete))
        else:
            ledger[a].append(row)
            rows[a].append(v)
    require(next(extra, None) is None, "extra dose check")
    shape = (len(stock.CELLS), game.N, len(rr.METRICS))
    raw_game, raw_map, fitted, supplied = [
        {a: np.asarray(v)[:, j].reshape(shape) for a, v in rows.items()}
        for j in range(4)
    ]
    output = {}
    for name, before, after in (
        ("game", raw_game, fitted),
        ("direct", raw_map, supplied),
    ):
        output[name] = {
            **few_readout.summarize(after, ledger),
            "changes": display.changes(before, after),
        }
    output["scaling"] = {}
    for a, v in agree.items():
        require(len(v) == game.CHECK * len(stock.CELLS), "missing dose check")
        measured = np.array([z for z in v if z is not None])
        hits = int(measured.all(1).sum())
        output["scaling"][a] = {
            "requests": len(v),
            "complete": len(measured),
            "agreements": measured.sum(0).tolist(),
            "all_agree": hits,
            "disagreement_upper_pp": loss_bound(len(measured) - hits, len(measured)),
            "passed": hits == len(v),
        }
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--cache", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.cache is None:
        study.dump(a.out / "few-display.json", evaluate(a.source))
    else:
        generate(a.out, a.source, a.cache)
