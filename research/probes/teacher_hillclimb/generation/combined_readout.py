"""Measure the end-to-end change under identical prices, draws, trainer and tests."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from . import combined as start
from . import few_game as end
from . import geometry, minimum_readout, recovery, simulate, stock, votes
from . import recovery_readout as rr

FINAL = {
    "clean": "adaptive_exact",
    "small": "small",
    "reference": "reference",
    "full": "full",
}
METHODS = (*start.ARMS, *FINAL.values())
PAIRS = (
    ("full", "balanced"),
    ("small", "balanced"),
    ("full", "agreement"),
    ("agreement", "balanced"),
    ("breadth", "balanced"),
    ("agreement", "breadth"),
)
HEADER = [*stock.HEAD, "renders", "fast", "wrong_drawings", "wrong_photos", *rr.METRICS]


def score(boards, effect, weight):
    """Keep each bank's wrong-effect flag as well as the union."""
    a, b = (geometry.decisions(x, weight, effect) for x in boards)
    return list(map(int, [a[3], b[3], a[1], b[1], a[1] * b[1], max(a[3], b[3])]))


def finalists(source):
    path = source / end.PLAN
    require(archive.digest(path.read_bytes()) == end.FROZEN, "different final policies")
    plan = votes.records(path, end.COLUMNS)
    fits = stock.read_exports(source, False, end.TAG)
    answers = votes.records(source / "few.csv", [*stock.HEAD, *rr.METRICS])
    for meta, learned, score in zip(plan, fits, answers, strict=True):
        require(meta[:6] == score[:6] == learned[:6], "different final inputs")
        if meta[3] in FINAL:
            yield dict(zip(end.COLUMNS, meta, strict=True)), learned, score


def answers(source, saved):
    boards = geometry.bank(
        archive.read(source / rr.FILE),
        rr.FOLD,
        archive.read(source / "subjects-test.json")["source"],
    )
    final = iter(finalists(source))
    old = iter(votes.records(source / start.PLAN, start.COLUMNS))
    trials = iter(stock.fitted(saved, start.checked(source)))
    for c, e, seed in end.tasks():
        for a in start.ARMS:
            t, head, models = next(trials)
            meta = next(old)
            require(
                head[:4] == [c, e, seed, a] and list(map(str, head)) == meta[:6],
                "different ranking row",
            )
            raw = score((t.test, boards), e, models["stock"])
            yield [*head, int(meta[6]), int(meta[-1]), *raw]
        for a, name in FINAL.items():
            row, fit, previous = next(final)
            require(fit[:4] == [c, e, str(seed), a], "different final request")
            count = int(fit[4])
            if count == COUNT:
                w = np.asarray(fit[6:], float).reshape(13, 3)
                require(np.isfinite(w).all(), "nonfinite final coefficients")
            else:
                require(0 <= count < COUNT and not any(fit[6:]), "hidden short fit")
                w = None
            raw = score((t.test, boards), e, w)
            require(raw[2:] == list(map(int, previous[6:])), "changed final outcome")
            yield [
                c,
                e,
                seed,
                name,
                count,
                fit[5],
                int(row["renders"]),
                int(row["direct"]),
                *raw,
            ]
    require(
        all(next(it, None) is None for it in (final, old, trials)),
        "extra combined rows",
    )


def controls(ref, wrong):
    return {
        k: bool(
            ref[..., j].sum(axis=1).min() >= end.N - 1
            and not (wrong[..., j] if j < 2 else ref[..., 3]).any()
        )
        for j, k in enumerate(rr.METRICS[:3])
    }


def coverage(new, old, after, before):
    """Decompose the joint wins and losses without dropping any shortfalls."""
    result = {}
    for key, take in (
        ("both", new & old),
        ("new_only", new & ~old),
        ("old_only", ~new & old),
        ("neither", ~new & ~old),
    ):
        x, y = after[take], before[take]
        result[key] = {
            "requests": int(take.sum()),
            "before": int(y.sum()),
            "after": int(x.sum()),
            "wins": int((x > y).sum()),
            "losses": int((x < y).sum()),
        }
    return result


def compare(data, forecasts, prices, clean, complete):
    result = {}
    for a, b in PAIRS:
        test = rr.contrast(data[a], data[b], recovery.REGULAR)
        predicted = forecasts[a] - forecasts[b]
        actual = data[a][..., 2] - data[b][..., 2]
        delta = minimum_readout.accuracy(
            stock.CELLS, actual, predicted[..., None], calibrated=False
        )
        old = clean["clean"]
        new = clean["adaptive_exact"] if a in FINAL.values() else old
        validity = {k: old[k] and new[k] for k in old}
        cost = (
            prices[a] <= prices[b] if a != "small" else 5 * prices[a] <= 4 * prices[b]
        )
        result[a + "/" + b] = {
            **test,
            "forecast": delta,
            "controls": validity,
            "coverage": coverage(
                complete[a], complete[b], data[a][..., 2], data[b][..., 2]
            ),
            "render_cut_percent": 100 * (1 - prices[a] / prices[b]),
            "credited": validity["joint"] and test["gain"] and cost,
        }
    return result


def summarize(rows):
    data, forecasts, prices, counts = {}, {}, {}, {}
    complete, wrong = {}, {}
    shape = len(stock.CELLS), end.N
    for a in METHODS:
        records = [r for r in rows if r[3] == a]
        require(
            [tuple(r[:3]) for r in records] == list(end.tasks()),
            "different request order",
        )
        x = np.array([r[-4:] for r in records], int).reshape(*shape, 4)
        wrong[a] = np.array([r[8:10] for r in records], int).reshape(*shape, 2)
        complete[a] = np.array([r[4] == COUNT for r in records]).reshape(shape)
        require(
            np.isin(x, [0, 1]).all()
            and np.isin(wrong[a], [0, 1]).all()
            and np.array_equal(wrong[a].max(axis=-1), x[..., 3])
            and not x[~complete[a]].any()
            and np.array_equal(x[..., 0] * x[..., 1], x[..., 2]),
            "incorrect decisions",
        )
        data[a] = x
        forecasts[a] = np.array([r[7] for r in records]).reshape(shape)
        prices[a] = sum(r[6] for r in records)
        counts[a] = {
            **dict(zip(rr.METRICS, map(int, x.sum((0, 1))), strict=True)),
            "wrong_drawings": int(wrong[a][..., 0].sum()),
            "wrong_photos": int(wrong[a][..., 1].sum()),
            "predicted": int(forecasts[a].sum()),
            "short": sum(r[4] < COUNT for r in records),
            "renders": prices[a],
            "by_cell": {
                "/".join(k): v.sum(0).tolist()
                for k, v in zip(stock.CELLS, x, strict=True)
            },
        }
    clean = {a: controls(data[a], wrong[a]) for a in ("clean", "adaptive_exact")}
    return {
        "counts": counts,
        "controls": clean,
        "comparisons": compare(data, forecasts, prices, clean, complete),
    }


def evaluate(out, source, parts=None):
    saved = stock.read_exports(parts or source, parts is not None, start.TAG)
    rows = list(answers(source, saved))
    result = summarize(rows)
    for name, columns, table in (
        ("combined-weights.csv", stock.WEIGHTS, saved),
        ("combined.csv", HEADER, rows),
    ):
        with (out / name).open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(columns)
            writer.writerows(table)
    study.dump(out / "combined.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    evaluate(a.out, a.source, a.parts)
