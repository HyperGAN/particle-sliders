"""Can we reuse the fit at 100% to predict the game at 95%?"""

import argparse
import csv
from pathlib import Path

import numpy as np

from .. import archive, field_control, pixels, study
from ..archive import require
from ..policy import COUNT
from ..summarize import paired
from . import geometry, quantized, simulate, stock, votes
from . import recovery as r
from . import recovery_game as game
from . import recovery_readout as readout
from . import strength_trial as trial

PRICES = ("paid", "full")
COLUMNS = [
    *stock.HEAD,
    "same_inputs",
    "same_targets",
    "input_error",
    "target_error",
    "scale_error",
]
FILE = "scaling-inputs.csv"


def training_arrays(job):
    """Repeat the whitening in field.fit up to the float32 tensors entering the game."""
    task, _, scenes, coef = job
    x, y = game.demonstration(task, scenes, coef)
    gram = (x.transpose(0, 2, 1) @ x).mean(0)
    basis = np.linalg.inv(np.linalg.cholesky(gram + 1e-8 * np.eye(13)).T)
    return (x @ basis).astype(np.float32), y.astype(np.float32)


def checks(left, right):
    a, _, _, w = left
    b, _, _, v = right
    require(
        a.seed == b.seed and a.fields == b.fields and np.array_equal(v, 0.95 * w),
        "incompatible strength pair",
    )
    x, y = training_arrays(left)
    u, t = training_arrays(right)
    return [
        int(x.tobytes() == u.tobytes()),
        int(y.tobytes() == t.tobytes()),
        float(np.max(abs(x - u))),
        float(np.max(abs(y - t))),
        abs(a.scale - 0.95 * b.scale),
    ]


def inputs(out, source):
    require(not field_control.locked()["rotate"], "unexpected rotation")
    rows = iter(trial.checked(source))
    with (out / FILE).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for _ in trial.tasks():
            jobs = {k: next(rows)[0] for k in trial.ARMS}
            for price in PRICES:
                a, b = jobs[price], jobs[price + "95"]
                require((a[3] is None) == (b[3] is None), "unmatched incomplete set")
                writer.writerow([*a[1], *([""] * 5 if a[3] is None else checks(a, b))])
    require(next(rows, None) is None, "extra scheduled strengths")


def agreement(y, z, proposed):
    """Success before the reduction, after retraining and after simply scaling."""
    require(
        y.shape == z.shape == proposed.shape == (len(stock.CELLS), trial.N, 4)
        and all(np.isin(a, (0, 1)).all() for a in (y, z, proposed)),
        "invalid indicator arrays",
    )
    diff = proposed - z
    misses = paired(diff[..., 2])
    lo, hi = misses["interval_pp"]
    exact = (diff == 0).all(-1)
    return {
        "joint": [int(t[..., 2].sum()) for t in (y, z, proposed)],
        "retrained_gain": paired(z[..., 2] - y[..., 2]),
        "scaled_gain": paired(proposed[..., 2] - y[..., 2]),
        "scaled_minus_retrained": misses,
        "agreements": dict(
            zip(readout.METRICS, map(int, (diff == 0).sum((0, 1))), strict=True)
        ),
        "all_four": int(exact.sum()),
        "usable": bool(lo > -2 and hi < 2 and exact.mean() >= 0.99),
    }


def describe(rows):
    x, y = np.asarray([[int(v) for v in details[:2]] for details, _, _ in rows]).T
    errors = np.array([[float(v) for v in details[2:]] for details, _, _ in rows])
    rel = [np.linalg.norm(a - b) / np.linalg.norm(b) for _, a, b in rows]
    require(np.isfinite(rel).all() and np.isfinite(errors).all(), "nonfinite errors")
    return {
        "complete": len(rows),
        "same_inputs": int(x.sum()),
        "same_targets": int(y.sum()),
        "max_input_error": float(errors[:, 0].max()),
        "max_target_error": float(errors[:, 1].max()),
        "max_scale_error": float(errors[:, 2].max()),
        "same_exports": sum(a.tobytes() == b.tobytes() for _, a, b in rows),
        "max_coefficient_error": float(max(abs(a - b).max() for _, a, b in rows)),
        "relative_errors": np.quantile(rel, [0.5, 0.95, 1.0]).tolist(),
    }


def evaluate(out, source):
    require(
        archive.digest((source / trial.PLAN).read_bytes()) == trial.FROZEN, "wrong plan"
    )
    plan = iter(votes.records(source / trial.PLAN, trial.COLUMNS))
    receipts = iter(votes.records(source / FILE, COLUMNS))
    saved = iter(stock.read_exports(source, False, trial.TAG))
    scores = iter(
        votes.records(source / (trial.TAG + ".csv"), [*stock.HEAD, *readout.METRICS])
    )
    photos = geometry.bank(
        archive.read(source / readout.FILE),
        readout.FOLD,
        archive.read(source / "subjects-test.json")["source"],
    )
    perf = {k: [] for k in PRICES}
    pairs = {k: [] for k in PRICES}
    with (out / "scaling.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([*stock.HEAD, *readout.METRICS])
        for c, e, seed in trial.tasks():
            drawings = np.stack(
                [pixels.scene(2, *key)[0] for key in quantized.indices(seed)]
            )
            boards = drawings, photos
            heads, estimates, actual = {}, {}, {}
            for arm in trial.ARMS:
                row, weight, result = next(plan), next(saved), next(scores)
                require(
                    row[:4] == [c, e, str(seed), arm]
                    and row[:6] == weight[:6] == result[:6],
                    "unpaired exports",
                )
                if int(row[4]) < COUNT:
                    require(not any(weight[6:]), "unexpected fit")
                    w = None
                else:
                    w = np.asarray(weight[6:], dtype=float).reshape(13, 3)
                    require(np.isfinite(w).all(), "nonfinite export")
                heads[arm] = row[:6]
                estimates[arm] = w
                actual[arm] = r.score(boards, e, w)
                require(actual[arm] == list(map(int, result[6:])), "incorrect score")
            for price in PRICES:
                check = next(receipts)
                require(check[:6] == heads[price], "mismatched training receipt")
                adjusted = price + "95"
                w, new = estimates[price], estimates[adjusted]
                require((w is None) == (new is None), "unmatched fit")
                forecast = None if w is None else 0.95 * w
                predicted = r.score(boards, e, forecast)
                writer.writerow([*heads[price], *predicted])
                perf[price].append([actual[price], actual[adjusted], predicted])
                if new is not None:
                    pairs[price].append((check[6:], forecast, new))
                else:
                    require(not any(check[6:]), "check on missing fit")
    require(
        all(next(t, None) is None for t in (plan, receipts, saved, scores)),
        "extra records",
    )
    summary = {}
    for k in PRICES:
        a = np.array(perf[k]).reshape(len(stock.CELLS), trial.N, 3, 4)
        summary[k] = {**describe(pairs[k]), **agreement(*a.transpose(2, 0, 1, 3))}
    study.dump(out / "scaling.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("inputs", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (inputs if args.stage == "inputs" else evaluate)(args.out, args.source)
