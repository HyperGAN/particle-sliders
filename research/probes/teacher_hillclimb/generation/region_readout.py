"""Paired transfer and cue controls for four changes to different parts of an image."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .. import study
from ..archive import require
from ..policy import COUNT
from ..summarize import paired
from . import region, simulate, stock
from . import region_game as game

COMPARISONS = (
    ("six", "top"),
    ("six", "shuffle"),
    ("six", "coarse"),
    ("top", "all"),
    ("prefer", "top"),
    ("six", "prefer"),
)


def contrast(scores, left, right):
    a, b = scores[left], scores[right]
    delta = a[:, :, 2] - b[:, :, 2]
    result = paired(delta)
    worst = int(delta.sum(1).min())
    result.update(
        {
            "worst_cell_pp": 100 * worst / region.N,
            "wrong_delta": int(a[:, :, 3].sum() - b[:, :, 3].sum()),
            "gain": bool(
                20 * delta.sum() >= delta.size and result["interval_pp"][0] > 0
            ),
        }
    )
    return result


def report(scores):
    counts = {}
    for arm, values in scores.items():
        require(
            values.shape == (len(region.CELLS), region.N, len(game.METRICS)),
            "wrong scores",
        )
        joint = values[:, :, 2]
        counts[arm] = {
            **dict(zip(game.METRICS, map(int, values.sum((0, 1))), strict=True)),
            "by_cell": {
                "/".join(cell): int(row.sum())
                for cell, row in zip(region.CELLS, joint, strict=True)
            },
            "by_regime": {
                c: int(joint[[k == c for k, _ in region.CELLS]].sum())
                for c in region.PROBABILITY
            },
        }
    tests = {
        f"{left}_vs_{right}": contrast(scores, left, right)
        for left, right in COMPARISONS
    }
    valid = (
        min(counts["clean"]["by_cell"].values()) >= 19 and not counts["clean"]["wrong"]
    )
    c = tests["six_vs_top"]
    passes = valid and c["gain"] and c["worst_cell_pp"] >= -5 and c["wrong_delta"] <= 0
    return {
        "counts": counts,
        "comparisons": tests,
        "valid": valid,
        "passes": passes,
        "reader_credited": valid
        and all(tests["six_vs_" + k]["gain"] for k in ("shuffle", "coarse")),
    }


def compare(fast, stock_scores):
    estimates = {}
    for other in ("top", "shuffle"):

        def delta(table, other=other):
            return table["six"][:, :, 2] - table[other][:, :, 2]

        truth = delta(stock_scores)
        prediction = delta(fast)
        error = paired(prediction - truth)
        lo, hi = error["interval_pp"]
        estimates[other] = {
            "bias_pp": error["difference_pp"],
            "interval_pp": [lo, hi],
            "changes": int(np.count_nonzero(truth)),
            "correct_changes": int(((truth != 0) & (truth == prediction)).sum()),
            "predicted_changes": int(np.count_nonzero(prediction)),
            "passes": lo >= -5 and hi <= 5,
        }
    return {
        "effects": estimates,
        "passes": all(x["passes"] for x in estimates.values()),
    }


def evaluate(out, source, parts=None):
    weights = stock.read_exports(parts or source, parts is not None, game.TAG)
    data = {k: {arm: [] for arm in region.ARMS} for k in ("fast", "stock")}
    details = []
    costs = []
    for (trial, info, boards), row in zip(game.checked(source), weights, strict=True):
        _, head, _, _ = trial
        require(list(map(str, head)) == row[: len(head)], "changed region trial order")
        values = row[len(head) :]
        w = None
        if head[4] == COUNT:
            w = np.asarray(values, dtype=float).reshape(13, 3)
            require(np.isfinite(w).all(), "invalid fit")
        else:
            require(not any(values), "trained a short collection")
        arm = head[3]
        fast = [int(info[k]) for k in game.METRICS]
        actual = game.score(boards, head[1], w)
        data["fast"][arm].append(fast)
        data["stock"][arm].append(actual)
        details.append([*head, *actual])
        if arm == "six":
            costs.append(int(info["renders"]))
    panels = {
        k: {
            arm: np.asarray(rows).reshape(len(region.CELLS), region.N, -1)
            for arm, rows in group.items()
        }
        for k, group in data.items()
    }
    result = {k: report(p) for k, p in panels.items()}
    result.update(
        {
            "renders": sum(costs) / len(costs),
            "short": sum(r[3] == "six" and r[4] < COUNT for r in details),
            "prediction": compare(panels["fast"], panels["stock"]),
        }
    )
    out.mkdir(parents=True, exist_ok=True)
    if parts is not None:
        write(out / "region-weights.csv", stock.WEIGHTS, weights)
    write(out / "region.csv", [*stock.HEAD, *game.METRICS], details)
    study.dump(out / "region.json", result)
    return result


def write(path, header, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--parts", type=Path)
    args = p.parse_args()
    evaluate(args.out, args.source, args.parts)
