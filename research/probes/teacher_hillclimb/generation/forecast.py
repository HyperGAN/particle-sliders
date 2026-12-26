"""Predict the change on a matched request, beyond absolute success rates."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from .. import pixels, study
from ..archive import require
from ..policy import COUNT
from ..summarize import paired
from . import stock, votes
from .simulate import DATA

CONTRASTS = (
    ("agreement", "balanced"),
    ("breadth", "balanced"),
    ("agreement", "breadth"),
    ("retry", "balanced"),
    ("agreement", "ablation"),
    ("coarse_agreement", "coarse_ablation"),
    ("trim", "agreement"),
    ("flex", "agreement"),
)
LEARNERS = ("fast", "stock")


def predict(out, shard):
    """Use the original game shard boundary, before any test scoring."""
    with (out / f"fast-{shard}.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(stock.WEIGHTS)
        for t, head, scenes, coef in stock.panel(shard):
            values = [""] * len(stock.field_study.COEF)
            if len(scenes) == COUNT:
                w = pixels.fit(t.gram[scenes], coef)
                values = w.ravel().tolist()
            writer.writerow([*head, *values])
            f.flush()


def verify(parts, source):
    exports = stock.read_exports(parts, True, tag="fast")
    expected = [
        row
        for row in votes.records(source / "game.csv", stock.OUTCOMES)
        if row[0] == "fast"
    ]
    digest = hashlib.sha256()
    for (t, head, scenes, _), line, prior in zip(
        stock.panel(), exports, expected, strict=True
    ):
        n = len(head)
        require(
            line[:n] == list(map(str, head)) and len(line) == len(stock.WEIGHTS),
            "different fast teacher selections",
        )
        if len(scenes) < COUNT:
            require(not any(line[n:]), "invalid fast fit")
            w = None
        else:
            w = np.array(line[n:], dtype=float).reshape(13, 3)
            require(np.isfinite(w).all(), "invalid fast parameters")
        actual = ["fast", *line[:n], *map(str, stock.metrics(t, w))]
        require(prior == actual, "prediction changed")
        digest.update((",".join(actual) + "\n").encode("ascii"))
    return {"attempts": len(expected), "outcomes_sha256": digest.hexdigest()}


def matrix(fast, game):
    """Rows are fast predictions, columns are game results, in order -1, 0, +1."""
    require(
        fast.shape == game.shape
        and fast.ndim == 2
        and np.isin(fast, [-1, 0, 1]).all()
        and np.isin(game, [-1, 0, 1]).all(),
        "invalid change",
    )
    counts = np.zeros((3, 3), dtype=int)
    np.add.at(counts, (fast + 1, game + 1), 1)
    error = paired(game - fast)
    lo, hi = error["interval_pp"]
    changed = game != 0
    return {
        "table": counts.tolist(),
        "requests": int(counts.sum()),
        "exact": int(np.trace(counts)),
        "game_changed": int(changed.sum()),
        "predicted_correct_direction": int((changed & (fast == game)).sum()),
        "fast": paired(fast),
        "stock": paired(game),
        "stock_minus_fast": error,
        "within_five_points": bool(lo > -5 and hi < 5),
    }


def evaluate(source):
    rows = []
    for label in ("game", "ranking", "budget"):
        rows.extend(
            dict(zip(stock.OUTCOMES, r, strict=True))
            for r in votes.records(source / f"{label}.csv", stock.OUTCOMES)
        )
    result = {}
    for left, right in CONTRASTS:
        n = stock.N // 2 if left.startswith("coarse") else stock.N
        keys = [t for t in stock.tasks() if t[2] % 1000 < n]
        values = {}
        for arm in (left, right):
            pair = []
            for learner in LEARNERS:
                group = [r for r in rows if r["arm"] == arm and r["learner"] == learner]
                require(
                    [(r["condition"], r["effect"], int(r["seed"])) for r in group]
                    == keys,
                    "missing or unordered forecast",
                )
                pair.append([tuple(r[k] for k in stock.HEAD) for r in group])
                x = np.array([int(r["nominal"]) for r in group])
                require(np.isin(x, [0, 1]).all(), "invalid first fit outcome")
                values[learner, arm] = x.reshape(len(stock.CELLS), n)
            require(pair[0] == pair[1], "different teachers")
        result[f"{left}_vs_{right}"] = matrix(
            *(values[k, left] - values[k, right] for k in LEARNERS)
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "verify", "evaluate"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "fit":
        if args.shard is None:
            parser.error("supply --shard")
        predict(args.out, args.shard)
    elif args.stage == "verify":
        study.dump(args.out / "fast-check.json", verify(args.out, args.source))
    else:
        study.dump(args.out / "forecast.json", evaluate(args.source))
