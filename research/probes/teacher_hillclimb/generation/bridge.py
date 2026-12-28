"""Match the archived full-image game trial by trial on compact coordinates."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from . import forecast, packed, stock, votes
from .simulate import DATA

EXTRA = tuple(
    dict.fromkeys(a for t in forecast.CONTRASTS[:6] for a in t if a not in stock.ARMS)
)
TAGS = ("packed", "packed-extra")


def panel(shard=None, *, extra=False):
    for entry in stock.panel(shard, supplement=extra):
        if not extra or entry[1][3] in EXTRA:
            yield entry


def fit(out, shard, extra=False):
    require(
        packed.pilot(archive.read(DATA / "packed-pilot.json"))["qualified"],
        "unqualified compact game",
    )
    stock.fit_trials(out, shard, TAGS[extra], panel(shard, extra=extra), fit=packed.fit)


def summarize(rows, controls, full_seconds, packed_seconds):
    """The selection receipt, request order and raw reference must all agree."""
    require(
        all(np.isfinite(t) and t > 0 for t in (full_seconds, packed_seconds)),
        "invalid benchmark",
    )
    counts = {}
    table = {}
    for arm in (*stock.ARMS, *EXTRA):
        n = stock.N // 2 if arm.startswith("coarse") else stock.N
        expected = [k for k in stock.tasks() if k[2] % 1000 < n]
        sources = [[r for r in s if r["arm"] == arm] for s in (rows, controls)]
        indices = []
        for side in sources:
            require(
                [(r["condition"], r["effect"], int(r["seed"])) for r in side]
                == expected,
                "unmatched requests",
            )
            indices.append([tuple(str(r[k]) for k in stock.HEAD) for r in side])
            require(
                all(
                    int(r["nominal"]) in (0, 1)
                    and (int(r["teachers"]) == COUNT or not int(r["nominal"]))
                    for r in side
                ),
                "invalid verdict",
            )
        require(indices[0] == indices[1], "different choices")
        a, b = tuple(
            np.array([int(r["nominal"]) for r in side]).reshape(len(stock.CELLS), n)
            for side in sources
        )
        table[arm] = (a, b)
        counts[arm] = {
            "requests": len(expected),
            "packed": int(a.sum()),
            "stock": int(b.sum()),
            "same": int((a == b).sum()),
            "packed_only": int((a > b).sum()),
            "stock_only": int((b > a).sum()),
            "by_cell": {
                f"{c}/{e}": [int(x.sum()), int(y.sum())]
                for (c, e), x, y in zip(stock.CELLS, a, b, strict=True)
            },
        }

    comparisons = {}
    for left, right in forecast.CONTRASTS[:6]:
        raw = forecast.matrix(
            *(x - y for x, y in zip(table[left], table[right], strict=True))
        )
        raw["packed"] = raw.pop("fast")
        raw["stock_minus_packed"] = raw.pop("stock_minus_fast")
        comparisons[f"{left}_vs_{right}"] = raw
    tests = {
        "within_five_points": comparisons["agreement_vs_balanced"][
            "within_five_points"
        ],
        "matches_at_least_95_percent": all(
            counts[k]["same"] * 100 >= 95 * counts[k]["requests"]
            for k in ("balanced", "agreement")
        ),
        "clean": bool(table["clean"][0].sum(1).min() >= stock.N - 1),
        "specific": all(int(r["wrong"]) == 0 for r in rows),
        "at_least_twice_as_fast": 2 * packed_seconds <= full_seconds,
    }
    return {
        "arms": counts,
        "comparisons": comparisons,
        "checks": tests,
        "passes": all(tests.values()),
        "stock_cpu_seconds": full_seconds,
        "packed_cpu_seconds": packed_seconds,
        "speedup": round(full_seconds / packed_seconds, 3),
    }


def evaluate(out, source, parts=None):
    require(
        packed.pilot(archive.read(source / "packed-pilot.json"))["qualified"],
        "unqualified pilot",
    )
    panel_rows = (trial for extra in (False, True) for trial in panel(extra=extra))
    if parts is not None:
        weights = [r for tag in TAGS for r in stock.read_exports(parts, True, tag)]
    else:
        weights = stock.read_exports(source, False, "packed")
    rows = []
    for (task, head, scenes, _), saved in zip(panel_rows, weights, strict=True):
        n = len(stock.HEAD)
        require(
            len(saved) == len(stock.WEIGHTS) and saved[:n] == list(map(str, head)),
            "different packed request",
        )
        if len(scenes) == COUNT:
            w = np.asarray(saved[n:], dtype=float).reshape(packed.WIDTH, 3)
            require(np.isfinite(w).all(), "nonfinite packed weight")
        else:
            require(not any(saved[n:]), "packed fit on incomplete set")
            w = None
        rows.append(
            dict(
                zip(
                    stock.OUTCOMES,
                    ["packed", *head, *stock.metrics(task, w)],
                    strict=True,
                )
            )
        )
    controls = [
        dict(zip(stock.OUTCOMES, r, strict=True))
        for name in ("game", "ranking")
        for r in votes.records(source / f"{name}.csv", stock.OUTCOMES)
        if r[0] == "stock"
    ]
    times = archive.read(source / "packed-time.json")["cpu_seconds_by_shard"]
    require(
        len(times) == stock.SHARDS and all(t > 0 for t in times),
        "invalid packed timing",
    )
    full = archive.read(source / "timing.json")["matched"]["stock"]["total_cpu_seconds"]
    result = summarize(rows, controls, full, round(sum(times), 2))
    with (out / "packed-weights.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(stock.WEIGHTS)
        writer.writerows(weights)
    with (out / "packed.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=stock.OUTCOMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    study.dump(out / "packed.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--shard", type=int, choices=range(stock.SHARDS))
    parser.add_argument("--supplement", action="store_true")
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--parts", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "evaluate":
        evaluate(args.out, args.source, args.parts)
    elif args.shard is None:
        parser.error("supply --shard")
    else:
        fit(args.out, args.shard, args.supplement)
