"""Check the paired uncertainty on 1,000 requests without Monte Carlo sampling."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import few_game, simulate, sparse_game, staged_game, stock
from . import recovery_readout as rr

STUDIES = (
    "few",
    "few-display",
    "shrink",
    "combined",
    "retaught",
    "sparse",
    "staged",
    "sixteen",
)
BANKS = rr.METRICS[:3]


def distribution(delta):
    """PMF of the total difference from equally sized, independently resampled cells.

    The coefficients of each one-draw probability polynomial are the probabilities
    of a loss, tie and win. Multiplication adds independent draws. We store the
    total with an offset of one per draw to keep array indices nonnegative.
    """
    require(
        delta.ndim == 2 and delta.size and np.isin(delta, [-1, 0, 1]).all(),
        "expected paired differences",
    )
    p = np.ones(1, dtype=float)
    for group in delta:
        law = np.bincount(group.astype(int) + 1, minlength=3) / len(group)
        for _ in group:
            p = np.convolve(p, law)
    require(abs(float(p.sum()) - 1) < 1.0e-10, "lost probability mass")
    return p


def bounds(delta):
    """Inverse CDF of the stratified paired bootstrap, to floating-point precision."""
    cdf = distribution(delta).cumsum()
    cutoffs = np.array([0.025, 0.975])
    require(
        min(abs(cdf[:, None] - cutoffs).min(0)) > 1.0e-10,
        "quantile too close to an atom for this precision",
    )
    ends = np.searchsorted(cdf, cutoffs) - delta.size
    return (ends * 100 / delta.size).tolist()


def row_values(source, tags, mode):
    table = {}
    photo = tags[0] == "few-display"
    for tag in tags:
        suffix = "" if mode == "game" or photo else "-estimates"
        prefix = "map_" if mode == "direct" and photo else ""
        with (source / f"{tag}{suffix}.csv").open(newline="") as f:
            for row in csv.DictReader(f, strict=True):
                a = row["arm"]
                if a in ("lower", "higher"):
                    continue
                key = (row["condition"], row["effect"], int(row["seed"]))
                group = table.setdefault(a, {})
                require(key not in group, "duplicate request")
                hits = tuple(int(row[prefix + k]) for k in BANKS)
                require(
                    set(hits) <= {0, 1} and hits[2] == hits[0] * hits[1], "wrong score"
                )
                group[key] = hits
    price = "sparse" in tags
    tasks = list(sparse_game.tasks() if price else few_game.tasks())
    require(all(set(v) == set(tasks) for v in table.values()), "unmatched requests")
    if "staged" in tags:
        f = source / staged_game.PLAN
        require(
            archive.digest(f.read_bytes()) == staged_game.FROZEN, "changed purchases"
        )
        table["staged"] = {}
        with f.open(newline="") as p:
            for row, key in zip(csv.DictReader(p), tasks, strict=True):
                require(int(row["seed"]) == key[2], "different stopping decision")
                table["staged"][key] = table[row["winner"]][key]
    shape = (len(stock.CELLS), few_game.N, len(BANKS))
    return {a: np.array([v[k] for k in tasks]).reshape(shape) for a, v in table.items()}


def compare(first, second, reference):
    result = {}
    for i, label in enumerate(BANKS):
        summary = reference["metrics"][label]
        delta = first[..., i] - second[..., i]
        require(
            summary["wins"] == int((delta > 0).sum())
            and summary["losses"] == int((delta < 0).sum()),
            "different paired outcomes",
        )
        result[label] = bounds(delta)
    old = np.array([reference["metrics"][k]["interval_pp"] for k in BANKS])
    exact = np.array([result[k] for k in BANKS])
    return {
        "limits_pp": result,
        "max_endpoint_change_pp": round(float(np.abs(old - exact).max()), 5),
        "min_lower_pp": float(exact[:, 0].min()),
        "same_preservation_bound": bool(
            (old[:, 0].min() > -2) == (exact[:, 0].min() > -2)
        ),
        "same_positive_bound": bool((old[-1, 0] > 0) == (exact[-1, 0] > 0)),
    }


def evaluate(source, name):
    require(name in STUDIES, "unknown trial")
    tags = {
        "shrink": ("shrink", "few"),
        "retaught": ("retaught", "few"),
        "staged": ("staged", "sparse"),
        "sixteen": ("sixteen", "staged", "sparse"),
    }.get(name, (name,))
    report = archive.read(source / f"{name}.json")
    results = {}
    for mode in ("game",) if name == "combined" else ("game", "direct"):
        table = row_values(source, tags, mode)
        tests = report["comparisons"] if name == "combined" else report[mode]["tests"]
        if name == "shrink":
            tests = {**tests, **report[mode]["effects"]}
        if name == "sixteen":
            tests = {**tests, "pruned/shrunk": report[mode]["equal_price"]}
        comparisons = {}
        for pair, ref in tests.items():
            a, b = pair.split("/")
            comparisons[pair] = compare(table[a], table[b], ref)
        results[mode] = comparisons
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    study.dump(
        args.out / "precision.json", {a: evaluate(args.source, a) for a in STUDIES}
    )
