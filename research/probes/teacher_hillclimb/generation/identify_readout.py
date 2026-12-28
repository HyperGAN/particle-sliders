"""Compare recovery of one requested name among four, including every missing fit."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..summarize import paired
from . import identify as game
from . import simulate, votes

NAMES = game.trial.NAMES
METHODS = (*game.MAPS, "generated")


def decode(catalog, records):
    choices = defaultdict(list)
    for reader in votes.READERS:
        for j, g, image, labels in game.assignments(catalog.values(), reader):
            row = next(records, [])
            require(
                row[:-1] == [reader, j, g, image, *labels]
                and row[-1] in (*game.LABELS, "unsure", "unreadable"),
                "wrong id, label order or vote",
            )
            choice = row[-1]
            name = (
                labels[game.LABELS.index(choice)] if choice in game.LABELS else choice
            )
            choices[g, image].append(name)
    require(
        next(records, None) is None and all(len(v) == 3 for v in choices.values()),
        "extra or incomplete votes",
    )
    return dict(choices)


def observations(catalog, decisions):
    data = {}
    report = {}
    for method in METHODS:
        matrix = []
        misses = []
        voters = np.zeros(3, dtype=int)
        labels = {}
        for name in NAMES:
            actual = []
            missing = []
            names = []
            for scene in game.DONORS if method == "generated" else game.PHOTOS:
                key = catalog[method, name, scene]
                absent = not key[1]
                selected = ["missing"] * 3 if absent else decisions[key]
                majority, n = Counter(selected).most_common(1)[0]
                picked = majority if n >= 2 else "split"
                actual.append(int(picked == name))
                voters += np.array([v == name for v in selected])
                missing.append(int(absent))
                names.append(picked)
            matrix.append(actual)
            misses.append(missing)
            labels[name] = names
        correct = np.array(matrix)
        missing = np.array(misses, dtype=bool)
        totals = correct.sum(axis=1)
        require(
            correct.shape == missing.shape == (8, 8) and not correct[missing].any(),
            "wrong number or impossible hit",
        )
        data[method] = (correct, missing)
        report[method] = {
            "majority": labels,
            "correct": int(totals.sum()),
            "per_reader": voters.tolist(),
            "by_name": dict(zip(NAMES, totals.tolist(), strict=True)),
            "missing": int(missing.sum()),
            "qualifies": bool(totals.sum() >= 52 and min(totals) >= 4),
        }
    preset = data["preset"][0].reshape(2, 4, 8)
    require(
        int(preset.sum(axis=1).max()) <= 1, "different decisions for identical presets"
    )
    return data, report


def contrast(first, second):
    a, missing_a = first
    b, missing_b = second
    both = ~(missing_a | missing_b)
    diff = a - b
    return {
        "net": int(diff.sum()),
        "gains": int((diff > 0).sum()),
        "losses": int((diff < 0).sum()),
        "family_net": diff.reshape(2, 4, 8).sum(axis=(1, 2)).tolist(),
        "name_net": diff.sum(axis=1).tolist(),
        "paired": int(both.sum()),
        "both_available": [int(v[both].sum()) for v in (a, b)],
        "interval_names_pp": paired(diff.mean(1)[None, :])["interval_pp"],
        "interval_scenes_pp": paired(diff.mean(0)[None, :])["interval_pp"],
    }


def comparisons(data, stats):
    results = {}
    for a, b in (
        ("all", "specific"),
        ("four", "specific"),
        ("four", "all"),
        ("four_direct", "all_direct"),
        ("ink_direct", "ink"),
        ("ink_direct", "all"),
        ("ink", "all"),
        ("all", "preset"),
        ("four_direct", "four"),
        ("all_direct", "all"),
    ):
        results[a + "/" + b] = contrast(data[a], data[b])
    for a in ("all", "four"):
        test = results[a + "/specific"]
        test["useful"] = (
            stats[a]["qualifies"]
            and test["net"] >= 8
            and min(test["family_net"]) >= 2
            and test["interval_names_pp"][0] > 0
        )
    smaller = results["four/all"]
    smaller["saved"] = (
        stats["four"]["qualifies"]
        and stats["all"]["qualifies"]
        and smaller["net"] >= -2
        and min(smaller["name_net"]) >= -2
    )
    accuracy = {}
    for a in ("four", "all"):
        x = data[a][0]
        forecast = data[a + "_direct"][0]
        accuracy[a] = int((x == forecast).sum())
    diff = results["four_direct/all_direct"]["net"] - smaller["net"]
    return {
        "tests": results,
        "screen": {
            "agreement": accuracy,
            "net_error": diff,
            "accurate": min(accuracy.values()) >= 60 and abs(diff) <= 1,
        },
    }


def report(source):
    catalog = game.validate(source, source)
    path = source / game.VOTES
    decisions = decode(catalog, votes.records(path, game.COLUMNS))
    data, stats = observations(catalog, decisions)
    return {
        "votes_sha256": archive.digest(path.read_bytes()),
        "images": len(decisions),
        "choices": dict(Counter(z for x in decisions.values() for z in x)),
        "methods": stats,
        **comparisons(data, stats),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    stats = report(args.source)
    study.dump(args.out / "identify.json", stats)
    for arm, result in stats["methods"].items():
        print(arm, result["correct"], result["by_name"])
