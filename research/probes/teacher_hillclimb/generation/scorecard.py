"""Count joint successes and price targeted judgments without repeating a fit."""

import argparse
import csv
import json
import math
from pathlib import Path

# This path intentionally needs only the Python standard library.
HERE = Path(__file__).resolve().parent
COLUMNS = ("condition", "effect", "seed", "arm", "teachers", "selection_sha256")
EFFECTS = ("prismatic", "cyanotype")
CONDITIONS = ("scarce", "unmasked", "weak", "null", "reversal")
LOCATIONS = ("interior", "rim", "displaced", "background")
PANELS = {
    "selection": (
        1810000,
        ("retaught", "few", "shrink"),
        {
            "balanced": "Original rank",
            "breadth": "Wider",
            "agreement": "Agreement",
            "full": "Full review",
            "reference": "Plain 16",
            "shrunk": "Shrunk 16",
            "plain": "Plain 12",
            "small": "Shrunk 12",
        },
    ),
    "price": (
        2110000,
        ("sparse", "staged", "sixteen"),
        {
            "shrunk": "Shrunk 16",
            "pruned": "Pruned 16",
            "reference": "Shrunk 12",
            "twelve": "Pruned 12",
            "plain": "Plain eight",
            "eight": "Eight",
            "first": "Ask first",
            "selective": "Selective",
            "ungraded": "No grades",
            "six": "Six",
            "four": "Four",
            "staged": "Adaptive",
        },
    ),
    "teaching": (
        2110000,
        ("product",),
        {
            "fixed_ungraded": "Fixed, no grades",
            "fixed_eight": "Fixed, graded",
            "ungraded": "Adapt, no grades",
            "eight": "Adapt, graded",
        },
    ),
    "placement": (
        2510000,
        ("placement",),
        {
            "earlier": "Earlier 16",
            "sixteen": "Pruned 16",
            "eight": "Start at eight",
            "both": "Both strong",
            "fixed_both": "Fixed fields",
        },
    ),
}
FIELDS = ("game", "direct", "forecast", "short", "wrong", "renders", "grades")


def check(value, reason):
    if not value:
        raise ValueError(reason)


def observation(plan, trained, direct, forecast="pilot"):
    key = [plan[col] for col in COLUMNS]
    check(
        all([v[col] for col in COLUMNS] == key for v in (trained, direct)),
        "different fits",
    )
    short = int(int(plan["teachers"]) < 16)
    for record in (trained, direct):
        a, b, ok, wrong = (
            int(record[k]) for k in ("drawings", "photos", "joint", "wrong")
        )
        check(
            {a, b, ok, wrong} <= {0, 1}
            and ok == a * b
            and not (short and any((a, b, wrong))),
            "invalid outcome",
        )
    paid = int(plan["renders"])
    count = int(plan["targeted_pairs"]) + len(plan["votes"])
    prediction = int(plan[forecast])
    check(
        0 <= count <= paid <= 96 and prediction in (0, 1, 2),
        "invalid price or forecast",
    )
    return (
        int(trained["joint"]),
        int(direct["joint"]),
        prediction / 2,
        short,
        int(trained["wrong"]),
        paid,
        count,
    )


def chosen(plan, hashes, results, key):
    arm = plan["winner"]
    check(
        arm in ("four", "six", "eight", "twelve")
        and hashes.get((arm, key)) == plan["chosen_sha256"],
        "unmatched adaptive purchase",
    )
    return results[arm][key]


def selective(plan, hashes, results, key):
    """Inherit the chosen outcomes but charge only for the observed prefix."""
    winner = plan["winner"]
    cost = len(plan["votes"])
    check(
        plan["arm"] in ("selective", "first")
        and winner == ("ungraded" if cost <= 1 else "eight")
        and hashes.get((winner, key)) == plan["chosen_sha256"]
        and cost <= results["eight"][key][-1],
        "unmatched selective review",
    )
    return (*results[winner][key][:-1], cost)


def design(panel):
    if panel == "placement":
        return ("common", "rare"), LOCATIONS, 125
    return CONDITIONS, EFFECTS, 100


def with_teaching_forecast(plan, fixed, adaptive, digest):
    """Both demonstrations must use the same estimate, purchases and grade budget."""
    estimate = int(plan["adaptive_product"])
    check(
        plan["adaptive_selection"] == digest
        and fixed[1] == adaptive[1]
        and fixed[3] == adaptive[3]
        and fixed[5:] == adaptive[5:]
        and int(plan["adaptive_pilot"]) == 2 * adaptive[2]
        and estimate in (0, 1, 2),
        "different purchase, direct result or calibration",
    )
    return (*adaptive[:2], estimate / 2, *adaptive[3:])


def load(source, panel):
    start, files, labels = PANELS[panel]
    results = {name: {} for name in (*labels, "clean")}
    hashes = {}
    prediction = "product" if panel in ("teaching", "placement") else "pilot"
    if panel == "teaching":
        prices = load(source, "price")
        results["clean"] = prices["clean"]
        with (source / "sparse-plan.csv").open() as f:
            hashes = {
                (v["arm"], int(v["seed"])): v["selection_sha256"]
                for v in csv.DictReader(f)
            }
    for prefix in files:
        with (
            (source / (prefix + "-plan.csv")).open() as p,
            (source / (prefix + ".csv")).open() as t,
            (source / (prefix + "-estimates.csv")).open() as d,
        ):
            for plan, game, direct in zip(
                csv.DictReader(p), csv.DictReader(t), csv.DictReader(d), strict=True
            ):
                name = plan["arm"]
                if name in ("lower", "higher") and prefix == "few":
                    continue
                check(name in results and name != "staged", "unknown comparison")
                key = (plan["condition"], plan["effect"], int(plan["seed"]))
                check(key not in results[name], "repeated request")
                results[name][key] = observation(plan, game, direct, prediction)
                if panel == "teaching":
                    a = name.removeprefix("fixed_")
                    check(
                        a in ("eight", "ungraded") and a != name, "unexpected fixed arm"
                    )
                    results[a][key] = with_teaching_forecast(
                        plan, results[name][key], prices[a][key], hashes[a, key[2]]
                    )
                if panel == "price":
                    hashes[name, key] = plan["selection_sha256"]
                    if prefix == "staged":
                        check(name == "four", "unexpected fourth purchase")
                        results["staged"][key] = chosen(plan, hashes, results, key)
    if panel == "price":
        with (source / "selective-plan.csv").open() as f:
            for row in csv.DictReader(f):
                key = (row["condition"], row["effect"], int(row["seed"]))
                item = selective(row, hashes, results, key)
                check(key not in results[row["arm"]], "repeated review")
                results[row["arm"]][key] = item
    conditions, effects, size = design(panel)
    expected = {
        (c, e, start + 1000 * (i * len(effects) + j) + k)
        for i, c in enumerate(conditions)
        for j, e in enumerate(effects)
        for k in range(size)
    }
    check(
        all(r.keys() == expected for r in results.values()), "missing paired requests"
    )
    # Reconcile the prices and observed outcomes against the full scoring pipeline.
    report = json.loads((source / (files[0] + ".json")).read_text())
    if panel == "teaching":
        for arm in labels:
            row = report["main"]["counts"][arm]
            total = subtotal(list(results[arm].values()))
            check(
                (total[0], total[2], total[3], total[4])
                == (
                    row["joint"],
                    row["forecasts"]["product"]["expected"],
                    row["short"],
                    row["wrong"],
                ),
                "different teaching results",
            )
        return results
    larger = json.loads((source / (files[-1] + ".json")).read_text())
    improved = ("shrunk", "plain") if panel == "selection" else ("shrunk", "pruned")
    adaptive = (
        json.loads((source / "staged.json").read_text()) if panel == "price" else None
    )
    special = (
        json.loads((source / "selective.json").read_text())
        if panel == "price"
        else None
    )
    for arm, items in results.items():
        for index, key in enumerate(("game", "direct")):
            study = adaptive if arm in ("four", "staged") else report
            if arm in improved:
                study = larger
            if arm in ("selective", "first"):
                study = special
            row = study[key]["counts"][arm]
            check(
                [sum(v[i] for v in items.values()) for i in (index, 3, 5)]
                == [row[v] for v in ("joint", "short", "renders")]
                and (index or sum(v[4] for v in items.values()) == row["wrong"])
                and (
                    panel != "price"
                    or sum(v[6] for v in items.values()) == row["grades"]
                )
                and (
                    panel != "placement"
                    or (
                        sum(v[6] for v in items.values()) == row["location_checks"]
                        and sum(v[2] for v in items.values())
                        == report["forecast"]["product"]["totals"][arm]
                    )
                ),
                "different headline counts",
            )
    return results


def subtotal(rows):
    check(bool(rows), "no selected requests")
    return [sum(values) for values in zip(*rows, strict=True)]


def pack(source, panel):
    _, _, names = PANELS[panel]
    results = load(source, panel)
    cells = []
    conditions, effects, _ = design(panel)
    for condition in conditions:
        for effect in effects:
            keys = sorted(k for k in results["clean"] if k[:2] == (condition, effect))
            matrix = {name: [items[k] for k in keys] for name, items in results.items()}
            totals = {n: subtotal(v) for n, v in matrix.items()}
            wins = {
                name: {
                    other: sum(
                        a[0] > b[0] for a, b in zip(rows, matrix[other], strict=True)
                    )
                    for other in names
                }
                for name, rows in matrix.items()
                if name in names
            }
            cells.append(
                {
                    "condition": condition,
                    "effect": effect,
                    "n": len(keys),
                    "totals": totals,
                    "wins": wins,
                }
            )
    return {"names": names, "cells": cells}


def summary(data, grade_cost):
    check(math.isfinite(grade_cost) and 0 <= grade_cost <= 1000000, "invalid price")
    cells = data["cells"]
    n = sum(r["n"] for r in cells)
    lines = [
        f"{n:,} paired requests at {grade_cost:g} renders per targeted judgment.",
        "Method          Trained  Direct  Wrong  Short  Renders  Grades  Combined",
    ]
    for key, name in data["names"].items():
        ok, direct, _, short, wrong, cost, count = subtotal(
            [r["totals"][key] for r in cells]
        )
        lines.append(
            f"{name:15} {ok:7d} {direct:7d} {wrong:6d} {short:6d} {cost / n:8.3f} {count / n:7.3f} {(cost + grade_cost * count) / n:9.3f}"
        )
    return "\n".join(lines)


def write(out, records):
    body = json.dumps(records, separators=(",", ":"), allow_nan=False)
    check("<" not in body and ">" not in body, "unexpected markup")
    template = (HERE / "scorecard.html").read_text()
    check(template.count("/*TABLES*/") == 1, "missing data slot")
    out.mkdir(parents=True, exist_ok=True)
    (out / "costs.html").write_text(template.replace("/*TABLES*/", body))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "results")
    parser.add_argument(
        "--grade-cost",
        type=float,
        default=0,
        help="Renders equivalent to one targeted review.",
    )
    parser.add_argument(
        "--html", type=Path, help="Output folder for an offline calculator."
    )
    args = parser.parse_args()
    records = {k: pack(args.source, k) for k in PANELS}
    for k, v in records.items():
        print(k.title(), summary(v, args.grade_cost), sep="\n")
    print(
        "First four counts include all attempts. Last three columns are mean costs per request."
    )
    print(
        "Price and teaching use the same draws. Cost excludes routine checks and training."
    )
    print(
        "All plans use 16 demonstrations. Only the fixed alternatives use the old fields."
    )
    if args.html:
        write(args.html, records)


if __name__ == "__main__":
    main()
