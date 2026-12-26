"""Apply the locked human rules to unseen edits, with an optional native audit."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .metrics import report
from .panels import file_hash
from .ranking import Panels, Rule, fit, read_rows
from .study import for_target, predictions_csv, write_json

RESULTS = Path(__file__).parent / "results"


def predict(rows, results=RESULTS):
    """Only a candidate's features, generator and input-derived request type are used."""
    settings = json.loads((results / "selection.json").read_text())
    human = results / "editreward.csv"
    if file_hash(human) != settings["input_sha256"]:
        raise ValueError("human input differs from lock")
    dev = read_rows(human)
    models = np.array([r["model"] for r in rows])
    intents = np.array([r["kind"] for r in rows])
    scores = {}
    for target in ("reference", "effect"):
        config = settings["targets"][target]
        data = for_target(dev, target)
        for arm, rule in config["arms"].items():
            model = fit(data, np.ones(data.n, bool), Rule.from_dict(rule))
            evidence = np.array([[float(r[k]) for k in model.names] for r in rows])
            scores[target + "_" + arm] = model.predict(evidence, models, intents)
        scores[target + "_selected"] = scores[target + "_" + config["selected"]]
    return scores


def evaluate(results, output):
    data = Panels(read_rows(results / "native.csv"))
    if not data.native or data.n != 56 or set(data.models) != {"anima"}:
        raise ValueError("expected native Anima panels")
    if set(data.models) & {r["model"] for r in read_rows(results / "editreward.csv")}:
        raise ValueError("expected an unseen generator")
    scores = dict(
        control=data.control(), literal=data.x["siglip_gain"], **predict(data.rows, results)
    )
    use = np.ones(data.n, bool)
    # Contrast with Studio. The human shared fits differ by objective.
    records = report(data, scores, use, baselines=("control",))
    records["native_sha256"] = file_hash(results / "native.csv")
    records["lock_sha256"] = file_hash(results / "selection.json")
    output.mkdir(exist_ok=True, parents=True)
    write_json(output / "transfer-results.json", records)
    predictions_csv(output / "transfer-predictions.csv", data, scores, use)
    return records


def score_table(path, results):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or len({(r["panel"], r["item"]) for r in rows}) != len(rows):
        raise ValueError("expected unique candidates")
    predictions = predict(rows, results)
    return [
        dict(
            panel=r["panel"],
            item=r["item"],
            overall=float(predictions["reference_selected"][i]),
            effect=float(predictions["effect_selected"][i]),
        )
        for i, r in enumerate(rows)
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=RESULTS)
    cmd = p.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--audit", type=Path, metavar="OUTDIR")
    cmd.add_argument("--score", type=Path, metavar="CSV")
    args = p.parse_args()
    if args.score:
        print(json.dumps(score_table(args.score, args.results), indent=2, allow_nan=False))
    else:
        for name, row in evaluate(args.results, args.audit)["scores"].items():
            print(name, round(row["agreement"] * 100, 2), round(row["top"] * 56, 2))
