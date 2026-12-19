"""Replay the December 2 temporal calibration from the retained PNGs and JSON, offline."""
import argparse
import base64
import hashlib
import json
import sys
from decimal import Decimal
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def packed(obj, *, sort=False):
    return json.dumps(obj, sort_keys=sort, separators=(",", ":")).encode()


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def verify(receipt_path, panel, product):
    receipt = json.loads(receipt_path.read_text())
    run = receipt["acquisition"]
    rubric_path = product / "research/goal-A2/score/rubric.json"
    for path in (rubric_path, panel / "blind.json", panel / "key.json"):
        checked(sha(path.read_bytes()) == receipt["registered_sha256"][path.name], str(path))
    sys.path.insert(0, str(rubric_path.parent))
    from score_pair import RUBRIC, separation

    blind = json.loads((panel / "blind.json").read_text())
    readings = {row["media_sha256"]: row for row in receipt["readings"]}
    expected = {digest for digest, item in blind.items() if item["task"] == "temporal"}
    checked(set(readings) == expected and len(expected) == len(receipt["readings"]) == 12, "panel")
    checked(len({row["response"]["id"] for row in readings.values()}) == 12, "decision IDs")
    values, inputs, outputs, costs = {}, [], [], []
    for digest, row in readings.items():
        image = (panel / blind[digest]["file"]).read_bytes()
        checked(sha(image) == digest, "PNG digest")
        url = "data:image/png;base64," + base64.b64encode(image).decode("ascii")
        body = {"model": RUBRIC["visual_model"], "include_usage": True,
                "questions": {"temporal_damage": {"type": "noul", "instructions": RUBRIC["temporal_damage"]}},
                "state": [run["state_text"], {"type": "image_url", "image_url": {"url": url}}]}
        checked(sha(packed(body, sort=True)) == row["request_sha256"], "request digest")
        response = row["response"]
        checked(sha(packed(response)) == row["response_sha256"], "response digest")
        checked(response["model"] == run["served_model"], "served model")
        answer = response["answers"]["temporal_damage"]
        checked(answer["type"] == "noul", "question type")
        values[digest] = answer["noul"]
        usage = response["usage"]
        checked(0 < usage["input_tokens"] <= 4096, "input token limit")
        inputs.append(usage["input_tokens"])
        outputs.append(usage["output_tokens"])
        costs.append(Decimal(str(usage["cost"])))

    key = json.loads((panel / "key.json").read_text())
    pairs = [{"pair": pair, **{label: values[digest] for label, digest in item["temporal"].items()}}
             for pair, item in sorted(key.items())]
    checked({digest for item in key.values() for digest in item["temporal"].values()} == expected, "pair membership")
    ordered = separation(pairs)
    checked(sum(costs) <= Decimal("0.01"), "batch budget")
    metrics = {"pairs": pairs, "strictly_ordered": ordered, "required": 5, "passed": ordered >= 5,
               "responses": len(readings), "input_tokens": sum(inputs), "max_input_tokens": max(inputs),
               "output_tokens": sum(outputs), "settled_cost_usd": str(sum(costs))}
    checked(metrics == receipt["metrics"], "recomputed metrics")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("receipt", "panel", "product"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.receipt, args.panel, args.product), sort_keys=True))
