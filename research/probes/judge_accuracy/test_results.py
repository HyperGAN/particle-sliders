"""Audit the reported fractions directly from scalar rows using a second implementation."""

import csv
import itertools
from collections import defaultdict
from statistics import mean

import numpy as np
import pytest

from .panels import file_hash, read
from .ranking import read_rows
from .transfer import RESULTS, predict


def rows(name):
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(f))


def independent(predictions, key):
    groups = defaultdict(list)
    for row in predictions:
        groups[row["panel"]].append((float(row["reference"]), float(row[key])))
    pairs, flat, tops, hits = 0, 0, [], []
    for values in groups.values():
        highest = max(y for y, x in values)
        predicted = max(x for y, x in values)
        tops.append(mean(y == highest for y, x in values if abs(x - predicted) < 1e-10))
        votes = []
        for (a, b), (c, d) in itertools.combinations(values, 2):
            if a == c:
                flat += 1
                continue
            votes.append(0.5 if abs(b - d) <= 1e-10 else int((a > c) == (b > d)))
        pairs += len(votes)
        if votes:
            hits.append(mean(votes))
    return pairs, flat, len(hits), mean(hits), mean(tops)


def test_held_out_denominators_and_actual_order():
    j = read(RESULTS / "editreward-results.json")
    assert j["data_sha256"] == file_hash(RESULTS / "editreward.csv")
    assert j["lock_sha256"] == file_hash(RESULTS / "selection.json")
    held = [r for r in rows("editreward.csv") if int(r["fold"]) == -1]
    assert len(held) == 452
    for target, record in j["targets"].items():
        data = rows(f"editreward-{target}-predictions.csv")
        assert {(r["panel"], r["item"], float(r[target])) for r in held} == {
            (r["panel"], r["item"], float(r["reference"])) for r in data
        }
        for key, s in record["scores"].items():
            assert independent(data, key) == pytest.approx(
                (
                    s["ordered_pairs"],
                    s["reference_ties"],
                    s["informative"],
                    s["agreement"],
                    s["top"],
                )
            )
        assert all(v == {"changed": 0, "pairs": 523} for v in record["reversed_order"].values())


def test_native_counts_and_clear_decisions():
    report = read(RESULTS / "native-results.json")
    assert report["data_sha256"] == file_hash(RESULTS / "native.csv")
    for kind in ("scene", "transfer"):
        data = rows(f"native-{kind}-predictions.csv")
        for key, s in report[kind]["scores"].items():
            assert independent(data, key) == pytest.approx((504, 336, 54, s["agreement"], s["top"]))
    labels = {(r["panel"], r["item"]): r for r in rows("native-fallback-decisions.csv")}
    for key in ("support", "guarded"):
        for vibe, s in report["safeguards"][key]["by_vibe"].items():
            sub = [r for r in rows("native.csv") if r["vibe"] == vibe]
            checks = [
                (int(r["reference"]) == 2, bool(float(labels[r["panel"], r["item"]][key])))
                for r in sub
            ]
            assert sum(not a and b for a, b in checks) == s["false_accepts"]
            assert sum(a and not b for a, b in checks) == s["missed"]


def test_future_scoring_is_label_free_and_matches_transfer():
    data = read_rows(RESULTS / "native.csv")
    expected = rows("transfer-predictions.csv")
    for row in data:
        for k in ("reference", "studio", "studio_gain", "vibe", "item", "panel", "group", "fold"):
            del row[k]
    calculated = predict(data)
    for key, values in calculated.items():
        np.testing.assert_allclose(values, [float(r[key]) for r in expected], atol=1e-9, rtol=0)


def test_wording_changes_only_named_evidence(tmp_path):
    from .wording import evaluate

    changes = RESULTS / "wording.csv"
    recorded = read(RESULTS / "wording-results.json")
    replay = evaluate(changes)
    assert replay == recorded
    transfer = read(RESULTS / "transfer-results.json")["scores"]
    for name in ("effect_selected", "reference_selected"):
        original = transfer[name]["by_request_type"]["sunlight"]
        before = replay["scores"]["original_" + name]
        assert before["top"] == original["top"]
        assert before["agreement"] == pytest.approx(original["agreement"])
    changed = tmp_path / "changed.csv"
    changed.write_text(changes.read_text().replace("clip_target", "reference"))
    with pytest.raises(ValueError, match="changed columns"):
        evaluate(changed)
