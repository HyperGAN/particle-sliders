"""Synthetic six-collection checks of the fixed raw-strength comparisons."""

from pathlib import Path

import pytest

from . import decoder, readout, shared, votes

pytestmark = pytest.mark.research


@pytest.fixture
def reports(monkeypatch):
    rows = []
    checks = {"pilot": True, "controls": {}}
    visual = {"cells": {}}
    teachers = {"cells": {}, "renders": {}}
    for b, e in votes.CELLS:
        cell = f"{b}/{e}"
        checks["controls"][e] = {str(d): {"working": d == 1} for d in readout.DOSES}
        teachers["cells"][cell] = {
            "arms": {a: {"selected": 16, "useful": 12} for a in decoder.COMMON}
        }
        teachers["renders"][cell + "/minimum"] = 76
        teachers["renders"][cell + "/middle"] = 86
        teachers["renders"][cell + "/agreement"] = 96
        visual["cells"][cell] = {
            k: {"judged": 8, "useful": 5 if k.endswith("neutral") else 6}
            for k in shared.VISUAL
        }
        for a, t in shared.CASES:
            case = decoder.Case(b, e, a, t, tuple(range(16)))
            for model, seed in case.attempts():
                row = dict(zip(decoder.HEAD, case.head(model, seed), strict=True))
                passed = a == "clean" or (t == "shared" and seed and seed % 10 < 2)
                rows.append(dict(row, visible=str(int(bool(passed))), other="0"))
    sources = {
        "color.json": checks,
        "color-audit.json": visual,
        "print-audit.json": teachers,
    }
    monkeypatch.setattr(shared.archive, "read", lambda p: sources[p.name])
    monkeypatch.setattr(
        votes,
        "records",
        lambda p, header: ([r.get(k, "0") for k in header] for r in rows),
    )
    return rows, visual["cells"], teachers, checks


def test_fixed_seeds_and_losses(reports):
    rows, _, teachers, _ = reports
    teachers["renders"]["first/sepia/minimum"] += 4
    result = shared.evaluate(Path())
    assert result["gates"]["cost"]["passes"]
    assert result["overall"]["stock"]["paired"]["shared_vs_palette"]["wins"] == 12
    assert result["overall"]["fast"]["attempts_per_case"] == 6
    assert result["overall"]["visual_slots"] == 48
    # Swap successes on two seeds in both blocks. Totals stay tied.
    for r in rows:
        case = r["effect"], r["arm"], r["target"]
        if case == ("sepia", "minimum", "shared") and r["seed"]:
            r["visible"] = str(int(int(r["seed"]) % 10 > 0))
    result = shared.evaluate(Path())
    paired = result["styles"]["sepia"]["stock"]["paired"]["minimum_vs_agreement"]
    assert paired == {"wins": 2, "losses": 2, "delta": 0, "ties": 2}
    assert not result["gates"]["cost"]["passes"]
    teachers["renders"]["first/sepia/minimum"] += 1
    assert not shared.evaluate(Path())["gates"]["cost"]["within_budget"]


def test_gates_require_each_reading_and_clean_controls(reports):
    rows, visual, _, checks = reports
    visual["first/silver"]["minimum/shared"]["useful"] = 0
    assert shared.evaluate(Path())["gates"]["cost"]["passes"]
    visual["first/cyan"]["minimum/shared"]["useful"] = 4
    gates = shared.evaluate(Path())["gates"]
    assert not gates["stock"]["minimum"]["passes"] and not gates["cost"]["passes"]
    checks["controls"]["sepia"]["0.5"]["working"] = True
    assert not shared.evaluate(Path())["gates"]["stock"]["agreement"]["passes"]
    checks["controls"]["sepia"]["0.5"]["working"] = False
    row = next(
        r
        for r in rows
        if r["arm"] == "agreement" and r["target"] == "shared" and r["seed"]
    )
    row["other"] = "1"
    assert not shared.evaluate(Path())["gates"]["stock"]["agreement"]["passes"]


def test_incomplete_collection_and_missing_trial(reports):
    rows, visual, teachers, _ = reports
    for a in decoder.COMMON:
        teachers["cells"]["first/cyan"]["arms"][a].update(selected=11, useful=9)
    for k, v in visual["first/cyan"].items():
        if k.split("/")[0] in decoder.COMMON:
            v.update(judged=0, useful=0)
    for r in rows:
        if r["block"] == "first" and r["effect"] == "cyan" and r["arm"] != "clean":
            r.update(teachers="11", visible="0")
    result = shared.evaluate(Path())
    assert result["overall"]["stock"]["attempts_per_case"] == 18
    assert result["overall"]["visual_judged"]["minimum/shared"] == 40
    assert not result["gates"]["stock"]["agreement"]["tinted"]["cyan"]["four_of_six"]
    missing = rows.pop()
    with pytest.raises(ValueError, match="missing trial"):
        shared.evaluate(Path())
    rows.append(missing)
    rows.append(missing)
    with pytest.raises(ValueError, match="repeated trial"):
        shared.evaluate(Path())


def test_fast_diagnostic_and_stock_specificity(reports):
    rows, _, _, checks = reports
    for r in rows:
        if r["learner"] == "fast":
            r["visible"] = "0"
    gates = shared.evaluate(Path())["gates"]
    assert not any(gates["clean"]["fast"].values()) and gates["cost"]["passes"]
    checks["pilot"] = False
    assert not shared.evaluate(Path())["gates"]["cost"]["passes"]
    checks["pilot"] = True
    for r in rows:
        if r["effect"] == "cyan" and r["target"] == "shared_neutral" and r["seed"]:
            r["visible"] = str(int(int(r["seed"]) % 10 < 2))
    gates = shared.evaluate(Path())["gates"]
    assert not any(plan["passes"] for plan in gates["stock"].values())


def test_ten_retry_filters_and_palette_stay_separate(reports):
    rows, visual, teachers, checks = reports
    for b, e in votes.CELLS:
        teachers["renders"][f"{b}/{e}/minimum"] = 64
        teachers["renders"][f"{b}/{e}/middle"] = 74
    gates = shared.evaluate(Path())["gates"]
    assert gates["middle_shared"]["passes"] and gates["cost"]["passes"]
    assert not gates["middle_consensus"]["passes"]
    for r in rows:
        if r["target"] == "consensus" and r["learner"] == "stock":
            r["visible"] = "1"
    assert shared.evaluate(Path())["gates"]["middle_consensus"]["passes"]
    checks["controls"]["silver"]["0.5"]["working"] = True
    gates = shared.evaluate(Path())["gates"]
    assert not gates["consensus"]["middle"]["passes"]
    assert (
        gates["stock"]["middle"]["passes"] and not gates["stock"]["middle"]["all_clean"]
    )
    checks["controls"]["silver"]["0.5"]["working"] = False
    visual["first/cyan"]["middle/consensus"]["useful"] = 1
    gates = shared.evaluate(Path())["gates"]
    assert not gates["middle_consensus"]["passes"]
    assert gates["middle_shared"]["passes"] and gates["cost"]["passes"]
    teachers["renders"]["second/sepia/middle"] = 63
    with pytest.raises(ValueError, match="collection cost"):
        shared.evaluate(Path())
