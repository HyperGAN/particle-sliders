"""Recompute the decisions and paired summaries from the public row tables."""

import csv
import hashlib
import json

import numpy as np
import pytest

from . import active, confirmation, economy, paired, replace, study, summarize, transfer

pytestmark = pytest.mark.research
DATA = study.DATA


def recorded(name):
    return json.loads((DATA / name).read_text())


def test_results_are_pinned():
    manifest = (DATA.parent / "SHA256SUMS").read_text().splitlines()
    assert sorted(path.name for path in DATA.iterdir()) == sorted(
        row.split("  results/")[1] for row in manifest
    )
    for line in manifest:
        digest, path = line.split("  ")
        assert hashlib.sha256((DATA.parent / path).read_bytes()).hexdigest() == digest


def test_choices_and_heldout_readings():
    assert transfer.select() == (DATA / "choices.csv").read_text()
    readings = transfer.evaluate()
    assert json.loads(json.dumps(readings)) == recorded("transfer.json")
    assert replace.inspect() == recorded("replacement.json")
    assert paired.evaluate() == recorded("paired.json")
    assert economy.evaluate() == recorded("economy.json")


def test_archived_costs_include_rejected_starts(tmp_path):
    active.replay(tmp_path)
    assert (tmp_path / "replay.json").read_bytes() == (
        DATA / "replay.json"
    ).read_bytes()
    frames = recorded("frames.json")
    for name, pool in recorded("pools.json").items():
        assert len(frames[name]) == pool["starts"]
        budget = pool["starts"] + pool["options"]
        for results in recorded("replay.json")[name].values():
            assert results["all"]["renders"] == budget
            assert results["fixed"]["renders"] == 3 * budget // 4
            assert results["active"]["renders"] == 3 * budget // 4
            assert results["early"]["renders"] <= budget


def test_development_and_confirmation():
    rules = study.locked()
    assert rules[0].review == 0 and rules[1].review > 0
    trace = recorded("search.json")
    assert len(trace) == recorded("lock.json")["n_rules"]
    assert len({json.dumps(x["rule"], sort_keys=True) for x in trace}) == len(trace)
    for name, _, plan in active.fixed_plans():
        assert active.Plan(**recorded("plans.json")[name]["path"][-1]) == plan
    report = summarize.report(DATA, "test")
    assert report == recorded("test.json")
    stock = summarize.report(DATA, "stock")
    stock["same_seeds_fast"] = summarize.report(DATA, "test", subset=True)
    assert stock == recorded("stock.json")
    for is_stock in (False, True):
        prefix = "stock-" if is_stock else ""
        suffix = "-stock" if is_stock else ""
        assert active.summarize(DATA, stock=is_stock) == recorded(
            prefix + "allocation.json"
        )
        assert confirmation.summary(DATA, stock=is_stock) == recorded(
            "confirm" + suffix + ".json"
        )


def test_all_confirmations_charge_each_requested_scene():
    with (DATA / "confirm.csv").open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        assert int(row["checks"]) <= int(row["spent"]) * 4
        assert int(row["spent"]) <= (24 if int(row["seed"]) >= 510000 else 64)
        for arm in confirmation.FULL:
            if int(row[arm + "_working"]):
                assert int(row[arm + "_scenes"]) >= 52
                assert float(row[arm + "_alpha"]) > 0


def test_full_image_replay_without_engine(tmp_path):
    from . import explorer, field_control, field_study

    assert field_control.locked() == recorded("field-lock.json")["config"]
    field_study.evaluate(DATA, tmp_path)
    for name in ("field.csv", "field.json"):
        assert (tmp_path / name).read_bytes() == (DATA / name).read_bytes()
    fresh = explorer.dataset(DATA)
    stored = (DATA / "explorer.html").read_text()
    template = (DATA.parent / "viewer.html").read_text()
    before, after = template.split("__MEASUREMENTS__")
    assert stored.startswith(before) and stored.endswith(after)
    data = json.loads(stored[len(before) : -len(after)])
    assert data["goals"] == fresh["goals"]
    np.testing.assert_allclose(data["params"], fresh["params"], atol=1e-12, rtol=0)
    with (tmp_path / "field.csv").open() as file:
        rows = {
            (r["effect"], int(r["seed"]), r["arm"]): r
            for r in csv.DictReader(file)
            if r["learner"] == "stock"
        }
    for effect, group in data["tests"].items():
        for trial, actual in zip(group, fresh["tests"][effect], strict=True):
            assert (
                trial["seed"] == actual["seed"]
                and trial["indices"] == actual["indices"]
            )
            for arm in field_study.ARMS:
                r = rows[effect, trial["seed"], arm]
                m = trial[arm]
                if m is None:
                    assert int(r["teachers"]) < 16 and actual[arm] is None
                    continue
                assert len(m["w"]) == 39 and m["w"] == actual[arm]["w"]
                assert m["a"] == actual[arm]["a"]
                for key in ("g", "s"):
                    np.testing.assert_allclose(
                        m[key], actual[arm][key], atol=1e-10, rtol=0
                    )
                for column, a in [("working", m["a"]), ("nominal", 1.0)]:
                    valid = [
                        abs(a * g - 1) <= 0.25 and a * s <= 0.15
                        for g, s in zip(m["g"], m["s"], strict=True)
                    ]
                    if column == "working":
                        assert sum(valid) == int(r["scenes"])
                    assert int(r[column]) == (
                        sum(valid) >= 52
                        and min(sum(valid[i : i + 16]) for i in range(0, 64, 16)) >= 8
                    )
    explorer.export(tmp_path, data)
    assert stored == (tmp_path / "explorer.html").read_text()
