"""Emit cached paired metrics without modifying a paper test or invoking another fit."""

import json

import pytest


@pytest.hookimpl(trylast=True)
def pytest_runtest_call(item):
    mod = item.module
    metrics = {}
    if item.name == "test_deflation_removes_bg_damage":
        scores, _ = item.funcargs["results"]
        metrics = {f"{arm}/{mode}": list(values)
                   for arm, modes in scores.items() for mode, values in modes.items()}
    elif item.name in {"test_fg45_capacity_allocation", "test_fg45_capacity_ladder",
                        "test_fg45_floor_capacity"} and mod._RESULTS:
        for cell, by_seed in mod._RESULTS.items():
            for step in (mod.EARLY, mod.BUDGET):
                label = "/".join(map(str, cell)) + f"/{step}"
                metrics[label + "/fg"] = [r[step][0] for r in by_seed]
                metrics[label + "/bg"] = [r[step][1] for r in by_seed]
    if metrics:
        print("\nA1_METRICS", json.dumps(metrics, sort_keys=True))
