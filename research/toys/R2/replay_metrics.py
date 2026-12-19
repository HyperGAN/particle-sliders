"""Read scalar results returned by the original, otherwise silent pytest toys."""

import functools
import json
import math
from pathlib import Path

import pytest


def numeric(value):
    if hasattr(value, "tolist"):
        return numeric(value.tolist())
    if isinstance(value, dict):
        return {str(k): numeric(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [numeric(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def observe(module, name):
    function = getattr(module, name)

    @functools.wraps(function)
    def measured(*args, **kwargs):
        result = function(*args, **kwargs)
        key = json.dumps([name, numeric(args), numeric(kwargs)], sort_keys=True)
        if name == "run_judge":
            # The direction toy returns raw item vectors alongside the scalar metrics.
            values[key] = {
                k: numeric(v) for k, v in result.items() if getattr(v, "ndim", 0) == 0
            }
        else:
            values[key] = numeric(result)
        return result

    setattr(module, name, measured)


values = {}


def pytest_addoption(parser):
    parser.addoption("--r2-metrics", type=Path)


def pytest_collection_modifyitems(items):
    for module in {item.module for item in items}:
        for name in (
            "run_seed",
            "run_capability_seed",
            "run_judge",
            "run_pair",
            "_run_experiment",
            "_run_family",
        ):
            if hasattr(module, name):
                observe(module, name)


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session):
    path = session.config.getoption("--r2-metrics")
    if path:
        path.write_text(json.dumps(values, sort_keys=True, allow_nan=False) + "\n")
