"""Optional pytest plugin for observing the historical R1 experiments.

Point R1_METRICS at a JSON file. The wrappers record the actual returned
statistics. The original learners, random streams, assertions and guards run
unchanged. Historical files with no stdout otherwise lose their seed metrics.
"""
from functools import wraps
import inspect
import json
import math
import os
from pathlib import Path

_observations = {}


def _numbers(value):
    if isinstance(value, dict):
        return {str(k): _numbers(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_numbers(v) for v in value]
    if hasattr(value, "tolist"):
        return _numbers(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _observe(function, module):
    signature = inspect.signature(function)

    @wraps(function)
    def observed(*args, **kwargs):
        result = function(*args, **kwargs)
        parameters = signature.bind(*args, **kwargs).arguments
        key = "/".join([function.__name__] + [
            f"{k}={v}" for k, v in parameters.items()
            if k in {"seed", "arm", "mode", "v", "tail", "p_coll", "p_fb", "future_bias"}
        ])
        if function.__name__ == "_run_arm" and "p1" in parameters:
            # #249 returns every training step. Preserve the metrics its
            # ordering test actually uses, without the optimizer trace.
            kl, q, _ = result
            steps = parameters["steps"]
            metrics = {"settled": [module._settled_step(kl[:, i], steps)
                                    for i in range(kl.shape[1])],
                       "initial_kl": kl[0], "final_kl": kl[-1], "q0": q[0]}
        else:
            metrics = result
        _observations[key] = _numbers(metrics)
        return result

    return observed


def pytest_collection_modifyitems(items):
    for module in {item.module for item in items}:
        functions = ("run_seed", "_run_seed", "_run_arm", "_phen1", "_phen2",
                     "_phen3", "_run_collection", "_run_feedback", "_run")
        names = [name for name in functions if hasattr(module, name)]
        if not names and hasattr(module, "_sweep"):
            names = ["_sweep"]
        for name in names:
            setattr(module, name, _observe(getattr(module, name), module))


def pytest_sessionfinish(session):
    if target := os.getenv("R1_METRICS"):
        Path(target).write_text(json.dumps(_observations, sort_keys=True,
                                          allow_nan=False) + "\n")
