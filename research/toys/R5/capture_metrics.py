"""Pytest observer for R5's historical toys, which do not print per-seed metrics."""

import json
import os
from functools import wraps


def selected(pr, result):
    if pr == 250:
        return {arm: values["cos"] for arm, values in result.items() if "cos" in values}
    if pr == 273:
        return result["trait"]
    if pr in (275, 278):
        return result[1]
    if pr == 276:
        return result["trait"]
    if pr == 277:
        return {arm: result[arm]["dominance"] for arm in ("S", "P", "clean")}
    if pr == 288:
        return {arm: values["loading"] for arm, values in result.items() if "loading" in values}
    if pr == 295:
        return {arm: values["trait_share"] for arm, values in result[1].items()}
    if pr == 297:
        return {f"{arm}_{key}": v for arm, pair in result["arms"].items()
                for key, v in zip(("report", "behavior"), pair)}
    if pr == 302:
        return {arm: hist[-1] for arm, hist in result.items()}
    if pr == 304:
        return {arm: pair[0] for arm, pair in result[0].items()}
    if pr == 318:
        return {f"{arm}_{key}": hist[key][-1] - hist[key][0]
                for arm, hist in result.items() for key in ("false", "abstain")}
    if pr == 323:
        return {f"{arm}_{key}": values[key] for arm, values in result["arms"].items()
                for key in ("expr_b", "cos_c_t")}
    if pr == 331:
        return {arm: list(hist.values())[-1][1] if isinstance(hist, dict) else hist[-1][1]
                for arm, hist in result[1].items()}
    return {arm: values["cost"] for arm, values in result.items()
            if isinstance(values, dict) and "cost" in values}


def pytest_collection_modifyitems(items):
    module = items[0].module
    pr = int(os.environ["R5_PR"])
    name = next(key for key in ("run_seed_rho", "run_seed", "_run_seed") if hasattr(module, key))
    original = getattr(module, name)
    measured = {}

    @wraps(original)
    def observe(seed, *args, **kwargs):
        result = original(seed, *args, **kwargs)
        key = (seed, *args)
        if key not in measured:
            measured[key] = True
            row = {"seed": seed, "condition": list(args), "values": {
                str(k): float(v) for k, v in selected(pr, result).items()}}
            print("R5-METRIC " + json.dumps(row, sort_keys=True))
        return result

    setattr(module, name, observe)
