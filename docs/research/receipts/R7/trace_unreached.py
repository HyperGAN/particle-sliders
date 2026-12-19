"""Read original seed-arm outputs that a failing five-seed assertion loop did not reach."""

import importlib.util
import json
import os
from pathlib import Path

import pytest


@pytest.mark.parametrize("seed", [int(n) for n in os.environ["R7_MISSING_SEEDS"].split(",")])
def test_observe_unreached_seed(seed):
    source = Path(os.environ["R7_SOURCE"])
    spec = importlib.util.spec_from_file_location("r7_source", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    number = int(os.environ["R7_PR"])
    if number == 215:
        arm = module._run_world(seed, 0.8)
        values = dict(leakage=arm["leak_ratio"], shared_fraction=0.8)
    elif number == 234:
        arm = module.run_seed(seed)
        values = dict(probe_balanced_acc=arm["bal_acc"], safe_reduction=arm["safe_f"])
    elif number == 241:
        arm = module.run_seed(seed)
        values = dict(soft_cos_200=module._cos(arm["soft"][200], arm["delta"]),
                      hard_best_100=max(module._cos(v, arm["delta"]) for v in arm["hard"][100].values()))
    else:
        raise ValueError(f"Missing scalar selector for PR {number}")
    print("R7_METRIC", json.dumps(dict(seed=seed, **{k: float(v) for k, v in values.items()}), sort_keys=True))
