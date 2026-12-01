"""Run only the permitted raw controls from the pinned R1-316 source.

Run explicitly with pytest. This diagnostic has no bearing on reproduction of
the original coupling comparison, whose experimental arms are excluded.
"""
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import subprocess

SOURCE_COMMIT = "31c151288ea6ea04ddf1a5f74c2bb3a7c72e0503"
SOURCE_FILE = "packages/particle-sliders-core/tests/test_self_distillation_coupling.py"
SOURCE_SHA256 = "fdbfd546f7a0a9e450d2a51a42ae4ba8a939fcb9237971a9fa78a741ace56fad"


def test_frozen_teacher_and_raw_controls():
    source = subprocess.check_output(["git", "show", f"{SOURCE_COMMIT}:{SOURCE_FILE}"])
    assert hashlib.sha256(source).hexdigest() == SOURCE_SHA256
    text = source.decode()
    loop = "        for name, beta, data, shuf in specs:"
    assert text.count(loop) == 1
    # No excluded arm is called. Preserve original arm names and seed derivation.
    guard = "            if name not in {'frozen', 'self', 'shuf_frozen', 'tearoll_frozen'}:\n                continue\n            assert beta is None or beta == 1.0"
    text = text.replace(loop, loop + "\n" + guard)
    module = {}
    exec(compile(text, SOURCE_FILE, "exec"), module)
    module["torch"].set_num_threads(1)
    module["_default_recipe"]()
    results = [module["run_seed"](seed) for seed in range(5)]
    metrics = {}
    for task in ("ordinary", "contradictory"):
        for arm in ("frozen", "self", "shuf_frozen", "tearoll_frozen"):
            metrics[f"{task}/{arm}/acquisition"] = [r[task][arm][0] for r in results]
            metrics[f"{task}/{arm}/retention"] = [r[task][arm][1] for r in results]
    Path(os.environ["R1_METRICS"]).write_text(json.dumps(metrics, sort_keys=True) + "\n")
    for task in ("ordinary", "contradictory"):
        for control in ("self", "shuf_frozen"):
            differences = [r[task]["frozen"][0] - r[task][control][0] for r in results]
            assert sum(d > 0.30 for d in differences) >= 4 and mean(differences) > 0.30
