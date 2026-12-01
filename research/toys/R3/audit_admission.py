"""Replay TeacherAdmission on labeled measured scores, one unique slot per candidate.

Run with the repository to audit as the first argument. One complete batch of
4, 8 or 16 slots fits within the 16-teacher collection cap. The policy consumes
acceptance booleans. The caller compares the positive score to policy.minimum
and reconsiders saved rows when measure() signals a change, as in the workflows.
"""

import importlib.util
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np


def admission_class(repo):
    path = repo / "packages/particle-sliders-vibe/src/particle_sliders_vibe/teacher_admission.py"
    spec = importlib.util.spec_from_file_location("r3_audited_teacher_admission", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TeacherAdmission


def run_batch(cls, minimum, size, seed, hard):
    rng = np.random.default_rng(seed)
    good = rng.permutation(np.arange(size)) < size // 2
    margins = np.where(good, -0.08 if hard else 0.08, -0.025)
    scores = minimum + margins + rng.uniform(-0.005, 0.005, size)
    with patch.dict(os.environ, SLIDERS_VIBE_TEACHER_BATCH_SIZE=str(size)):
        policy = cls(minimum)
    selected = np.zeros(size, dtype=bool)
    for i, score in enumerate(scores):
        selected[i] = score >= policy.minimum
        if policy.measure(selected[i], i + 1):
            selected[:i + 1] |= scores[:i + 1] >= policy.minimum
    return dict(seed=seed, final_minimum=policy.minimum, changes=policy.state["changes"],
                good=int(good.sum()), bad=int((~good).sum()), admitted=int(selected.sum()),
                bad_admitted=int((selected & ~good).sum()), good_refused=int((~selected & good).sum()),
                bad_share=float((~good)[selected].mean()) if selected.any() else None,
                good_refused_share=float((~selected)[good].mean()))


if __name__ == "__main__":
    cls = admission_class(Path(sys.argv[1]))
    result = [
        dict(minimum=minimum, size=size, pool=pool,
             runs=[run_batch(cls, minimum, size, seed, pool == "hard") for seed in range(5)])
        for minimum in (0.35, 0.65) for size in (4, 8, 16) for pool in ("mixed", "hard")
    ]
    print(json.dumps(result, sort_keys=True))

