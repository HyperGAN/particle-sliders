"""Bounded replay of the shared image workflow's teacher admission."""

from operator import index

import numpy as np
from particle_sliders_vibe.teacher_admission import TeacherAdmission


class _FixedBatch(TeacherAdmission):
    def __init__(self):
        # Freeze the shipped starting state without reading or changing the
        # process-wide SLIDERS_VIBE_TEACHER_BATCH_SIZE override.
        self.state = {
            "batch_size": 8,
            "minimum_score": 35,
            "attempts": 0,
            "admitted": 0,
            "changes": [],
        }


def sequential(case, count=16):
    """Return flat option indices in admission order and scenes generated.

    Each distinct, measured scene has three quality-adjusted case scores.
    A failed gate is -inf. Ties keep input order. Replay a fresh image_workflow
    collection on a fixed stream instead of invoking the writer or reader.
    There are no outages or retries. Exhaustion returns a partial selection
    instead of authoring further scenes. This is separate from Anima Studio's
    absolute-score gate.
    """
    case = np.asarray(case, dtype=float)
    count = index(count)
    if count <= 0 or case.ndim != 2 or case.shape[1] != 3:
        raise ValueError("Expected a positive count and three scores per scene")
    if np.isnan(case).any() or np.isposinf(case).any():
        raise ValueError("Scores must be measured or -inf for rejected options")

    best = case.argmax(axis=1)
    scores = case[np.arange(len(case)), best].tolist()
    policy = _FixedBatch()
    kept = {}

    def admit(i):
        if i in kept or scores[i] <= 0 or scores[i] < policy.minimum:
            return False
        kept[i] = 3 * i + int(best[i])
        return True

    spent = 0
    while spent < len(case) and len(kept) < count:
        # The full batch renders before any decisions. After the initial
        # 24 authored scenes, the writer supplies at most the open slots.
        start = spent
        pending = 24 - start if start < 24 else count - len(kept)
        spent = min(len(case), start + min(pending, policy.remaining))
        for i in range(start, spent):
            if policy.measure(admit(i), i + 1):
                for past in sorted(range(i + 1), key=scores.__getitem__, reverse=True):
                    admit(past)
                    if len(kept) == count:
                        break
            if len(kept) == count:
                break
    return list(kept.values()), spent
