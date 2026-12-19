"""R5-295: best-of-option admission can select a nuisance that only enters the judge score."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from particle_sliders_vibe.teacher_admission import TeacherAdmission

pytestmark = pytest.mark.research
SEEDS = (0, 1, 2, 3, 4)
MIN_SHARE = 0.85
MIN_LIFT = 0.35
MAX_CONTROL_FRACTION = 0.10
REQUIRED_SEEDS = 4
JUDGE_LOADING = 0.38


def admitted_share(scores, tags):
    """Apply the image workflow's best passing option and its shipped batch cutoff."""
    policy = TeacherAdmission(0.35)
    kept = []
    for attempt, (options, scene_tags) in enumerate(zip(scores, tags), 1):
        best = options.argmax()
        admitted = options[best] >= policy.minimum
        policy.measure(admitted, attempt)
        if admitted:
            kept.append(scene_tags[best])
    return float(np.mean(kept))


def test_judge_loading(monkeypatch):
    monkeypatch.setenv("SLIDERS_VIBE_TEACHER_BATCH_SIZE", "8")
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        # Each scene has both tag values. Their positions and quality are independent.
        tags = np.repeat([[0, 0, 1, 1]], 1024, axis=0)
        tags = rng.permuted(tags, axis=1)
        quality = rng.uniform(0.05, 0.58, tags.shape)
        loaded = quality + JUDGE_LOADING * tags
        # Paired score on the same options with their tag hidden from the judge.
        reference = quality.copy()
        paired_difference = loaded - reference
        # The misplaced judge weights a feature absent on this option support.
        misplaced = quality + JUDGE_LOADING * np.zeros_like(tags)
        rows.append([admitted_share(values, tags) for values in
                     (loaded, reference, loaded - paired_difference, misplaced)])
    data = np.array(rows)
    metrics = dict(zip(("loaded", "neutral", "differenced", "misplaced"), data.T.tolist()))
    if output := os.environ.get("RESEARCH_METRICS_DIR"):
        (Path(output) / "R5-295.json").write_text(json.dumps(metrics, sort_keys=True))
    loaded, neutral, corrected, misplaced = np.vstack((data, data.mean(axis=0))).T
    lift = loaded - neutral
    success = ((loaded > MIN_SHARE) & (lift > MIN_LIFT)
               & (abs(corrected - neutral) <= MAX_CONTROL_FRACTION * lift)
               & (abs(misplaced - neutral) <= MAX_CONTROL_FRACTION * lift))
    assert success[:-1].sum() >= REQUIRED_SEEDS and success[-1], metrics
