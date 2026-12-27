"""Check the shared image admission baseline independently of training."""

import numpy as np
import pytest

from research.probes.teacher_hillclimb.admission import sequential

pytestmark = pytest.mark.research


def test_first_eligible_scenes_and_full_rendered_batch(monkeypatch):
    monkeypatch.setenv("SLIDERS_VIBE_TEACHER_BATCH_SIZE", "2")
    scores = np.full((24, 3), 0.95)
    scores[0] = [-np.inf, 0.35, 0.35]
    scores[1] = [0.33, 0.34, -np.inf]
    scores[2] = [0.5, 0.8, 0.9]
    assert sequential(scores, 2) == ([1, 8], 8)


def test_empty_batch_reconsiders_earlier_scenes_in_stable_score_order():
    scores = np.full((24, 3), -np.inf)
    scores[0, 2] = 0.30
    scores[1, 1] = 0.35
    scores[2, 0] = 0.32
    scores[8, 2] = 0.32
    assert sequential(scores[:15], 4) == ([4], 15)
    assert sequential(scores, 4) == ([4, 6, 26, 2], 16)


def test_extra_scenes_charge_only_the_deficit_with_a_hard_cap():
    scores = np.full((40, 3), -np.inf)
    scores[:15, 1] = 0.50
    scores[25:, 2] = 0.80
    initial = list(range(1, 45, 3))
    assert sequential(scores[:25]) == (initial, 25)
    assert sequential(scores) == (initial + [77], 26)


def test_even_after_relaxing_to_zero_no_null_teacher_qualifies():
    scores = np.zeros((64, 3))
    scores[10, 1] = 0.01
    assert sequential(scores, 2) == ([31], 64)
    assert sequential(scores[:0]) == ([], 0)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_unmeasured_or_invalid_scores_are_not_gate_rejections(bad):
    with pytest.raises(ValueError, match="measured"):
        sequential([[0.35, bad, 0.6]])
