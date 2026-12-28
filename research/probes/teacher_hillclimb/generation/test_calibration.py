"""Check historical seed pairing and exact finite distributions on small examples."""

from itertools import product

import numpy as np
import pytest

from . import calibration, mode_game, recovery, region, simulate, units
from . import calibration_readout as scores

pytestmark = pytest.mark.research


@pytest.mark.parametrize("effect", units.EFFECTS)
def test_batched_matches_raw_pixels(effect):
    errors, reserved = calibration.history(simulate.DATA)
    assert set(units.SEEDS) <= reserved and len(reserved) == 482
    goal = units.goal(effect)
    boards = region.drawings(225), mode_game.first(simulate.DATA)
    for fixed in (False, True):
        sample = errors[effect, fixed][[0, 1, 2, -1]]
        raw = 0.95 * goal
        direct = recovery.score(boards, effect, raw)[2]
        predicted = calibration.replay(boards, effect, raw, sample, 0.95, direct)
        for i, err in enumerate(sample):
            assert (
                predicted[0, i]
                == direct * recovery.score(boards, effect, goal + err)[2]
            )
            assert (
                predicted[1, i] == recovery.score(boards, effect, raw + 0.95 * err)[2]
            )
        assert not calibration.replay(boards, effect, None, sample, 1, 0).any()
        with pytest.raises(ValueError, match="short"):
            calibration.replay(boards, effect, None, sample, 1, 1)


def test_calibration_mass_against_enumeration():
    edits = [[-8, 0, 3], [-2, -1, 2]]
    all_sums = [sum(t) for t in product(*edits, *edits)]
    expected = sum(abs(s - 2) < 10 for s in all_sums) / len(all_sums)
    assert scores.mass_inside(edits, 1, 100, 2) == pytest.approx(expected)
    assert scores.mass_inside([[-5, 5]], 0, 100, 1) == 0
    assert scores.mass_inside([[-5, 5]], 0, 100, 2) == 0.5
    assert scores.mass_inside([[-5, 5]], 0, 100, 8) == 1 - 2 / 256


def test_one_seed_applies_to_the_whole_edit():
    # If the two request groups drew their seeds independently this would sometimes miss.
    cells = [("a", "outline"), ("b", "outline")]
    opposite = np.array([[[0, 1]], [[0, -1]]])
    result = scores.sensitivity(
        cells, np.zeros((2, 1), int), opposite, np.zeros((2, 1))
    )
    assert result["probability_inside"] == {"2": 1.0, "8": 1.0}
    assert result["historical_pp"] == 0
