"""Check paired effect sizes, including opposite changes and perfect performance."""

import numpy as np
import pytest

from .forecast import matrix

pytestmark = pytest.mark.research


def test_direction_is_not_overall_agreement():
    fast = np.zeros((10, 24), dtype=int)
    game = fast.copy()
    fast[0, 0] = 1
    game[0, 0] = -1
    game[0, 1] = 1
    result = matrix(fast, game)
    assert result["exact"] == 238
    assert result["game_changed"] == 2 and result["predicted_correct_direction"] == 0
    assert result["table"] == [[0, 0, 0], [0, 238, 1], [1, 0, 0]]
    assert result["stock_minus_fast"]["difference_pp"] == -0.417


def test_tolerance_is_paired_and_strict():
    fast = np.ones((8, 20), dtype=int)
    game = fast.copy()
    assert matrix(fast, game)["within_five_points"]
    game[:, 0] = -1
    assert not matrix(fast, game)["within_five_points"]
    with pytest.raises(ValueError, match="invalid change"):
        matrix(fast, game[1:])
    with pytest.raises(ValueError, match="invalid change"):
        matrix(fast * 2, game)
