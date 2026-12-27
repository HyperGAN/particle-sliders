from types import SimpleNamespace

import numpy as np
import pytest

from . import mode_game, prefix, region, simulate, stock, units
from . import prefix_search as search
from . import recovery as r

pytestmark = pytest.mark.research


def test_projection_uses_the_geometry_of_the_demonstrations():
    t = SimpleNamespace(gram=np.tile(np.diag(np.arange(1, 14)), (16, 1, 1)))
    rng = np.random.default_rng(51)
    w, h = rng.normal(size=(2, 13, 3))
    direct, raw, direction, remainder = search.project(
        t, w, h, [[0, 0], [1, 1], [1, 0], [0, 1]]
    )
    np.testing.assert_array_equal(raw, h)
    np.testing.assert_array_equal(direct, w)
    np.testing.assert_allclose(direction + remainder, w + h)
    np.testing.assert_allclose(direction / w, direction[0, 0] / w[0, 0])
    assert (
        abs(((remainder - w) * ((t.gram.mean(0) + 1e-8 * np.eye(13)) @ w)).sum())
        < 1e-11
    )
    with pytest.raises(ValueError, match="empty"):
        search.project(t, w * 0, h, search.GRID)


def test_grid_screen_matches_full_scoring_on_both_banks():
    boards = region.drawings(101), mode_game.first(simulate.DATA)
    rng = np.random.default_rng(2026)
    for e in units.EFFECTS:
        w = units.goal(e)
        choices = np.stack(
            [w, w * 0, w * 0.83, w * 1.35, w + rng.normal(0, 0.003, w.shape)]
        )
        one = [r.score(boards, e, x)[2] for x in choices]
        np.testing.assert_array_equal(search.passing(boards, e, choices), one)


def test_equal_weights_and_ties_favor_little_adjustment():
    errors = {
        r.REGULAR: np.zeros((40, 121), bool),
        r.LOCATION: np.zeros((32, 121), bool),
    }
    assert search.select(errors)["rule"] == [1, 1]
    errors[r.REGULAR][:5] = True
    errors[r.REGULAR][:, 0] = False
    errors[r.LOCATION][:4, 0] = True
    result = search.select(errors)
    assert result["rule"] == [1, 1] and result["weighted"] == 20
    # 4 out of 32 price the same as 5 out of 40.
    errors[r.REGULAR][5, 1:] = True
    assert search.select(errors)["rule"] == [0, 0]


def test_earliest_uses_one_percentage_point_of_mean_error():
    def candidate(s):
        return {"fixed": {"weighted": s}, "adaptive": {"weighted": 40}}

    summaries = {8: candidate(17), 16: candidate(16), 32: candidate(10)}
    assert search.earliest(summaries) == 16


def test_early_schedule_keeps_both_historical_arms_and_all_their_snapshots():
    rows = list(prefix.schedule(prefix.OLD, simulate.DATA))
    assert len(rows) == 576
    assert len({r[2] for r in rows}) == 72
    assert [int(row[-1]) for row in rows[:4]] == [8, 16, 32, 128]
    assert {row[3] for row in rows} == {"fixed_paid", "paid"}
    assert all(len(row) == len(stock.HEAD) + 1 for row in rows)


def test_full_result_is_recomputed_on_the_same_request():
    from . import prefix_readout as evaluation

    head = ["scarce", "prismatic", 1710000, "paid", 16, "input-digest"]
    banks = region.drawings(88), mode_game.first(simulate.DATA)
    row = list(map(str, head))
    learned = [*row, *map(str, units.goal("prismatic").ravel())]
    result = [*row, "1", "1", "1", "0"]
    assert evaluation.checked_answer(head, banks, learned, result) == 1
    with pytest.raises(ValueError, match="full result"):
        evaluation.checked_answer(head, banks, learned, [*row, "1", "1", "0", "0"])
    learned[3] = "fixed_paid"
    with pytest.raises(ValueError, match="full fit"):
        evaluation.checked_answer(head, banks, learned, result)
