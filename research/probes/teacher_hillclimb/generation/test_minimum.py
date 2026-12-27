"""The calibration sample, plan and scoring rules must stay paired."""

import numpy as np
import pytest

from .. import archive
from . import minimum_game as game
from . import minimum_readout as review
from . import recovery as r
from . import simulate, stock

pytestmark = pytest.mark.research


def test_only_four_paired_historical_seeds_in_each_cell(tmp_path):
    game.sample(tmp_path, simulate.DATA)
    assert archive.digest((tmp_path / game.SAMPLE).read_bytes()) == game.SAMPLE_SHA
    requests = list(game.tasks())
    assert requests == [z for k in range(stock.SHARDS) for z in game.tasks(k)]
    assert len(requests) == len(set(requests)) == 480
    assert not {s for *_, s in requests} & {s for *_, s in r.tasks()}
    assert all(
        len(list(game.tasks(k))) * len(game.ARMS) == game.SIZE for k in range(20)
    )


def test_estimate_and_purchases_are_shared():
    for key, c, e, seed in list(game.tasks())[::32]:
        _, choices = game.collect(simulate.DATA, key, c, e, seed)
        early, late = choices["paid"], choices["later"]
        assert choices["fixed_paid"] is early
        assert len(early.selected) == len(late.selected)
        assert early.starts >= 16 and late.starts >= 24
        if early.starts >= 24:
            assert late.record() == early.record()
        elif early.starts < 24:
            assert early.starts == max(early.selected) // 6 + 1
        for x in (early, late):
            assert set(x.direction) <= set(x.selected) <= set(x.paid)
            assert len(x.checks) <= (4 if key == r.REGULAR else 5)


def test_transport_inverts_the_new_basis(monkeypatch):
    ident = np.eye(13)
    w = np.ones((13, 3))
    errors = [(0, w * 3, 1), (1, -w, 0)]
    item = r.Estimate(16, (), (), (), (), w)
    monkeypatch.setattr(game, "matrix", lambda *_: ident * 2)
    seen = []

    def score(_banks, _effect, weights):
        seen.append(weights)
        return [0, 0, int(weights[0, 0] < 2), 0]

    monkeypatch.setattr(r, "score", score)
    assert game.predictions(None, None, item, (), "", errors) == ["01", "10"]
    np.testing.assert_allclose(seen, [w * 2.5, w / 2])
    short = r.Estimate(32, (), (), (), (), None)
    assert game.predictions(None, None, short, (), "", errors) == ["00", "00"]


def test_history_is_shared_across_cells_and_both_sides_of_the_contrast():
    cells = [("a", "x"), ("b", "x")]
    common = np.ones((2, 5, 8))
    common[:, :, :4] = -1
    # Opposite responses to the very same eight old requests cancel exactly.
    common[1] *= -1
    assert review.resample(cells, common) == [0, 0]
    common[1] *= -1
    common[:, :, ::2] *= -1
    result = review.accuracy(cells, np.zeros((2, 5)), common, calibrated=True)
    assert result["interval_pp"] == [0, 0]
    assert result["including_history_pp"][0] < -5
    assert not result["within_five_points"]
    with pytest.raises(ValueError, match="history size"):
        review.resample(cells, common[..., :7])
    ans = review.accuracy(
        cells, np.ones((2, 5)), common[..., :1] * 0.5, calibrated=False
    )
    assert ans["interval_pp"] == [50, 50] and ans["including_history_pp"] is None


def test_saving_requires_price_and_quality_on_every_bank():
    key = r.REGULAR
    m, n = len(r.CELLS[key]), r.N[key]
    scores = {a: np.tile([1, 1, 1, 0], (m, n, 1)) for a in game.ARMS}
    scores["fixed_paid"][:] = 0
    ledger = {
        a: [
            {
                "renders": 50 if a == "later" else 45,
                "teachers": 16,
                "votes": "12",
                "targeted_pairs": 0,
            }
            for _ in range(m * n)
        ]
        for a in game.ARMS
    }

    def check():
        return review.summarize(key, scores, ledger)

    assert check()["gained"] and check()["saved"]
    assert check()["counts"]["paid"]["grades"] == 2 * m * n
    assert "location_checks" not in check()["counts"]["paid"]
    ledger["paid"][0]["renders"] = 46
    assert not check()["saved"]
    ledger["paid"][0]["renders"] = 45
    scores["paid"][0, 0, 3] = 1
    assert not check()["saved"]
    scores["fixed_paid"][0, 0, 3] = 1
    assert check()["gained"] and not check()["gained_with_price_wrong_cap"]
    scores["fixed_paid"][0, 0, 3] = 0
    scores["paid"][0, :2] = [0, 1, 0, 0]
    assert not check()["saved"] and check()["gained"]
    scores["fixed_paid"][0] = [1, 1, 1, 0]
    assert not check()["saved"] and not check()["gained"]
