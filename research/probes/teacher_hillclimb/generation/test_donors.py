import numpy as np
import pytest

from . import donors as d

pytestmark = pytest.mark.research


def test_use_only_selector_answers_on_the_historical_pairs():
    pairs = d.moonprint.checked(d.simulate.DATA)["training"]
    selected = d.approved(d.simulate.DATA, pairs)
    assert [pairs[i][0] for i in selected] == [18, 24, 25, 30, 36, 43]


def test_missing_band_and_outlier():
    useful = [[0.02, 0.01, -0.05], [0, 0.03, 0.05]]
    bad = [[0.8, -0.9, 0.1], None]
    assert d.estimate([useful] * 2 + [bad]) == {"measurements": [3, 2], "weight": None}
    w = d.estimate([useful] * 3 + [bad])
    np.testing.assert_allclose(w["weight"], d.color.curve(useful), atol=1e-12)
    np.testing.assert_allclose(
        np.array(w["weight"]) @ d.color.palette.LUMA, 0, atol=1e-12
    )
    with pytest.raises(ValueError, match="chroma"):
        d.estimate([[useful[0], [np.nan, 0, 0]]])


def test_counts_include_unavailable_sets_and_ties():
    gram = np.tile(np.eye(4), (64, 1, 1))
    goal = np.eye(4, 3)
    weights = np.stack([goal, goal / 2, goal])
    ok = np.array([True, True, False, True])
    for selected in (0, 1, 2, 3):
        r = d.rank(gram, goal, (selected, ok, weights))
        assert r["approved_scenes"] == (64 if selected in (0, 3) else 0)
        assert r["sets"] == 4 and r["complete"] == 3
        assert r["better"] == (0 if selected in (0, 3) else 2)
        assert r["tied"] == 2
        assert r["counts"][0] == r["counts"][-1] == 2
