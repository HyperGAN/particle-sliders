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


def test_selector_credit_is_separate_from_a_print_improvement():
    from . import donor_check as dc

    reference = {str(x): {"working": x == 1} for x in dc.readout.DOSES}
    fits = {
        "stock": {
            k: {
                "working": (
                    3 if k == "exact" else 2 if k in ("approved", "all") else 0
                ),
                "other": 0,
            }
            for k in dc.INSPECT
        }
    }
    seen = {
        k: {
            "working": k in ("approved", "exact"),
            "useful": 64 if k in ("approved", "exact") else 0,
        }
        for k in dc.INSPECT
    }
    report = dc.decision(fits, seen, reference)
    assert report["passes"] and not report["beats_all_positive"]
    fits["stock"]["all"]["working"] = 1
    assert dc.decision(fits, seen, reference)["beats_all_positive"]
    seen["identity"]["useful"] = 9
    assert not dc.decision(fits, seen, reference)["passes"]
    seen["identity"]["useful"] = 0
    fits["stock"]["shared"]["working"] = 2
    assert not dc.decision(fits, seen, reference)["passes"]


def test_all_subsets_count_and_no_archive_positions_change():
    index, good, w = d.alternatives(d.simulate.DATA)
    assert good.shape == (8008,) and good[index]
    selected = {c.target: a for c, a in d.design(d.simulate.DATA)}["approved"]
    np.testing.assert_array_equal(w[good[:index].sum()], selected)
    assert w.shape == (good.sum(), 4, 3)


def test_same_marginals_do_not_imply_shared_decisions():
    from . import print_agreement as a

    x = np.full((64, 4), True)
    y = x.copy()
    x[1] = False
    y[3] = False
    assert a.counts(x) == a.counts(y)
    tallies = a.compare(x, y)
    assert tallies["both"] == [62] * 4
    assert tallies["first_only"] == tallies["second_only"] == [1] * 4
    assert a.upper(0, 64) == pytest.approx(1 - 0.05 ** (1 / 64))
    assert a.upper(0, 64) < 0.05 < a.upper(1, 64)
    p = a.upper(1, 64)
    assert (1 - p) ** 64 + 64 * p * (1 - p) ** 63 == pytest.approx(0.05)
    assert a.upper(64, 64) == 1.0
    with pytest.raises(ValueError):
        a.upper(-1, 64)
