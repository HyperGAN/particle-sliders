"""Neither the price nor the channel correction may be chosen on the fresh data."""

from itertools import product

import numpy as np
import pytest

from . import collection_search, color, sepia, simulate, standards
from . import sepia_readout as outcome

pytestmark = pytest.mark.research


def test_fixed_grid_and_new_arms():
    earlier = next(sepia.previous(simulate.DATA))
    for key, (price, stat, factor) in sepia.RULES.items():
        prior = collection_search.estimate(
            earlier[:price], collection_search.Rule(price, stat, 1.0)
        )
        estimate = sepia.estimate(earlier[:price], key)
        assert estimate.renders == price and estimate.measurements == prior.measurements
        if factor == 1:
            np.testing.assert_array_equal(prior.weight, estimate.weight)
        else:
            assert not np.array_equal(prior.weight, estimate.weight)
        with pytest.raises(ValueError, match="number of paid"):
            sepia.estimate(earlier[: price - 1], key)


def test_correction_only_changes_blue_before_recentering():
    raw = color.chroma(np.array([[0.30, 0.21, 0.13], [0.8, 0.7, 0.59]]))
    w = sepia.adjust(raw, 1.05)
    z = np.outer(color.KNOTS, np.ones(3))
    changes = color.edit(z, w) - z
    np.testing.assert_allclose(
        changes, color.chroma(raw * [1, 1, 1.05]), atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(changes @ color.palette.LUMA, 0, atol=1e-12)
    assert sepia.adjust(None, 1.05) is None
    with pytest.raises(ValueError):
        sepia.adjust(raw, 2)


def test_no_retry_or_alternate_price_after_missing_calls():
    for key in ("corrected", "short_corrected"):
        seen = []
        result = sepia.collect(seen.append, method=key)
        assert seen == list(range(sepia.RULES[key][0]))
        assert result.renders == len(seen) and result.weight is None
        assert result.measurements == (0, 0)


def test_all_seven_first_fits_have_the_same_seed():
    w = standards.standards(simulate.DATA)["sepia"]
    record = {
        "level": 0.15,
        "rows": [
            {
                "block": b,
                "effect": e,
                "target": method,
                "weight": w.tolist() if method != "blue" else None,
            }
            for (b, e), method in product(sepia.CELLS, ("exact", *sepia.RULES))
        ],
    }
    assert len(list(sepia.design(record))) == 112
    for i in range(16):
        cases = list(sepia.design(record, i))
        assert len(cases) == 7
        for case, _ in cases:
            assert case.complete == (case.target != "blue")
            assert list(case.attempts()) == [("direct", None), ("stock", 2320000 + i)]


def test_exact_paired_rule_and_minimum_yield():
    a = np.ones(16, dtype=int)
    b = a.copy()
    b[:4] = 0
    assert not outcome.improvement(a, b)["improved"]
    b[4] = 0
    change = outcome.improvement(a, b)
    assert change["improved"] and change["one_sided"] == 1 / 32
    assert outcome.improvement(b, a)["one_sided"] == 1
    assert not outcome.improvement(b, b * 0)["improved"]
    assert outcome.improvement(b, b)["one_sided"] == 1


def test_no_cheaper_win_without_primary_and_dose_controls():
    counts = {
        k: {"stock": {"joint": 16, "wrong": 0}, "renders": 16 * n}
        for k, (n, _, _) in sepia.RULES.items()
    }
    counts["exact"] = {"stock": {"joint": 16, "wrong": 0}, "renders": 0}
    table = {
        k: {"fast": np.ones(16, dtype=int), "stock": np.ones(16, dtype=int)}
        for k in counts
    }
    table["median"]["stock"][:6] = 0

    def report(doses=True):
        return outcome.decisions(table, counts, doses, "stock")

    assert not report(False)["fixed_price"]
    assert report()["fewer"] and not report()["forecast_fixed"]
    table["median"]["fast"][:6] = 0
    assert report()["forecast_fewer"]
    counts["corrected"]["stock"]["wrong"] = 1
    assert not report()["fixed_price"] and not report()["fewer"]
