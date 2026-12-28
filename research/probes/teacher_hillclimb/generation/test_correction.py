import numpy as np
import pytest

from .. import archive
from . import correction as plan
from . import correction_readout as scores

pytestmark = pytest.mark.research


def test_new_training_exports_are_unavailable_to_the_forecast(tmp_path):
    source = plan.simulate.DATA
    for name in (plan.HISTORY, plan.combined.PLAN, plan.few_game.PLAN):
        (tmp_path / name).write_bytes((source / name).read_bytes())
    plan.predict(tmp_path, tmp_path)
    contents = (tmp_path / plan.FORECAST).read_bytes()
    assert archive.digest(contents) == plan.LOCK
    record = archive.read(tmp_path / plan.FORECAST)
    assert (
        sum(
            v["past"]["attempts"] for a, v in record["arms"].items() if a != "reference"
        )
        == 1680
    )
    assert (
        sum(
            v["early"]["attempts"]
            for a, v in record["arms"].items()
            if a != "reference"
        )
        == 200
    )
    (tmp_path / plan.combined.PLAN).write_bytes(b"")
    with pytest.raises(ValueError, match="changed acquisition"):
        plan.predict(tmp_path, tmp_path)


def test_old_matched_rows_cancel_and_weights_include_later_requests():
    rng = np.random.default_rng(39)
    x = rng.integers(2, size=(10, 24, 2))
    later = np.ones((10, 16, 2), int)
    earlier = np.zeros_like(x)
    y = rng.integers(2, size=(10, 32, 2))
    past = {
        "first": {"balanced": earlier, "breadth": x, "agreement": earlier},
        "second": {"balanced": later, "agreement": later},
        "adaptive": {"small": y, "full": y},
    }
    draws = scores.history_draws(past, rng, 31)
    np.testing.assert_allclose(draws["old_game"]["balanced"], 0.4)
    for arms in draws.values():
        np.testing.assert_array_equal(arms["balanced"], arms["agreement"])
        np.testing.assert_array_equal(arms["small"], arms["full"])
        np.testing.assert_array_equal(arms["small"], arms["reference"])


def test_same_old_history_does_not_add_noise_to_the_price_difference():
    source = plan.simulate.DATA
    past, fast = plan.historical(source), plan.fast_results(source)
    forecast = archive.read(source / plan.FORECAST)
    results = scores.compare(fast, fast, past, forecast, count=91)
    rows = results["small/reference"]["methods"]
    for m in ("fast", "small_history", "all_history"):
        assert rows[m]["fixed_pp"] == rows[m]["both_pp"] == [0, 0]
    assert rows["old_game"]["forecast_pp"] == 0
    primary = results["full/balanced"]["methods"]
    assert primary["fast"]["within_five"]
    for m in ("small_history", "all_history", "old_game"):
        assert not primary[m]["within_five"]
    assert scores.interval([0.05 - 1e-15] * 3) == [5, 5]
