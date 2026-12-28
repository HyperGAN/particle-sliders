import numpy as np
import pytest

from .. import archive
from . import texture_forecast as t

pytestmark = pytest.mark.research


def test_effect_direction_and_strict_limit():
    y = np.zeros((320, 2), int)
    y[:, 1] = 1
    same = t.estimate(y, y)
    assert (
        same["prediction_pp"] == 100
        and same["within_five_points"]
        and same["brier"] == 0
    )
    trial = np.zeros_like(y, float)
    trial[:, 1] = 0.95
    result = t.estimate(y, trial)
    assert result["game_minus_estimate"]["interval_pp"] == [5, 5]
    assert not result["within_five_points"]
    assert result["by_effect"]["prismatic"] == pytest.approx(5.0)
    assert result["brier"] == pytest.approx(0.5 * (0.05**2))


def test_forecast_uses_only_the_first_bank_and_unchanged_teachers():
    source = t.simulate.DATA
    predictions = archive.read(source / t.FILE)
    assert (
        predictions["reference"]
        == archive.read(source / "color-test.json")["source"]["receipt"]
    )
    rows = predictions["predictions"]
    assert [tuple(r["request"]) for r in rows] == list(t.amplitude.tasks())
    frozen = t.forecast.votes.records(source / t.forecast.FILE, t.forecast.HEADER)
    assert [r["selection"] for r in rows] == [r[5] for r in frozen if r[3] == "upper"]
    values = np.array([[r[k] for k in t.COLUMNS] for r in rows])
    assert values.shape == (320, 2, 3)
    assert np.all((values >= 0) & (values <= [1, 80, 24]))
