"""Check the paired audit against all samples of a small population."""

from itertools import combinations

import numpy as np
import pytest

from . import sample

pytestmark = pytest.mark.research


def test_correction_is_unbiased_even_for_a_bad_forecast():
    y = np.array([1, -1, 0, 0, 1])
    f = np.array([0.7, 1, -1, 0.1, -0.8])
    estimates = []
    for chosen in combinations(range(1, len(y)), 2):
        weight = np.zeros_like(y)
        weight[0] = 1
        weight[list(chosen)] = 2
        estimates.append(sample.estimate(f, weight, y[weight > 0]))
        with pytest.raises(ValueError):
            sample.estimate(f, weight, y)
    assert max(estimates) > 1  # Clipping would bias the answer.
    assert np.mean(estimates) == pytest.approx(y.mean())
    assert np.var(estimates) == pytest.approx(sample.variance((y - f)[1:], 2, 5))
    assert sample.variance(y, 5, 5) == 0


def test_forecasts_and_counts_frozen_before_observing_game_answers():
    raw, f, weights = sample.draw(sample.DATA)
    assert raw == (sample.DATA / "sample.csv").read_bytes()
    assert (
        sample.archive.digest(raw)
        == "4091cb62af91023b462c41fb1e307da85d5aa5de49204fd7c39f3cca82551ec3"
    )
    assert np.all((weights > 0).sum(1) == 80)
    assert np.all(weights.sum(1) == 160)
    assert np.all(weights[-1].reshape(10, 16).sum(1) == 16)
    assert (weights[0] == 5).sum() == 20
    assert (weights[0] == 1).sum() == 60
    assert f.mean() == pytest.approx(0.0625)


def test_all_missing_guesses_and_uniform_designs():
    _, _, weights = sample.draw(sample.DATA)
    x = np.repeat([0, 1], 80)
    result = sample.measure(x, np.zeros(160), weights)
    assert result["designs"]["by_cell"]["rms_pp"] == 0
    assert result["designs"]["by_cell"]["estimate_pp"] == 50
    assert result["designs"]["uniform"]["rms_pp"] == pytest.approx(
        100 * np.sqrt(x.var(ddof=1) / 160)
    )
    assert not result["passes"]
    perfect = sample.measure(x, x, weights)["designs"]["proposed"]
    assert perfect == {"rms_pp": 0, "estimate_pp": 50, "error_pp": 0}
    with pytest.raises(ValueError):
        sample.measure(x[:-1], x, weights)


def test_informative_forecast_fits_budget_and_beats_both_simple_samples():
    _, _, weights = sample.draw(sample.DATA)
    x = np.tile([1, 0], 80)
    result = sample.measure(x, x, weights)
    assert result["passes"]
    assert result["full_pp"] == 50
    assert result["designs"]["priority"]["rms_pp"] > 0


def test_evaluation_binds_the_two_complete_game_tables_and_plan(tmp_path):
    import csv

    u = sample.uncertainty
    for name in (sample.FILE, u.FILE):
        (tmp_path / name).write_bytes((sample.DATA / name).read_bytes())
    forecasts = list(sample.votes.records(tmp_path / u.FILE, u.HEAD))
    columns = sample.stock.columns(True)
    for group, rows in ((u.g, forecasts[:1200]), (u.middle_game, forecasts[1200:])):
        with (tmp_path / f"{group.TRIALS}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            for model in ("stock", "fast"):
                for row in rows:
                    bit = row[6] if model == "fast" else int(row[3] == "middle")
                    fields = dict(zip(sample.stock.HEAD, row[:6], strict=True))
                    writer.writerow({**fields, "learner": model, "nominal": bit})
    result = sample.evaluate(tmp_path)
    assert result["full_pp"] == 100 and result["forecast_pp"] == 6.25
    assert result["designs"]["uniform"]["estimate_pp"] == 100
    with (tmp_path / sample.FILE).open("ab") as file:
        file.write(b"\n")
    with pytest.raises(ValueError, match="sample changed"):
        sample.evaluate(tmp_path)
    (tmp_path / u.FILE).write_bytes(b"")
    with pytest.raises(ValueError, match="forecasts changed"):
        sample.evaluate(tmp_path)
