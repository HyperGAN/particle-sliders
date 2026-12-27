"""A comparison must not combine different draws or turn short purchases into wins."""

import pytest

from . import scorecard

pytestmark = pytest.mark.research


def sample():
    plan = dict(
        zip(
            scorecard.COLUMNS,
            ["weak", "prismatic", "1", "six", "16", "input"],
            strict=True,
        )
    )
    result = {**plan, "drawings": "1", "photos": "1", "joint": "1", "wrong": "0"}
    return {
        **plan,
        "renders": "20",
        "targeted_pairs": "0",
        "votes": "001",
        "pilot": "1",
    }, result


def test_forecast_ties_and_cost_units():
    plan, result = sample()
    row = scorecard.observation(plan, result, result)
    assert row == (1, 1, 0.5, 0, 0, 20, 3)
    data = {
        "names": {"six": "Six"},
        "cells": [{"n": 2, "totals": {"six": scorecard.subtotal([row, row])}}],
    }
    assert scorecard.summary(data, 0).endswith("20.000")
    assert scorecard.summary(data, 2).endswith("26.000")
    for invalid in [-1, float("inf"), float("nan")]:
        with pytest.raises(ValueError, match="price"):
            scorecard.summary(data, invalid)


def test_adaptive_inherits_the_complete_chosen_row():
    key = ("weak", "prismatic", 1)
    rows = {
        "four": {key: (1, 1, 0.5, 0, 0, 8, 2)},
        "six": {key: (0, 0, 0, 0, 0, 14, 4)},
    }
    hashes = {("four", key): "first", ("six", key): "next"}
    plan = {"winner": "six", "chosen_sha256": "next"}
    assert scorecard.chosen(plan, hashes, rows, key) == rows["six"][key]
    with pytest.raises(ValueError, match="unmatched"):
        scorecard.chosen({**plan, "winner": "four"}, hashes, rows, key)


def test_missing_pairs_are_failures_and_mismatched_outcomes_rejected():
    plan, result = sample()
    with pytest.raises(ValueError, match="different fits"):
        scorecard.observation(plan, result, {**result, "seed": "2"})
    with pytest.raises(ValueError, match="invalid outcome"):
        scorecard.observation(plan, result, {**result, "drawings": "0"})
    plan["teachers"] = result["teachers"] = "5"
    with pytest.raises(ValueError, match="invalid outcome"):
        scorecard.observation(plan, result, result)
    result.update(drawings="0", photos="0", joint="0")
    plan["pilot"] = "0"
    assert scorecard.observation(plan, result, result)[3] == 1
