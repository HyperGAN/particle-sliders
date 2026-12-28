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


def test_new_panels_match_each_draw_and_only_change_the_forecast():
    plan = {"adaptive_product": "1", "adaptive_pilot": "2", "adaptive_selection": "on"}
    fixed = (0, 1, 0, 0, 0, 18, 2)
    adaptive = (1, 1, 1, 0, 0, 18, 2)
    actual = scorecard.with_teaching_forecast(plan, fixed, adaptive, "on")
    assert actual == (1, 1, 0.5, 0, 0, 18, 2)
    for key, value in [
        ("adaptive_product", "3"),
        ("adaptive_pilot", "0"),
        ("adaptive_selection", "other"),
    ]:
        with pytest.raises(ValueError, match="different purchase"):
            scorecard.with_teaching_forecast(
                {**plan, key: value}, fixed, adaptive, "on"
            )
    with pytest.raises(ValueError, match="different purchase"):
        scorecard.with_teaching_forecast(plan, fixed, (*adaptive[:6], 1), "on")


def test_shortcuts_copy_a_fit_and_only_charge_for_questions_actually_asked():
    key = ("weak", "prismatic", 1)
    rows = {
        "eight": {key: (1, 1, 1, 0, 0, 20, 4)},
        "ungraded": {key: (0, 1, 0.5, 0, 0, 20, 0)},
    }
    hashes = {("ungraded", key): "early", ("eight", key): "all"}
    plan = {
        "arm": "first",
        "winner": "ungraded",
        "chosen_sha256": "early",
        "votes": "2",
    }
    assert scorecard.selective(plan, hashes, rows, key) == (0, 1, 0.5, 0, 0, 20, 1)
    with pytest.raises(ValueError, match="unmatched"):
        scorecard.selective({**plan, "votes": "12"}, hashes, rows, key)
    later = {**plan, "winner": "eight", "chosen_sha256": "all", "votes": "1221"}
    assert scorecard.selective(later, hashes, rows, key) == rows["eight"][key]


def test_panel_sizes_and_distinct_edits():
    for panel in scorecard.PANELS:
        conditions, effects, n = scorecard.design(panel)
        assert len(set(conditions)) * len(set(effects)) * n == 1000
    assert set(scorecard.design("placement")[1]).isdisjoint(
        scorecard.design("price")[1]
    )
    assert scorecard.design("teaching") == scorecard.design("price")
