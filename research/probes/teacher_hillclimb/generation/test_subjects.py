"""A repeated image may not fill more slots in a method's inspection."""

import numpy as np
import pytest

from . import ballot, confirm, decoder, render
from . import subjects as s

pytestmark = pytest.mark.research


def test_each_method_uses_different_subjects_per_collection():
    assert ballot.design_for("subjects-votes") == s.DESIGN
    for e in s.DESIGN.styles:
        ids = []
        for b in confirm.BLOCKS:
            for arm in ("positive", "balanced", "reference", "identity"):
                c = decoder.Case(b, e, arm, "unused", ())
                assigned = s.DESIGN.subjects(c)
                assert list(assigned) == list(range(600 + len(ids), 616 + len(ids)))
                assert np.bincount(np.array(assigned) % 4).tolist() == [4] * 4
            ids.extend(assigned)
        assert ids == list(render.FOLDS["subjects"])


def panel():
    data = {m: np.zeros((64, 4), dtype=bool) for m in s.METHODS}
    for m in (s.SHORT, s.FULL, s.CHART, s.EXACT):
        data[m][:52] = True
    data[s.NEUTRAL][:51] = True
    data[s.PAIRED][:51] = True
    return data


def test_visual_price_and_forecast_require_different_controls():
    flags = panel()
    base = s.verdict(flags)
    assert base["price_qualified"] and base["screen_qualified"]
    assert base["loss_upper95"] < 0.05
    flags[s.CHART][60] = True
    r = s.verdict(flags)
    assert r["price_qualified"] and not r["screen_qualified"]
    assert r["disagreements"] == 1 and r["disagreement_upper95"] > 0.05
    flags[s.FULL][51] = False
    flags[s.FULL][54] = True
    assert not s.verdict(flags)["price_qualified"]
    assert s.verdict(flags)["lost"] == 1
    flags = panel()
    flags[s.OFF][:5] = True
    spoiled = s.verdict(flags)
    assert not spoiled["price_qualified"] and not spoiled["screen_qualified"]


def test_every_group_needs_at_least_eight_useful_images():
    flags = panel()
    flags[s.EXACT][:] = True
    flags[s.EXACT][:36:4] = False
    result = s.verdict(flags)
    assert result["counts"][s.EXACT]["passing"] == 55
    assert not result["controls"] and not result["price_qualified"]


def test_equal_success_to_a_neutral_estimate_does_not_qualify():
    flags = panel()
    flags[s.NEUTRAL][:52] = True
    assert not s.verdict(flags)["price_qualified"]
