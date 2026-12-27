"""A repeated image may not fill more slots in a method's inspection."""

import numpy as np
import pytest

from . import ballot, confirm, decoder, render
from . import subjects as s

pytestmark = pytest.mark.research


def test_new_positive_only_collections():
    jobs = list(render.requests("collections", ("sepia", "cyan")))
    assert len(set(jobs)) == len(jobs) == 512
    assert [render.seed(i) for i, _, _ in jobs[::2]] == list(range(1670000, 1670256))
    assert all(render.side(i) == 384 and k == 2 for i, _, k in jobs)
    assert len({render.prompt(*q) for q in jobs}) == 512
    with pytest.raises(ValueError, match="positive suffix"):
        render.prompt(700, "cyan", 5)
    with pytest.raises(ValueError, match="expected a print"):
        list(render.requests("collections", ("off",)))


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


def ids():
    return {m: np.full(64, i, int) for i, m in enumerate(s.METHODS)}


def test_a_missing_block_counts_against_success_but_has_no_votes():
    flags = panel()
    refs = ids()
    flags[s.PAIRED][:16] = False
    refs[s.PAIRED][:16] = -1
    refs[s.PAIRED][16:20] = refs[s.SHORT][16:20]
    results = s.verdict(flags, refs)
    row = results["counts"][s.PAIRED]
    assert row["missing"] == 16 and row["judged"] == sum(row["vote_counts"]) == 48
    assert row["passing"] == 35
    compare = results["short_against"][s.PAIRED]
    assert compare["separately_judged"] == 44 and compare["shared_ballot"] == 4
    assert compare["missing_either"] == 16 and compare["first_only"][-1] == 17
    assert compare["separate_disagreements"][-1] == 1
    flags[s.PAIRED][0] = True
    with pytest.raises(ValueError, match="missing displays"):
        s.verdict(flags, refs)


def test_visual_price_and_forecast_require_different_controls():
    flags = panel()
    base = s.verdict(flags, ids())
    assert base["price_qualified"] and base["screen_qualified"]
    assert base["loss_upper95"] < 0.05
    flags[s.CHART][60] = True
    r = s.verdict(flags, ids())
    assert r["price_qualified"] and not r["screen_qualified"]
    assert r["disagreements"] == 1 and r["disagreement_upper95"] > 0.05
    flags[s.FULL][51] = False
    flags[s.FULL][54] = True
    assert not s.verdict(flags, ids())["price_qualified"]
    assert s.verdict(flags, ids())["lost"] == 1
    flags = panel()
    flags[s.OFF][:5] = True
    spoiled = s.verdict(flags, ids())
    assert not spoiled["price_qualified"] and not spoiled["screen_qualified"]


def test_every_group_needs_at_least_eight_useful_images():
    flags = panel()
    flags[s.EXACT][:] = True
    flags[s.EXACT][:36:4] = False
    result = s.verdict(flags, ids())
    assert result["counts"][s.EXACT]["passing"] == 55
    assert not result["controls"] and not result["price_qualified"]


def test_equal_success_to_a_neutral_estimate_does_not_qualify():
    flags = panel()
    flags[s.NEUTRAL][:52] = True
    assert not s.verdict(flags, ids())["price_qualified"]
