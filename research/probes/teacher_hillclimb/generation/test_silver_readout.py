"""Decision boundaries for the positive control, independent of installed torch."""

from copy import deepcopy

import pytest

from . import silver_readout as silver


def cases():
    return {
        k: {"encoded_hits": 9, "paired": {"net": 8, "gain_change": 0.01}}
        for k in silver.FITS
    }


def test_encoded_must_keep_the_same_subjects():
    direct = set(range(24))
    result = silver.decide(direct, set(range(18)), cases())
    assert result == {"reachable": True, "promising": True}
    missed = silver.decide(direct, set(range(7, 25)), cases())
    assert missed == {"reachable": False, "promising": False}
    assert not silver.decide(set(range(12)), set(range(15)), cases())["reachable"]


@pytest.mark.parametrize("name", silver.FITS)
@pytest.mark.parametrize(
    "metric,value", [("encoded_hits", 8), ("net", 7), ("gain_change", 0)]
)
def test_both_sliders_must_improve(name, metric, value):
    fits = cases()
    dest = fits[name] if metric == "encoded_hits" else fits[name]["paired"]
    dest[metric] = value
    result = silver.decide(set(range(24)), set(range(17)), fits)
    assert result == {"reachable": False, "promising": False}
    result = silver.decide(set(range(22)), set(range(17)), fits)
    assert result == {"reachable": True, "promising": False}


def test_one_fit_alone_is_incomplete():
    fits = cases()
    fits.pop(silver.FITS[0])
    with pytest.raises(ValueError, match="both matched"):
        silver.decide(set(range(24)), set(range(18)), fits)


def test_control_must_match_the_recipe_and_strength():
    raw = silver.field.sha([silver.RECIPE, "encoded"])
    row = {
        "raw": raw,
        "scene": 1,
        "effect": "silver",
        "strength": 1.0,
        "sha256": "0" * 64,
        "off_grade": 0,
        "on_grade": 2,
        "off": 0.0,
        "on": 0.8,
        "quality": 0.9,
        "matched": 0.9,
        "valid": 1,
        "success": 1,
        "gain": 0.72,
    }
    panel = {"rows": [row], "strength": 1.0, "success": 1, "gain": 0.72}
    assert silver.verify_panel(panel, raw, [1], 1.0) == [row]
    for item in ["raw", "success", "strength", "scene"]:
        bad = deepcopy(panel)
        bad["rows"][0][item] = 0
        with pytest.raises(ValueError):
            silver.verify_panel(bad, raw, [1], 1.0)
