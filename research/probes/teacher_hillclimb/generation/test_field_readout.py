"""Table-level tests for the frozen model check. No model files required."""

from copy import deepcopy

import pytest

from . import field_readout as readout
from . import simulate


def row(i=604):
    return {
        "effect": "silver",
        "strength": 1.0,
        "scene": i,
        "sha256": "a" * 64,
        "off": 0.25,
        "on": 0.75,
        "quality": 0.8,
        "matched": 0.6,
        "off_grade": 1,
        "on_grade": 2,
        "valid": 1,
        "gain": 0.4,
        "success": 1,
    }


def test_menu_and_review_votes_are_paired():
    menu = readout.load_menu(simulate.DATA)
    good = readout.judgments(simulate.DATA)
    rows = [readout.teacher_summary(item, good) for item in menu["menus"].values()]
    assert len(rows) == 6 and len(list(readout.studies(menu))) == 11
    assert len(menu["jobs"]) == 200
    assert [
        sum(r[k] for r in rows)
        for k in ["checks", "replaced", "before", "after", "gained", "lost"]
    ] == [191, 16, 33, 44, 11, 0]
    item = menu["menus"]["first/sepia/visual_agreement"]
    assert item["before"] == item["after"]
    assert readout.identifier("first", "sepia", "after", item) == "first-sepia-before"


def test_report_counts_intact_edits_separately_from_teachers(capsys):
    menu = readout.load_menu(simulate.DATA)
    score = readout.summarize(simulate.DATA, menu)
    readout.display(score, len(menu["test"]))
    lines = capsys.readouterr().out.splitlines()
    assert " ".join(lines[-2].split()) == "Total 33 → 44 of 96 46 → 45 of 192 0 1"
    assert "same 32 subjects" in lines[-1]


def test_reordering_kept_teachers_can_affect_calibration():
    menu = readout.load_menu(simulate.DATA)["menus"]
    totals = {key: readout.teacher_summary(item, set()) for key, item in menu.items()}
    assert [
        sum(x[k] for x in totals.values())
        for k in ("retained", "moved", "partition_changes")
    ] == [80, 20, 11]
    assert {
        k: x["partition_changes"] for k, x in totals.items() if x["partition_changes"]
    } == {
        "first/silver/visual_agreement": 3,
        "second/silver/visual_agreement": 3,
        "second/cyan/visual_agreement": 5,
    }


def test_choose_on_success_then_gain_then_smaller_strength():
    panels = [
        {"success": result, "gain": gain, "strength": s}
        for s, result, gain in zip(
            readout.STRENGTHS, [0, 1, 1, 1], [0.9, 0.1, 0.3, 0.3], strict=True
        )
    ]
    assert readout.select(panels) == 1
    for p in panels:
        p["success"] = 0
    assert readout.select(panels) == 0.25
    with pytest.raises(ValueError, match="incomplete"):
        readout.select(panels[1:])


def test_invalid_and_already_clear_stay_in_the_denominator():
    before = [row(i) for i in range(600, 604)]
    before[0].update(matched=0.49, valid=0, success=0, gain=0)
    before[1].update(off_grade=2, success=0)
    before[2].update(on_grade=1, success=0)
    panel = readout.checked_rows(before, [600, 601, 602, 603], "silver", 1.0)
    assert panel == {"success": 1, "gain": 0.3, "strength": 1.0}
    after = deepcopy(before)
    after[0] = row(600)
    after[2]["on_grade"] = 2
    after[2]["success"] = 1
    after[3]["on_grade"] = 1
    after[3]["success"] = 0
    changes = readout.compare(before, after)
    assert (
        changes["wins"],
        changes["losses"],
        changes["net"],
        changes["assigned"],
    ) == (2, 1, 1, 4)
    assert changes["gain_change"] == 0.1


@pytest.mark.parametrize(
    "field,value",
    [
        ("scene", 605),
        ("effect", "cyan"),
        ("strength", 0.5),
        ("on_grade", 0),
        ("off", 0.4),
        ("off_grade", -1),
        ("quality", 0.49),
        ("valid", 0),
        ("success", 0),
        ("sha256", "x"),
        ("gain", float("nan")),
    ],
)
def test_reject_inconsistent_pixel_receipts(field, value):
    with pytest.raises(ValueError):
        readout.checked_rows([{**row(), field: value}], [604], "silver", 1.0)


def test_detect_missing_partner_and_different_off_before_comparing():
    with pytest.raises(ValueError, match="unpaired"):
        readout.compare([row()], [])
    with pytest.raises(ValueError, match="different baselines"):
        readout.compare([row()], [{**row(), "off": 0.2}])


def test_neutral_decode_check_distinguishes_raw_values_and_display():
    import numpy as np

    from .field_zero import compare

    base = np.array([[[1.0, 0.25, 0.0]]], dtype=np.float32)
    exact = compare(42, base, base)
    assert exact["archived"] == exact["standalone"]
    assert exact["max_abs_rgb"] == exact["max_abs_code"] == 0
    clipped = compare(42, base, base + np.array([[[0.25, 0, -0.25]]], np.float32))
    assert clipped["different_channels"] == 0
    assert (
        clipped["archived"] != clipped["standalone"] and clipped["max_abs_rgb"] == 0.25
    )
    assert compare(42, base, base * 0)["different_channels"] == 2
    with pytest.raises(ValueError):
        compare(42, base, base * np.nan)
