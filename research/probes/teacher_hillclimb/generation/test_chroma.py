"""Check the algebra, controls and scoring for the grayscale transfer."""

from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from . import chroma_chart as chart
from . import chroma_readout as scores
from . import color, confirm, equalize, palette, readout, simulate, standards

pytestmark = pytest.mark.research


def test_both_directions_equal_all_swatches_legal():
    x = chart.charts.fields()
    for w in standards.standards(simulate.DATA).values():
        y = equalize.fields(w, 0.155)
        assert x.shape == y.shape == (16, 4096, 4)
        np.testing.assert_array_equal(y[..., -1], 1.0)
        assert 0 <= y.min() and y.max() <= 1
        delta = y @ w
        display = y[..., :3] + delta
        assert 0 <= display.min() and display.max() <= 1
        np.testing.assert_allclose(delta @ palette.LUMA, 0, atol=1e-14)
        np.testing.assert_allclose(delta.mean(axis=1), 0, atol=1e-14)
        expected = np.broadcast_to([0.155 * 64, 0.155 * 64, 0], (16, 3))
        np.testing.assert_allclose(np.linalg.svdvals(delta), expected, atol=1e-12)
        before = np.linalg.svdvals((x @ w)[0])
        assert abs(before[0] - before[1]) > 0.1


def test_incompatible_chart_fails_closed():
    w = standards.standards(simulate.DATA)["silver"]
    with pytest.raises(ValueError, match="print"):
        equalize.fields(w, 0.103)
    with pytest.raises(ValueError, match="swatch"):
        equalize.fields(w + 0.02, 0.16)
    with pytest.raises(ValueError, match="swatch"):
        equalize.fields(color.curve([[1, 0, 0], [1, 0, 0]]), 0.21)


def test_silver_uses_all_three_seeds_and_the_same_count_of_calibration_images():
    w = standards.standards(simulate.DATA)["silver"]
    rows = [
        {"seed": i, "strength": t, "weight": w * (1 if t in (0.155, 0.16) else 1.05)}
        for t, i in product(equalize.STRENGTHS, equalize.SEEDS)
    ]
    gram = np.broadcast_to(np.eye(4), (24, 4, 4))
    choice = equalize.select(rows, gram, w)
    assert choice["choice"] == 0.155
    rows[18]["weight"] = w * 1.1
    assert equalize.select(rows, gram, w)["choice"] == 0.16
    with pytest.raises(ValueError, match="sweep"):
        equalize.select(rows[:-1], gram, w)
    with pytest.raises(ValueError, match="sweep"):
        equalize.select(rows[::-1], gram, w)
    with pytest.raises(ValueError, match="count"):
        equalize.select(rows, gram[:23], w)


def test_transfer_identity_and_no_intermediate_clipping():
    goals = standards.standards(simulate.DATA)
    silver = goals["silver"]
    noisy = silver + 0.03 * np.eye(4, 3)
    x = np.array(list(product((0.0, 1.0), repeat=3)))
    for w in (goals["sepia"], goals["cyan"]):
        np.testing.assert_allclose(chart.transfer(silver, silver, w), w, atol=1e-14)
        z = x - (color.edit(x, w) - color.edit(x, silver))
        assert z.min() < 0 and z.max() > 1
        corrected = color.edit(z, noisy) - z + x
        np.testing.assert_allclose(
            color.edit(x, chart.transfer(noisy, silver, w)), corrected, atol=1e-14
        )


def test_actual_teachers_are_the_same_rule_on_both_inputs(monkeypatch):
    monkeypatch.setattr(equalize, "locked", lambda source: 0.21)
    data = simulate.DATA
    targets = chart.targets(data)
    assert len(targets) == 24
    seen = set()
    for idx, (b, e) in enumerate(confirm.CELLS):
        for case, pair in chart.training(data, idx):
            assert (case.block, case.effect) == (b, e)
            assert case.complete and len(set(case.choices)) == 16
            x, y = pair
            np.testing.assert_allclose(y, x @ targets[b, e, case.target], atol=1e-14)
            for learner, seed in case.attempts():
                assert learner == "stock" and 980000 <= seed < 980073
                seen.add((seed, case.arm, case.target))
    assert len(seen) == 144


def panel():
    styles, controls = {}, {}
    for e in scores.PANEL.styles:
        controls[e] = {str(d): {"working": d == 1.0} for d in readout.DOSES}
        styles[e] = {
            "forecast": {"passes": True},
            "targets": {
                t: {
                    "scores": {
                        "original": {"visible": 7 if e == "sepia" else 12},
                        "balanced": {
                            "visible": 11 if t == "exact" else 10,
                            "faithful": 11,
                            "other": 0,
                        },
                    }
                }
                for t in chart.TARGETS
            },
        }
    return styles, controls


def test_thresholds_for_accuracy_reproduction_and_reference_are_separate():
    data, controls = panel()
    assert all(scores.decision(data, controls).values())
    altered = deepcopy(data)
    altered["sepia"]["targets"]["exact"]["scores"]["original"]["visible"] = 8
    assert not scores.decision(altered, controls)["exact_repaired"]
    controls["cyan"]["0.5"]["working"] = True
    assert not scores.decision(data, controls)["exact_repaired"]
    controls["cyan"]["0.5"]["working"] = False
    data["cyan"]["targets"]["suffix"]["scores"]["balanced"]["visible"] = 9
    assert scores.decision(data, controls) == {
        "exact_repaired": True,
        "reproduced_estimates": True,
        "matched_reference": False,
        "silver_predicts": True,
    }
    data["sepia"]["targets"]["clear"]["scores"]["balanced"]["faithful"] = 10
    assert not scores.decision(data, controls)["reproduced_estimates"]


def test_plateau_in_aggregate_is_insufficient_for_cheap_substitution():
    rows = []
    for arm, t, i in product(scores.ARMS, chart.TARGETS, range(12)):
        rows.append(
            {
                "arm": arm,
                "block": str(i // 3),
                "seed": str(i),
                "effect": "sepia",
                "target": t,
                "teachers": "16",
                "visible": int((i // 3 if arm == "direct" else i) % 2 == 0),
                "passing": 53,
                "continuous": 1,
                "calibrated": 1,
                "other": 0,
            }
        )
    fits = [{"working": True, "mse": 0.0} for _ in rows]

    def screen():
        return scores.report(rows, fits)["forecast"]

    assert screen()["passes"]
    held = [r for r in rows if r["arm"] == "transfer"]
    held[0]["visible"] = 0
    assert screen()["passes"]
    held[2]["visible"] = 0
    assert not screen()["passes"]
    held[1]["visible"] = 1
    assert screen()["passes"]
    held[3]["visible"] = 1
    assert not screen()["passes"]
    held[3]["visible"] = 0
    held[3]["other"] = 1
    assert not screen()["passes"]


def test_balanced_wrong_tint_also_vetoes_silver_agreement():
    rows = []
    for arm, t, i in product(scores.ARMS, chart.TARGETS, range(12)):
        rows.append(
            {
                "arm": arm,
                "block": str(i // 3),
                "seed": str(i),
                "effect": "cyan",
                "target": t,
                "teachers": "16",
                "visible": int(arm != "original" or i < 11),
                "passing": 55,
                "continuous": 1,
                "calibrated": 1,
                "other": 0,
            }
        )
    fits = [{"working": True, "mse": 0.0} for _ in rows]
    data, controls = panel()
    data["cyan"] = scores.report(rows, fits)
    assert (
        data["cyan"]["targets"]["suffix"]["scores"]["direct"]["collections_passing"]
        == 4
    )
    assert all(scores.decision(data, controls).values())
    bad = next(r for r in rows if (r["arm"], r["target"]) == ("balanced", "suffix"))
    bad["other"] = 1
    data["cyan"] = scores.report(rows, fits)
    assert scores.decision(data, controls) == {
        "exact_repaired": True,
        "reproduced_estimates": True,
        "matched_reference": False,
        "silver_predicts": False,
    }
