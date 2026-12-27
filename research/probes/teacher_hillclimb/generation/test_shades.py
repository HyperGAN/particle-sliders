import numpy as np
import pytest

from . import render
from . import shade_readout as report
from . import shade_trial as trial

pytestmark = pytest.mark.research


def test_shade_training_precedes_independent_reference_images():
    requests = list(render.requests("shades", render.SHADES))
    assert len(requests) == len(set(requests)) == 256
    assert len(render.shades()) == 32
    for j, subject in enumerate(render.shades()):
        group = requests[8 * j : 8 * (j + 1)]
        assert [e for i, e, k in group] == list(render.SHADES)
        for scene, name, action in group:
            assert scene == 1000 + j
            assert render.side(scene) == 384 and render.seed(scene) == 1940000 + j
            assert action == 0
            assert render.prompt(scene, name, action) == (
                subject + ", monochrome photograph printed in " + render.SHADES[name]
            )
    with pytest.raises(ValueError):
        render.prompt(1000, "sepia", 0)
    with pytest.raises(ValueError):
        render.prompt(1001, "gold", 1)


def fixture(split):
    rows = []
    for i, e, k in trial.jobs(split):
        value = (i % 16 + trial.NAMES.index(e)) * 0.01
        r = {"grade": 2 if i % 16 < 10 else 1, "bands": [[value, 0, 0], [0, value, 0]]}
        rows.append([i, e, k, r])
    return {"rows": rows, "source": {**render.settings(), "renders": len(rows)}}


def test_no_reference_or_rejected_colors_in_specific_training():
    rule = trial.search.Rule(16, "trim25", 1)
    f = fixture(trial.PAID)
    before = list(trial.proposals(f, trial.PAID, rule))
    assert len(before) == 24
    for j, row in enumerate(before):
        active = row["arm"] == "all"
        assert row["seed"] == 1950000 + j // 3
        assert row["measurements"] == [16 if active else 10] * 2
        if row["arm"] == "crossed":
            partner = before[((j // 3) ^ 1) * 3]
            assert row["weight"] == partner["weight"]
            assert row["donor"] == partner["effect"]
    for _, _, _, r in f["rows"]:
        if r["grade"] == 1:
            r["bands"] = [[0.8, 0.1, 0], [0, 0.3, 0.3]]
    after = list(trial.proposals(f, trial.PAID, rule))
    assert all(
        (a == b) == (a["arm"] != "all") for a, b in zip(before, after, strict=True)
    )
    with pytest.raises(ValueError):
        list(trial.proposals(fixture(trial.CONTROL), trial.PAID, rule))


def test_missing_band_emits_a_failure_for_each_game_and_estimate():
    inputs = fixture(trial.PAID)
    for _, e, _, row in inputs["rows"]:
        if e == "rust":
            row["bands"][0] = None
    rows = list(trial.proposals(inputs, trial.PAID, trial.search.Rule(16, "trim25", 1)))
    cases = list(trial.design({"rows": rows, "level": 1}))
    assert [j for j, (c, w) in enumerate(cases) if not c.complete] == [0, 1, 5]
    for i, (case, w) in enumerate(cases):
        assert case.complete == (w is not None)
        if w is not None:
            assert np.isfinite(w).all()
        assert list(case.attempts()) == [("direct", None), ("stock", 1950000 + i // 3)]


def test_gates_include_controls_wrong_tint_each_family_and_both_comparisons():
    outcomes = {
        e: {
            a: {
                k: {"joint": a in ("specific", "exact", "all"), "wrong": {}}
                for k in ("stock", "direct")
            }
            for a in report.measurement.METHODS
        }
        for e in trial.NAMES
    }

    def result(ready=True):
        return report.decision(outcomes, ready)["stock"]

    assert result()["specific"] and not result()["selection"]
    assert not result(False)["specific"]
    outcomes["peach"]["exact"]["stock"]["wrong"] = {"subjects": ["silver"]}
    assert not result()["specific"]
    outcomes["peach"]["exact"]["stock"]["wrong"] = {}
    for name in trial.NAMES[:2]:
        outcomes[name]["specific"]["stock"]["joint"] = False
    assert not result()["specific"]
    outcomes["rust"]["specific"]["stock"]["joint"] = True
    for name in trial.NAMES[:4]:
        outcomes[name]["crossed"]["stock"]["joint"] = True
    assert not result()["specific"]
    assert report.decision(outcomes, True)["direct"]["specific"]
