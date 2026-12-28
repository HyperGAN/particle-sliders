import numpy as np
import pytest

from . import recovery as r
from . import recovery_readout as rr

pytestmark = pytest.mark.research


def answers(name):
    cells, n = r.CELLS[name], r.N[name]
    data = {k: np.tile([1, 1, 1, 0], (len(cells), n, 1)) for k in r.ARMS[name]}
    ledger = {}
    for k in r.ARMS[name]:
        votes = ""
        if name == r.LOCATION and not k.endswith("clean"):
            votes = "1" * (20 if k == "full" else 4)
        row = {"renders": 48, "teachers": 16, "votes": votes, "direct": 1, "pilot": 2}
        row["targeted_pairs"] = 0 if name == r.LOCATION else 16
        ledger[k] = [row.copy() for _ in range(len(cells) * n)]
    return data, ledger


def test_same_estimates_and_paid_inputs_on_unequal_review_budgets():
    todo = list(r.tasks())
    assert len(set(todo)) == len(todo) == 480
    assert len({x[-1] for x in todo}) == 480
    assert sum(len(r.ARMS[x[0]]) for x in todo) == 3040
    assert todo == [x for k in range(20) for x in r.tasks(k)]
    for panel, c, e, s in todo[:24:16]:
        drawings, x = r.collect(r.simulate.DATA, panel, c, e, s)
        assert x["fixed_paid"] is x["paid"]
        assert x["fixed_clean"] is x["clean"]
        assert r.score((drawings, drawings), e, x["clean"].weight) == [1, 1, 1, 0]
        assert r.score((drawings, drawings), e, None) == [0, 0, 0, 0]
        if panel == r.LOCATION:
            assert x["paid"].targeted_pairs == 0
            assert x["paid"].paid == x["full"].paid
            assert len(x["paid"].checks) <= 5 < len(x["full"].checks)
        else:
            assert x["paid"].targeted_pairs >= 16 and not x["paid"].checks
            assert x["paid"].selected == x["stopped_all"].selected
            assert x["full"].record()[1] == 96


def test_failed_control_or_loss_on_one_bank_rules_out_joint_gain():
    name = r.REGULAR
    data, ledger = answers(name)
    for arm in ("fixed_clean", "fixed_paid", "stopped_all"):
        data[arm][:, :4, :3] = 0
    z = rr.summarize(name, data, ledger)
    assert z["gained"] and z["direction"] and z["saving"] and not z["old_clean"]
    assert 0.9 < z["paid_vs"]["fixed_paid"]["metrics"]["joint"]["loss_upper_pp"] < 1
    assert 0.9 < z["counts"]["paid"]["wrong_upper_pp"] < 1
    # A joint gain of two cannot outweigh a loss of two on drawings.
    data["fixed_paid"][:, :4, 0] = 1
    data["paid"][:, :2, :3] = [0, 1, 0]
    assert not rr.summarize(name, data, ledger)["gained"]
    data["paid"][:, :2, :3] = 1
    data["clean"][0, :2, :3] = 0
    bad = rr.summarize(name, data, ledger)
    assert not any(bad[k] for k in ("gained", "direction", "saving", "new_clean"))


def test_location_budget_counts_individual_checks_and_wrong_effect():
    name = r.LOCATION
    data, ledger = answers(name)
    data["fixed_paid"][:, :3, :3] = 0
    assert rr.summarize(name, data, ledger)["saving"]
    ledger["paid"][0]["votes"] = "01101"
    assert not rr.summarize(name, data, ledger)["saving"]
    ledger["paid"][0]["votes"] = "101"
    data["paid"][0, :2, 3] = 1
    no = rr.summarize(name, data, ledger)
    assert not no["saving"] and not no["gained"]
    assert no["counts"]["paid"]["wrong_upper_pp"] > 100 * 2 / 160
    assert 1.85 < no["counts"]["clean"]["wrong_upper_pp"] < 1.87
    assert no["paid_vs"]["fixed_paid"]["metrics"]["wrong"]["worst_cell_pp"] == 10


def test_two_seed_prediction_uses_paired_changes():
    name = r.LOCATION
    y, ledger = answers(name)
    y["fixed_paid"][:, :, :3] = 0
    for row in ledger["fixed_paid"]:
        row["pilot"] = 0
    z = rr.forecast(name, y, ledger)
    assert z["pilot"]["probability_mse"] == 0
    assert z["direct"]["probability_mse"] == 0.5
    assert z["pilot"]["paid_vs"]["fixed_paid"]["within_five_points"]
    assert z["direct"]["paid_vs"]["fixed_paid"]["bias_game_minus_forecast_pp"] == 100


def test_game_gains_and_direct_preservation_have_opposite_directions():
    name = r.REGULAR
    game, _ = answers(name)
    direct, _ = answers(name)
    assert rr.training_value(name, game, direct)["paid"]["can_skip"]
    direct["paid"][:, :4, :3] = 0
    z = rr.training_value(name, game, direct)["paid"]
    assert z["benefit"] and not z["can_skip"]
    assert z["game_minus_estimate"]["metrics"]["joint"]["wins"] == 40
    z = rr.training_value(name, direct, game)["paid"]
    assert not z["benefit"] and z["can_skip"]
    direct["clean"][0, 0, 3] = 1
    assert not rr.training_value(name, game, direct)["paid"]["benefit"]


def test_training_value_requires_own_control_and_absolute_wrong_location_limit():
    name = r.LOCATION
    y, _ = answers(name)
    y["fixed_clean"][0, 0, 3] = 1
    y["paid"][0, :2, 3] = 1
    checks = rr.training_value(name, y, y)
    assert checks["paid"]["controls"] and not checks["fixed_paid"]["controls"]
    assert checks["paid"]["estimate_minus_game"]["preserved"]
    assert not checks["paid"]["direct_wrong_rate_ok"]
    assert not checks["paid"]["can_skip"] and not checks["fixed_paid"]["can_skip"]
    assert checks["full"]["can_skip"]


def test_separate_steps_compare_to_their_own_controls():
    from . import normalized as n

    mode = r.LOCATION
    _, log = answers(mode)
    y = {k: answers(mode)[0] for k in ("original", n.TAG, "adaptive")}
    assert len(list(n.fixed_rows(r.simulate.DATA, 6))) == n.SHARD_SIZE
    y["original"]["paid"][..., :3] = 0
    y["original"]["clean"][..., :3] = 0
    y[n.TAG]["paid"][:, :10, :3] = 0
    p = {k: d["paid"][..., 2] for k, d in y.items()}
    z = n.summarize(mode, y, p, log)
    assert z["units"]["gain"] and z["fields"]["gain"]
    assert not z["simpler"]["preserved"] and not z["controls"]["original"]
    assert z["fields"]["prediction"]["within_five_points"]
    y[n.TAG]["clean"][0, :2, :3] = 0
    z = n.summarize(mode, y, p, log)
    assert not z["units"]["gain"] and z["fields"]["gain"]


def test_relative_rule_needs_only_the_supplied_map_and_covers_all_slots(monkeypatch):
    from . import band, recovery_game, relative, teaching

    source = r.simulate.DATA
    refs = band.reference(source)
    pool = band.pool()
    fixed = relative.fixed(source)
    target = r.units.goal("rim")

    def fail(*args):
        raise AssertionError("accessed evaluation data or a reference")

    monkeypatch.setattr(r.units, "goal", fail)
    monkeypatch.setattr(r.geometry, "bank", fail)
    monkeypatch.setattr(r.region, "goal", fail)
    method = teaching.Design(source, "relative", 13, {})
    ids, s = method.schedule(target, False)
    zero = np.zeros_like(target)
    assert relative.choose(pool, refs, zero, fixed) == fixed
    assert ids != fixed and len(set(ids)) == 16
    assert method.schedule(target, True) == (fixed, 1.0)
    assert 0.25 <= s <= 4
    task = recovery_game.Lesson(0, method.gram(ids) * s**2, ids, s)
    coef = np.broadcast_to(target, (16, *target.shape))
    x, y = recovery_game.demonstration(task, np.arange(16), coef)
    np.testing.assert_allclose(x @ target, y, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        np.linalg.norm(y) / 4, min(13, np.linalg.norm(teaching.inputs(ids) @ target))
    )
    with pytest.raises(ValueError):
        recovery_game.demonstration(task, np.arange(16)[::-1], coef)
    with pytest.raises(ValueError):
        teaching.inputs((ids[0],) * 16)


def test_smaller_predicted_relative_error_for_the_two_edges():
    from . import band, relative

    source = r.simulate.DATA
    refs = band.reference(source)
    pool = band.pool()
    fixed = relative.fixed(source)
    for e in ("prismatic", "rim"):
        target = r.units.goal(e)
        ids = relative.choose(pool, refs, target, fixed)
        constrained = band.choose(pool, refs, target)
        grams = np.array([pool[list(c)].mean(0) for c in (ids, constrained)])
        amplifications = band.textures.objectives(grams, refs) / r.region.energy(
            refs, target
        )
        estimate = amplifications.max(1) * np.maximum(
            3.25**2, r.region.energy(grams, target)
        )
        assert estimate[0] < estimate[1]


def test_reused_texture_scores_preserve_both_choices_and_exact_scale():
    from . import band, relative, teaching, units

    source = r.simulate.DATA
    pool, refs = band.pool(), band.reference(source)
    design = teaching.locked(source)
    for e in (*units.EFFECTS, "prismatic"):
        w = units.goal(e)
        # Rebuild each extension from scratch, in the original summation order.
        ids = np.flatnonzero(np.linalg.eigvalsh(pool)[:, 0] > 1e-5)
        total = np.zeros((13, 13))
        selected = []
        for i in range(16):
            h = (total + pool[ids]) / (i + 1)
            ratios = relative.textures.objectives(h, refs) / r.region.energy(refs, w)
            j = (ratios.max(1) * np.maximum(r.region.energy(h, w), 3.25**2)).argmin()
            selected.append(int(ids[j]))
            total += pool[ids[j]]
            ids = np.delete(ids, j)
        for scale in (1, 0.95):
            fields, multiplier = design.schedule(w * scale, False)
            if scale == 1:
                assert fields == tuple(selected)
            x = teaching.inputs(fields)
            assert (
                multiplier == units.change_units(x, x @ (w * scale), design.length)[2]
            )


def test_prediction_replays_exact_pilot_and_follows_training_length():
    from . import length_forecast as model
    from . import teaching

    design = teaching.locked(r.simulate.DATA)
    w = r.units.goal("prismatic")
    for fixed in (True, False):
        ids, scale = design.schedule(w, fixed)
        matrix = model.transform(design, ids, scale)
        x = teaching.inputs(ids) * scale
        np.testing.assert_allclose(
            matrix.T @ matrix,
            (x.transpose(0, 2, 1) @ x).mean(0) + 1e-8 * np.eye(13),
            atol=1e-12,
            rtol=1e-13,
        )
        norm = np.linalg.norm(matrix @ w)
        errors = design.errors("prismatic", fixed)
        expected = w + errors
        # A doubled map on the same inputs is predicted to reach the same
        # length. Doubling the input factor cuts the prediction in half.
        for gain, size in ((1, 1), (2, 1), (1, 2)):
            result = model.transport(gain * w, size * matrix, norm, matrix @ errors)
            np.testing.assert_allclose(result, expected / size, atol=1e-13, rtol=0)
        assert model.transport(0 * w, matrix, norm, matrix @ errors) is None


def test_forecast_scores_whole_requests():
    from . import length_forecast as model

    name = r.LOCATION
    data, ledger = answers(name)
    data["fixed_paid"][:, :, :3] = 0
    for arm in ledger:
        for row in ledger[arm]:
            row["length"] = 0 if arm == "fixed_paid" else 2
    z = model.quality(name, data, ledger)
    assert z["better_individual"] and z["interval"] == [0.5, 0.5]
    assert z["mse_reduction"] == 0.5 and z["probability_mse"] == 0
    assert z["paid_vs"]["fixed_paid"]["within_five_points"]
    for arm in ("fixed_paid", "paid"):
        for row in ledger[arm]:
            row["length"] = 2 - row["length"]
    z = model.quality(name, data, ledger)
    assert z["mse_reduction"] == -0.5 and not z["better_individual"]
    assert not z["paid_vs"]["fixed_paid"]["within_five_points"]


def test_scale_search_is_the_original_two_error_forecast_at_unit_scale():
    from . import recovery_game as game
    from . import strength_search as q

    for e in q.pixels.EFFECTS:
        w = r.units.goal(e)
        x = r.region.drawings(92)
        boards = (x, x[::-1])
        errors = np.stack([w * 0.07, -w * 0.48])
        assert not q.predict(boards, e, None, errors).any()
        for tick, outcome in zip(q.TICKS, q.predict(boards, e, w, errors), strict=True):
            a = w * tick / 40
            assert [outcome[0], sum(outcome[1:])] == game.predict(boards, e, a, errors)


def test_strength_search_loses_permission_on_one_weak_condition():
    from . import strength_search as q

    a = np.full((2, len(q.stock.CELLS), len(q.TICKS), 3), 21, dtype=int)
    assert q.select(a, 32)["factor"] == 1 and not q.select(a, 32)["qualifies"]
    a[:, :, 4, 1:] = 25
    assert q.select(a, 32)["factor"] == 0.9 and q.select(a, 32)["qualifies"]
    a[0, 0, 4, 1:] = 19
    assert not q.select(a, 32)["qualifies"]
