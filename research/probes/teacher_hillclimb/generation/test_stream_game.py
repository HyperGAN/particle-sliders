"""Stream controls always use the same 16 examples, scale and test banks."""

import numpy as np
import pytest

from . import middle, simulate, stock
from . import stream_game as sg

pytestmark = pytest.mark.research


def test_paired_selection_including_controls(monkeypatch):
    key = next(middle.tasks(True))
    monkeypatch.setattr(sg, "tasks", lambda shard=None: [key])
    draws = list(sg.trials(simulate.DATA))
    assert len(draws) == 13
    cases = {h[3]: (t, s, w, rec) for (t, h, s, w), rec in draws}
    assert tuple(cases) == (*sg.TARGETED, *sg.COARSE)
    for k, (t, s, w, rec) in cases.items():
        assert rec[:3] == list(key)
        assert np.array_equal(t.gram, cases["clean"][0].gram)
        assert np.array_equal(s, np.arange(rec[4]))
        assert len(w) == rec[4]
        assert rec[4] == 16 and np.all(w == w[0])
        if k.endswith("all"):
            assert len(rec[8].split()) == 16
        elif k != "clean":
            assert len(rec[8].split()) == 6
        if "stopped" in k:
            assert (
                rec[6] >= 24 and rec[7] == 2 * rec[6] or rec[6] == 32 and rec[7] >= 64
            )
    for selected, all_variants in [
        ("stopped", ("stopped_all", "random")),
        ("ten", ("ten_all",)),
        ("full", ("full_all",)),
        ("coarse_ten", ("coarse_ten_all",)),
        ("coarse_stopped", ("coarse_stopped_all",)),
    ]:
        ref = cases[selected][-1]
        for arm in all_variants:
            other = cases[arm][-1]
            assert other[4:8] == ref[4:8]
            assert not set(ref[8].split()) - set(
                cases[selected + "_all"][-1][8].split()
            )
    assert cases["full"][-1][7] == 96 and cases["ten"][-1][7] == 74
    for name in ("all", "random"):
        key2 = "stopped_all" if name == "all" else name
        assert set(cases[key2][-1][8].split()) <= set(
            cases["stopped_all"][-1][8].split()
        )
    for job, _ in draws:
        assert len(job[2]) == 16
        assert (
            len(
                sg.texture_game.teaching(
                    sg.textures.locked(simulate.DATA), job[0], job[2], job[3]
                )
            )
            == 2
        )


def test_shards_and_repeated_residuals(monkeypatch):
    keys = list(sg.tasks())
    assert len(set(keys)) == 320
    assert keys == [r for i in range(stock.SHARDS) for r in sg.tasks(i)]
    assert not set(keys) & set(middle.tasks(True))
    key = next(middle.tasks(True))
    monkeypatch.setattr(sg, "tasks", lambda shard=None: [key])
    job, _ = next(sg.trials(simulate.DATA))
    history = {key[1]: (np.ones((80, 3)), np.zeros((80, 3, 13, 3)))}
    assert sg.predictions(job, job[0].test, history) == [1, 24]
    history[key[1]][1][:] = 1.0e3
    assert sg.predictions(job, job[0].test, history) == [1, 0]
    assert sg.predictions(
        (*job[:2], job[2][:12], job[3][:12]), job[0].test, history
    ) == [0, 0]


def outcome_table():
    table, cost = {}, {}
    for name in (*sg.TARGETED, *sg.COARSE):
        n = sg.SUBSET if name in sg.COARSE else sg.N
        values = np.ones((10, n), dtype=int)
        if name in ("random", "stopped_all"):
            values[:, :4] = 0
        table[name] = {
            "drawings": values.copy(),
            "heldout": values.copy(),
            "joint": values.copy(),
            "strict": values.copy(),
            "wrong": 0,
        }
        price = 50 if "stopped" in name or name == "random" else 74
        cost[name] = {"total": price * n * 10, "n": n * 10}
    return table, cost


def test_zero_loss_bound_and_nonzero_monotonicity():
    from . import stream_readout as r

    assert r.loss_bound(0, 320) == pytest.approx(100 * (1 - 0.05 ** (1 / 320)))
    bounds = [r.loss_bound(i, 320) for i in range(321)]
    assert bounds[0] > 0 and bounds[-1] == 100 and np.all(np.diff(bounds) > 0)
    assert r.loss_bound(2, 320) > 2 > r.loss_bound(1, 320)
    with pytest.raises(ValueError):
        r.loss_bound(4, 3)


def test_price_gate_and_ranking_require_each_control(monkeypatch):
    from . import stream_readout as r

    # Shortcut the resampling for this logic test.
    monkeypatch.setattr(
        sg.texture_game,
        "paired",
        lambda d: {"interval_pp": [d.mean() * 100] * 2, "losses": int((d < 0).sum())},
    )
    table, cost = outcome_table()
    report = r.report(table, cost)
    assert report["ranking_passes"] and all(report["ordered_passes"].values())
    cost["ten"]["total"] = 52 * cost["ten"]["n"]
    table["random"]["joint"][:] = 1
    report = r.report(table, cost)
    assert list(report["ordered_passes"].values()) == [True, False, False, False]
    assert not report["ranking_passes"]
    table, cost = outcome_table()
    table["stopped"]["heldout"][2, :6] = 0
    table["stopped"]["joint"][2, :6] = 0
    report = r.report(table, cost)
    assert not report["ranking_passes"] and not any(report["ordered_passes"].values())
    table, cost = outcome_table()
    table["clean"]["heldout"][0, :2] = 0
    assert not r.report(table, cost)["qualified"]
    table, cost = outcome_table()
    table["ten_all"]["wrong"] = 1
    assert not r.report(table, cost)["qualified"]
    table, cost = outcome_table()
    table["coarse_ten_all"]["wrong"] = 1
    report = r.report(table, cost)
    assert report["qualified"] and not report["qualified_including_coarse"]
    assert report["coarse_wrong"] == 1 and report["wrong"] == 0
    cost["stopped"]["total"] = 54 * cost["stopped"]["n"]
    cost["ten_all"]["total"] = 60 * cost["ten_all"]["n"]
    assert r.compare(table, cost, "stopped", "ten_all")["cheaper"]
    cost["stopped"]["total"] += 1
    assert not r.compare(table, cost, "stopped", "ten_all")["cheaper"]


def test_tampered_predictions_rejected_before_training(tmp_path):
    (tmp_path / sg.PLAN).write_text("changed")
    with pytest.raises(ValueError, match="plan"):
        next(sg.panel(source=tmp_path))
