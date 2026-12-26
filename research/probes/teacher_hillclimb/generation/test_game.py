"""Require paired trials, intact controls and no post-fit selection of requests."""

import numpy as np
import pytest

from .. import pixels
from . import stock

pytestmark = pytest.mark.research


def observations():
    rows = []
    for c, e, k in stock.tasks():
        for arm in (*stock.ARMS, *stock.ORDINARY[2:], *stock.COARSE[1:]):
            ok = int(arm not in ("balanced", "breadth") or k % 1000 > 2)
            rows.append(
                {
                    "condition": c,
                    "effect": e,
                    "seed": k,
                    "arm": arm,
                    "teachers": 15 if arm == "balanced" and k % 1000 == 0 else 16,
                    "selection_sha256": "sample",
                    "working": ok,
                    "nominal": ok,
                    "raw_scenes": 64 * ok,
                    "scenes": 64 * ok,
                    "wrong": 0,
                    "damage": 0,
                    "raw_damage": 0,
                }
            )
    return rows


def test_combined_does_not_sum_intermediate_gains():
    rows = observations()
    assert len(list(stock.tasks())) == 240
    assert list(stock.tasks()) == [
        trial for i in range(stock.SHARDS) for trial in stock.tasks(i)
    ]
    assert not stock.report(rows)["gate"]
    result = stock.report(rows, stock.ORDINARY)
    assert result["gate"] and result["qualified"]
    delta = stock.contrast(rows)
    assert delta["raw"]["wins"] == 30
    assert delta["raw"]["losses"] == 0
    assert delta["raw_by_completion"]["both_filled"]["wins"] == 20
    assert delta["raw_by_completion"]["other"]["wins"] == 10
    assert result["agreement_against"]["ablation"]["raw"]["wins"] == 0
    with pytest.raises(ValueError, match="release trial"):
        stock.report(rows[1:])
    with pytest.raises(ValueError, match="release trial"):
        stock.report(rows + rows[:1])
    with pytest.raises(ValueError, match="incomplete"):
        stock.report([rows[0], dict(rows[1], nominal=1), *rows[2:]])
    rows[0]["wrong"] = 1
    assert not stock.report(rows, stock.ORDINARY)["gate"]
    rows[0]["wrong"] = 0
    for r in rows:
        if r["arm"] == "clean" and r["seed"] % 1000 < 2:
            r["nominal"] = 0
    assert not stock.report(rows, stock.ORDINARY)["qualified"]


def test_proxy_keeps_disagreements_and_matches_hashes():
    data = observations()
    fast = [r.copy() for r in data]
    fast[1]["nominal"] = 1
    fast[0]["nominal"] = 0
    pair = {"fast": fast, "stock": data}
    result = stock.fidelity(pair)
    assert result["clean"]["stock_only"] == result["balanced"]["fast_only"] == 1
    fast[1]["selection_sha256"] = "other"
    with pytest.raises(ValueError, match="unpaired"):
        stock.fidelity(pair)


def test_supplement_uses_its_own_paid_pool_and_identical_clean_task():
    for i in (0, 1):
        left = next(stock.panel(i))
        seq = iter(stock.panel(i, supplement=True))
        group = [next(seq) for _ in range(6 if i == 0 else 3)]
        _, head, _, _ = left
        assert head[3] == "clean"
        assert tuple(r[1][3] for r in group) == stock.ORDINARY[2:] + (
            stock.COARSE[1:] if i == 0 else ()
        )
        for task, other, scenes, coef in group:
            assert other[:3] == head[:3]
            np.testing.assert_array_equal(task.test, left[0].test)
            assert np.isfinite(coef).all() and len(scenes) == other[4]
        t, _, scenes, coef = left
        xx, yy = stock.training(t, scenes, coef)
        np.testing.assert_allclose(xx @ pixels.filters(t.effect)[0], yy)
        assert stock.metrics(t, pixels.filters(t.effect)[0]) == (
            1,
            64,
            1.0,
            1,
            0,
            0,
            64,
            0,
        )
        assert stock.metrics(t, None) == (0,) * 8


def test_savings_screen_is_a_noninferiority_test():
    from . import economize

    rows = observations()
    ledger = []
    for c, e, k in stock.tasks():
        ledger.append([c, e, k, "trim", 86])
    rows.extend([dict(r, arm="trim") for r in rows if r["arm"] == "agreement"])
    assert economize.report(rows, "trim", ledger)["gate"]
    assert not economize.report(rows, "trim", [[*r[:4], 87] for r in ledger])["gate"]
    with pytest.raises(ValueError, match="costs"):
        economize.report(rows, "trim", ledger[:-1])
    for r in rows:
        if r["arm"] == "trim" and r["seed"] % 1000 < 1:
            r["nominal"] = 0
    assert not economize.report(rows, "trim", ledger)["gate"]


def test_supplement_uses_confirmed_rules_and_matches_synthetic_replay(monkeypatch):
    from .. import study
    from . import agreement, economize, flex, simulate, trim

    monkeypatch.setattr(
        stock,
        "tasks",
        lambda shard: [("weak", "prismatic", 91), ("null", "cyanotype", 92)],
    )
    expected = tuple(economize.plans())
    log = []
    gen = economize.panel(0, ledger=log)
    for _ in range(2):
        rows = [next(gen) for _ in expected]
        t = rows[0][0]
        results = flex.trial(
            t,
            "targeted",
            study.locked()[1],
            agreement.ranks()[1],
            trim.locked(),
            flex.locked(),
        )
        for (task, head, scenes, coef), entry in zip(
            rows, log[-len(rows) :], strict=True
        ):
            key = "fixed_cut" if head[3] == "trim" else "skip"
            chosen = next(x for x in results if x[0] == key)
            assert entry[:4] == head[:4] and entry[-1] == chosen[1]
            assert simulate.evaluate(task, scenes, coef) == chosen[2:]


def test_quick_replay_detects_changed_teachers_and_skipped_trials(capsys):
    from . import __main__ as quick
    from .simulate import DATA

    rows = stock.read_exports(DATA, False)
    sample = next(stock.panel())
    with pytest.raises(ValueError, match="mismatched selection"):
        list(stock.fitted([rows[1]], [sample]))
    with pytest.raises(ValueError):
        list(stock.fitted([rows[0]], []))

    task, _, complete = next(stock.fitted(rows[:1], [sample]))
    plans = {"a": "First", "b": "Last"}
    trials = []
    keys = []
    for j, (condition, effect) in enumerate(stock.CELLS):
        key = condition, effect, j
        keys.append(key)
        # Use the same measured field within each pair. Short collections count.
        trials.append((task, [*key, "a"], {"stock": None, "fast": None}))
        trials.append((task, [*key, "b"], complete))
    scores, change = quick.compare(trials, keys, plans)
    # Reusing the prismatic fit for cyanotype must fail on that half.
    assert change["stock"]["wins"] == change["fast"]["wins"] == len(keys) // 2
    assert change["stock_minus_fast"]["difference_pp"] == 0
    quick.show(scores, change, plans)
    console = capsys.readouterr().out
    assert "10 requests" in console and "+50.00" in console
    with pytest.raises(ValueError, match="missing or reordered"):
        quick.compare(trials[:-1], keys, plans)
