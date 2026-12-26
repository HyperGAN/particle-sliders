"""Attribution on development examples and simulated binary outcomes."""

import numpy as np
import pytest

from . import consensus, middle, middle_game, stock
from . import factorial as f

pytestmark = pytest.mark.research


def test_equal_costs_identical_teachers_and_no_extra_chosen_fit(monkeypatch):
    key = next(middle.tasks(True))
    monkeypatch.setattr(f.g, "tasks", lambda _: [key])
    included = {r[1][3]: r for r in middle_game.panel()}
    rows = list(f.menu())
    assert len(rows) == 8
    assert len({item[-1] for item in rows}) == 1
    assert len(list(f.panel())) == 6
    for original, median in zip(rows[::2], rows[1::2], strict=True):
        t, h, scenes, coef, cost = original
        _, other, selected, common, paid = median
        assert h[4:] == other[4:] and cost == paid
        np.testing.assert_array_equal(selected, scenes)
        x, y = stock.training(t, scenes, coef)
        np.testing.assert_allclose(
            x @ common, consensus.clean(x, y, consensus.locked()), atol=1e-9
        )
        if other[3].endswith("middle"):
            before = included[other[3]]
            assert before[1] == other
            np.testing.assert_array_equal(before[3], common)


def test_effects_are_oriented_to_the_combined_recipe():
    fail = np.zeros((10, 16), dtype=int)
    success = 1 - fail
    vals = dict(zip(f.ARMS, [fail, success, fail, success], strict=True))
    report, _delta = f.effects(vals, True)
    assert report["target"]["large"] and not report["placement"]["positive"]
    assert report["interaction"]["difference_pp"] == 0
    assert report["target"]["interval_97_5_pp"] == [100, 100]
    assert not f.effects(vals, False)[0]["target"]["positive"]
    vals["random_median"] = fail
    assert f.effects(vals, True)[0]["interaction"]["difference_pp"] == 100


@pytest.mark.parametrize("coarse", [False, True])
def test_failure_if_receipts_or_probabilities_change(coarse):
    costs, plan = {}, {}
    rows = []
    prefix = "coarse_" if coarse else ""
    for c, e, seed in f.g.tasks():
        if coarse and seed % 1000 >= 8:
            continue
        for a in ("clean", *f.ARMS):
            arm = a if a == "clean" else prefix + a
            row = {
                "condition": c,
                "effect": e,
                "seed": seed,
                "arm": arm,
                "teachers": 16,
                "selection_sha256": str(seed),
                "nominal": 1,
                "working": 1,
                "wrong": 0,
                "wrong_1x": 0,
                "scenes": 64,
                "raw_scenes": 64,
                "raw_damage": 0,
                "damage": 0,
            }
            rows.append(row)
            head = tuple(str(row[k]) for k in stock.HEAD)
            costs[c, e, seed, arm] = 74
            plan[head] = (74, 1)
    data = {"fast": rows, "stock": rows}
    result = f.summarize(data, plan, costs, coarse)
    assert result["stock"]["qualified"]
    assert "positive" not in result["fast"]["edges"]["placement"]
    assert ("positive" in result["stock"]["edges"]["target"]) == (not coarse)
    assert result["forecasts"]["target"]["within_five_points"]
    assert result["requests"] == (80 if coarse else 160)
    rows[-1]["wrong_1x"] = 1
    assert not f.summarize(data, plan, costs, coarse)["stock"]["qualified"]
    plan[head] = (74, 0)
    with pytest.raises(ValueError, match="forecast"):
        f.summarize(data, plan, costs, coarse)
    plan[head] = (75, 1)
    with pytest.raises(ValueError, match="purchases"):
        f.summarize(data, plan, costs, coarse)
    plan[head] = (74, 1)
    rows[-1]["selection_sha256"] = "changed"
    with pytest.raises(ValueError, match="purchases"):
        f.summarize(data, plan, costs, coarse)


@pytest.mark.parametrize("shards", [False, True])
def test_combine_reads_controls_from_previous_replays(tmp_path, monkeypatch, shards):
    source = tmp_path / "weights"
    out = tmp_path / "reports"
    folder = out if shards else source
    out.mkdir()
    monkeypatch.setattr(stock, "replay", lambda *_a, **_k: {"stock": [None] * 720})
    inputs = []

    def add_control(data, path, arms, **kw):
        inputs.append(path)

    monkeypatch.setattr(stock, "add_controls", add_control)

    def records(path, header):
        if header == f.g.LEDGER:
            inputs.append(path)
            return [["test", "effect", str(j), "arm", "74"] for j in range(480)]
        return [
            [str(j), "effect", "0", "arm", "16", "id", "74", "0"] for j in range(960)
        ]

    monkeypatch.setattr(f.votes, "records", records)
    monkeypatch.setattr(f, "summarize", lambda *args: {})
    f.evaluate(out, source, shards=shards)
    assert inputs == [
        folder / name
        for name in ("consensus-game.csv", "middle-game.csv", "middle-game-cost.csv")
    ]
