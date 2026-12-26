"""Exercise the new game protocol with development and deliberately fake outcomes."""

from copy import deepcopy

import numpy as np
import pytest

from .. import pixels
from . import consensus, stock
from . import consensus_game as g

pytestmark = pytest.mark.research


def test_panel_uses_fresh_seeds_and_complete_shards():
    trials = list(g.tasks())
    assert len(set(trials)) == 160
    assert trials == [t for shard in range(stock.SHARDS) for t in g.tasks(shard)]
    for known in (stock.tasks(), consensus.tasks(True), consensus.tasks(False)):
        assert {t[2] for t in trials}.isdisjoint(t[2] for t in known)


def test_full_pixels_get_only_the_same_sixteen_pairs(monkeypatch):
    # Use a development seed. Original neutral maps and purchase order must match.
    monkeypatch.setattr(g, "tasks", lambda _: [next(consensus.tasks(True))])
    part = list(g.panel())
    assert len(part) == 9
    raw = {}
    for t, head, scenes, coef in part:
        arm = head[3]
        prefix = "coarse_" if arm.startswith("coarse_") else ""
        if arm == prefix + "minimum":
            raw[prefix] = stock.training(t, scenes, coef), head[4:]
        if arm in ("pooled", "common", "coarse_common"):
            (x, y), receipt = raw[prefix]
            xx, yy = stock.training(t, scenes, coef)
            assert receipt == head[4:]
            np.testing.assert_array_equal(xx, x)
            if arm == "pooled":
                w = np.linalg.solve(
                    (x.transpose(0, 2, 1) @ x).sum(0) + 0.001 * np.eye(13),
                    (x.transpose(0, 2, 1) @ y).sum(0),
                )
                np.testing.assert_allclose(yy, x @ w, atol=1e-9)
            else:
                np.testing.assert_allclose(
                    yy, consensus.clean(x, y, consensus.locked()), atol=1e-9
                )
            assert t.effect in pixels.EFFECTS


def mock():
    rows, ledger = [], []
    for c, e, seed in g.tasks():
        arms = list(g.ORDINARY)
        if seed % 1000 < 8:
            arms.extend(g.COARSE[1:])
        for a in arms:
            wins = int("minimum" not in a and a != "pooled")
            rows.append(
                {
                    "arm": a,
                    "condition": c,
                    "effect": e,
                    "seed": seed,
                    "teachers": 16,
                    "nominal": wins,
                    "working": wins,
                    "wrong": 0,
                    "scenes": 64 * wins,
                    "raw_scenes": 64 * wins,
                    "raw_damage": 0,
                    "damage": 0,
                    "selection_sha256": str(seed),
                }
            )
            fee = (
                0
                if a == "clean"
                else 96
                if a in ("balanced", "agreement", "coarse_agreement")
                else 65
            )
            ledger.append([c, e, seed, a, fee, wins, 64 * wins])
    return {"stock": rows, "fast": deepcopy(rows)}, ledger


@pytest.mark.parametrize("coarse", [False, True])
def test_compare_direct_pooled_and_full_cost_separately(coarse):
    data, ledger = mock()
    assert len(ledger) == 1200
    report = g.summarize(data, ledger, coarse=coarse)
    assert report["stock"]["passes_cost_comparison"]
    assert report["stock"]["improves_direct_targets"]
    assert (
        ("beats_pooled" not in report["stock"])
        if coarse
        else report["stock"]["beats_pooled"]
    )
    arm = "coarse_common" if coarse else "common"
    assert report["filter_only"][arm]["raw"] == (80 if coarse else 160)
    assert all(x["within_five_points"] for x in report["forecast"].values())
    data["stock"][0]["wrong"] = 1
    result = g.summarize(data, ledger, coarse=coarse)["stock"]
    assert (
        not result["passes_cost_comparison"] and not result["improves_direct_targets"]
    )
    next(r for r in data["fast"] if r["arm"] == arm)["selection_sha256"] = "different"
    with pytest.raises(ValueError, match="selections"):
        g.summarize(data, ledger, coarse=coarse)


def test_rejects_missing_draw_or_inconsistent_budget():
    data, ledger = mock()
    with pytest.raises(ValueError, match="cost"):
        g.summarize(data, ledger[1:], coarse=False)
    next(r for r in ledger if r[3] == "pooled")[4] += 1
    with pytest.raises(ValueError, match="charges"):
        g.summarize(data, ledger, coarse=False)
