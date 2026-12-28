"""Verify costs, neutral exclusions, lack of lookahead and the fixed savings test."""

from copy import deepcopy

import numpy as np
import pytest

from . import collect, discount, marginal, prints, simulate

pytestmark = pytest.mark.research


def test_full_options_keep_order_while_cancelling_only_known_rejections():
    result = discount.menus(simulate.DATA)
    assert sum(row["full"]["renders"] for row in result.values()) == 546
    assert len(result) == 6
    for label, row in result.items():
        full = row["full"]
        assert len(full["pairs"]) == 16
        permitted = set(map(tuple, full["bought"]))
        assert full["renders"] == len(permitted) + 32
        if label.endswith("silver"):
            continue
        for p in discount.PLANS:
            plan = row[p]
            assert set(map(tuple, plan["bought"])) <= permitted
            assert plan["renders"] == len(plan["bought"]) + 32 <= 74


@pytest.mark.parametrize("plan", ["full", "minimum", "middle"])
def test_acceptance_and_charges_match_live_api_without_access_to_future_scores(plan):
    scenes = list(range(32))
    edits, book, rows, starts = {}, {}, [], []
    rng = np.random.default_rng(345)
    for i in scenes:
        x = rng.uniform(0.1, 0.6, (64, 4))
        start = collect.Neutral(i % 4, 0.1 if i != 4 else 0.5, 0, x, admitted=i != 3)
        starts.append(start)
        products = {}
        for k in prints.DESCRIPTIONS:
            change = rng.normal(0, 0.03, (64, 3))
            valid = i not in (3, 4) and (i % 2 == 0 or k == 5)
            edit = collect.Edit(rng.uniform(0.55, 0.85), 2, 0.93, 0.87, change)
            edits[i, k] = edit if valid else None
            rows.append(
                {
                    "effect": "cyan",
                    "scene": i,
                    "action": k,
                    "off": start.score,
                    "off_grade": 0 if start.admitted else -1,
                    "on": edit.score,
                    "on_grade": edit.grade,
                    "matched": edit.match,
                    "quality": edit.quality,
                    "valid": int(valid),
                }
            )
            products[f"cyan-{k}"] = (x.T @ change).tolist()
        book[str(i)] = {"gram": (x.T @ x).tolist(), "cross": products}
    got = collect.run(
        starts.__getitem__,
        lambda i, k: edits[i, k],
        seed=99,
        plan=plan,
        actions=prints.DESCRIPTIONS,
        max_renders=96 if plan == "full" else 74,
    )
    expected = discount.pick(scenes, "cyan", rows, book, plan)
    assert got.renders == expected["renders"]
    assert got.chosen == tuple(map(tuple, expected["pairs"]))
    assert got.bought == tuple(map(tuple, expected["bought"]))
    for r in rows:
        key = r["scene"], r["action"]
        if key not in got.bought:
            for name in ("on", "on_grade", "quality", "matched", "valid"):
                del r[name]
            del book[str(r["scene"])]["cross"][f"cyan-{r['action']}"]
    assert expected == discount.pick(scenes, "cyan", rows, book, plan)


def test_same_tint_threshold_and_tie_break_in_discount_screen():
    reference = {
        "overall": {"mean": {"passing": 234}},
        "styles": {e: {"mean": {"working": 1}} for e in marginal.TINTS},
    }
    row = {
        "renders": 74,
        "mean": {"passing": 56, "working": True, "wrong": []},
        "mean_neutral": {"working": False},
    }
    cells = {
        f"{b}/{e}": {p: deepcopy(row) for p in discount.PLANS}
        for b, e in marginal.CELLS
    }

    def winner():
        return discount.select(cells, reference)["winner"]

    assert winner() == "minimum"
    cells["first/sepia"]["minimum"]["mean"]["passing"] = 53
    assert winner() == "middle"
    cells["second/cyan"]["middle"]["mean"]["wrong"] = ["sepia"]
    assert winner() is None
    cells["second/cyan"]["middle"]["mean"]["wrong"] = []
    for b in prints.BLOCKS:
        cells[f"{b}/sepia"]["middle"]["mean_neutral"]["working"] = True
    assert winner() is None
