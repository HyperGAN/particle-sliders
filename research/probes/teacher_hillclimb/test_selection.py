"""Spending, selective review and preservation under changing evidence."""

from dataclasses import replace as changed

import numpy as np
import pytest

from . import active, economy, paired, replace, transfer
from .policy import CASE, Pool, Rule

pytestmark = pytest.mark.research


def test_frame_cycle_and_early_stop_only_consider_paid_images():
    frame = np.array([0, 0, 1, 1, 0, 2])
    assert active.schedule(frame, True).tolist() == [0, 2, 5, 1, 3, 4]
    strong = np.full((6, 3), 0.9)
    pool = Pool(frame, np.zeros(6), strong, strong, strong, np.ones((6, 3), bool))
    order = np.tile([2, 1, 0], (6, 1))
    stop = active.Plan(stop=0.5, balance=True)
    ids, costs = active.collect(pool, order, CASE, stop, budget=5)
    assert ids == [2, 8] and costs == (5, 3, 0)
    # The last neutral costs a render. Unseen positives cannot affect ranking.
    modified = np.ones_like(strong)
    modified[[0, 2], 2] = 0.9
    other = changed(pool, on=modified, matched=modified, quality=modified)
    assert active.collect(other, order, CASE, stop, budget=5) == (ids, costs)
    reject = np.array([True, False, False, False, False, False])
    assert active.collect(pool, order, CASE, stop, budget=5, rejected=reject) == (
        [8, 17],
        (5, 3, 0),
    )


def test_review_stopping_and_invalid_candidates():
    a = np.ones((3, 3))
    valid = np.ones_like(a, bool)
    valid[0, 0] = False
    p = Pool(np.arange(3), np.zeros(3), a, a, a, valid)
    grades = a.copy()
    grades[0, 1] = 0.5
    order = np.tile(np.arange(3), (3, 1))
    ids, cost = active.collect(
        p,
        order,
        Rule(review=1),
        active.Plan(stop=0.50, require_check=1.0),
        review=grades,
        budget=6,
    )
    # Two neutrals, four positives, only three passing the hard gates.
    assert ids == [2, 3] and cost == (6, 2, 5)


def test_conservative_rule_uses_unknowns_as_non_passes():
    original, revised = paired.arms()
    measured = paired.load(original | revised)
    assert sum(t[i]["unknown"] for t in measured.values() for i in t) > 0
    assert all(
        not e["useful"] for t in measured.values() for e in t.values() if e["unknown"]
    )
    assert replace.protect([], [0, 1]) == [0, 1]
    # A partial positive over absent OFF is not a clear grade.
    assert not transfer.clear({("v", 1, 1): 1, ("v", 1, 0): 0}, ("v", 1, 1))


def test_short_circuit_is_equivalent_including_unreadables_and_ties():
    rng = np.random.default_rng(51504)
    for _ in range(200):
        rows, grades = [], {}
        for i in range(22):
            grades["x", i, 0] = rng.integers(-1, 3)
            for j in range(1, 4):
                grades["x", i, j] = rng.integers(-1, 3)
                rows.append(
                    {
                        "scene": i,
                        "vibe": "x",
                        "option": j,
                        "boss": rng.integers(0, 3),
                        "kept": int(i < 16 and j == 1),
                    }
                )
        rng.shuffle(rows)
        assert economy.lazy(rows, grades.__getitem__) == replace.repair(rows, grades)
    with pytest.raises(ValueError, match="incumbent"):
        economy.lazy([], grades.__getitem__)


def test_paired_votes_must_be_joint():
    item = ("x", 1, 1)
    labels = {
        reader: {
            item: {
                "useful": False,
                "effect": reader != "d",
                "match": reader != "e",
                "intact": reader != "f",
                "unknown": False,
            }
        }
        for reader in paired.READERS
    }
    result = paired.assess(labels, {item}, {item})["majority"]
    assert result["useful"]["original"] == 0
    assert all(result[k]["original"] == 1 for k in ("effect", "match", "intact"))


def test_disallow_duplicated_or_unreported_pairs(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("vibe,scene,option,reader,off,on,match,intact\nx,1,1,d,0,2,1,1\n")
    with pytest.raises(ValueError, match="missing"):
        paired.load({("x", 1, 1)}, path)
    with path.open("a") as f:
        f.write("x,1,1,d,1,1,1,1\n")
    with pytest.raises(ValueError, match="duplicate"):
        paired.load({("x", 1, 1)}, path)
