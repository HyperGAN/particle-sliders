"""An OFF costs one unit and an attempted ON costs one, even when a gate fails."""

import csv

import numpy as np
import pytest

from .. import study
from ..archive import read
from . import breadth as b
from . import simulate as s

pytestmark = pytest.mark.research


def test_same_cost_for_every_feasible_plan():
    t = s.draw("cyanotype", "reversal", 2221, n=b.STREAM)
    rule = study.locked()[1]
    plans = list(b.candidates(b.Plan()))
    assert {p.starts for p in plans} == set(range(20, 49, 4))
    for plan in plans:
        ids, seen = b.collect(t.menu, plan, rule, t.seed)
        assert seen.shape == (plan.starts, 6)
        assert plan.starts + int(seen.sum()) == 96
        assert seen.sum(axis=1).min() >= plan.start
        assert seen.sum(axis=1).max() <= plan.cap
        assert seen.ravel()[ids].all() and len(set(ids // 6)) == len(ids)
    for bad in (b.Plan(starts=48, start=2), b.Plan(starts=12), b.Plan(starts=52)):
        with pytest.raises(ValueError):
            b.collect(t.menu, bad, rule, t.seed)


def test_two_edits_are_the_first_two_from_the_same_balanced_order():
    t = s.draw("prismatic", "null", 777, n=b.STREAM)
    rule = study.locked()[1]
    ids, seen = b.collect(t.menu, b.locked(), rule, t.seed)
    assert len(seen) == 32 and (seen.sum(1) == 2).all()
    np.testing.assert_array_equal(
        ids, b.collect(t.menu, b.locked(), rule, t.seed, placebo=True)[0]
    )
    triple = b.menu.schedule(24, t.seed)[0]
    assert (seen[np.arange(24)[:, None], triple].sum(axis=1) == 2).all()


def test_full_breadth_summary():
    with (s.DATA / "breadth-test.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert b.summarize(rows) == read(s.DATA / "breadth-test.json")
    for i in range(0, len(rows), s.N * len(b.ARMS)):
        item = rows[i]
        t = s.draw(item["effect"], item["condition"], int(item["seed"]), n=b.STREAM)
        plans = b.selections(t, study.locked()[1], b.locked(), b.retry.locked())
        for row in rows[i : i + len(b.ARMS)]:
            assert tuple(int(row[k]) for k in s.METRICS) == s.evaluate(
                t, *s.teachers(t, plans[row["arm"]])
            )
