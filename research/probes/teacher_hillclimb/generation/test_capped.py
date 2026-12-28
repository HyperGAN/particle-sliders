"""The 24-render comparison uses earlier captions and fresh noise in every draw."""

import numpy as np
import pytest

from . import capped, render, sepia

pytestmark = pytest.mark.research


def test_balanced_subjects_with_independent_noise():
    rows = np.array(render.capped_sources()).reshape(48, 6, 4)
    assert np.all(rows % 4 == np.arange(4))
    assert all(len(set(group.flat)) == 24 for group in rows)
    assert len(set(rows.flat)) < rows.size
    jobs = list(render.requests("capped", ("sepia",)))
    assert len(jobs) == 48 * 24
    for j, (i, e, k) in enumerate(jobs):
        assert render.seed(i) == 2420000 + j
        assert render.side(i) == 384
        old = render.FOLDS["sepia"][rows.flat[j]]
        assert render.prompt(i, e, k) == render.prompt(old, e, k)
        assert render.seed(i) != render.seed(old)
    with pytest.raises(ValueError):
        list(render.requests("capped", ("cyan",)))


def test_prices_and_no_observations_from_next_collection():
    offers = sepia.inputs(sepia.simulate.DATA)
    donors = (
        offers[:24] + [[None, None, None, {"grade": 0, "bands": [None, None]}]] * 24
    )
    plan = sepia.purchases(
        sepia.simulate.DATA,
        donors,
        capped.CELLS[:2],
        capped.METHODS,
        24,
        capped.FIRST,
        "test",
    )
    a, b = plan["rows"][:3], plan["rows"][3:]
    for rows in (a, b):
        assert [v["renders"] for v in rows] == [0, 24, 24]
        assert len({v["seed"] for v in rows}) == 1
    assert a[0]["seed"] != b[0]["seed"]
    assert all(r["weight"] is not None for r in a)
    assert all(r["weight"] is None and not r["forecast"] for r in b[1:])
    with pytest.raises(ValueError):
        sepia.purchases(
            sepia.simulate.DATA,
            donors,
            capped.CELLS[:2],
            ["median"],
            24,
            capped.FIRST,
            "x",
        )


def test_require_five_net_full_controls_and_forecast_precision():
    counts = {
        a: {"stock": {"wrong": 0, "joint": 48}} for a in ("exact", *capped.METHODS)
    }
    old = np.arange(48) < 31
    new = np.arange(48) < 36
    table = {
        capped.METHODS[0]: {"stock": old, "fast": old.copy()},
        capped.METHODS[1]: {"stock": new, "fast": new.copy()},
    }
    first = capped.compare(table, counts, True, "stock")
    assert (
        first["qualified"]
        and first["one_sided"] == 1 / 32
        and first["screen"]["matched"]
    )
    counts["exact"]["stock"]["joint"] = 47
    table[capped.METHODS[1]]["fast"][:4] = False
    second = capped.compare(table, counts, True, "stock")
    assert not second["qualified"] and not second["screen"]["matched"]
    counts["exact"]["stock"]["joint"] = 48
    old[31] = True
    assert not capped.compare(table, counts, True, "stock")["qualified"]
