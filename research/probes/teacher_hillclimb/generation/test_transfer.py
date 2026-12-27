"""Matched sources, one visual per scene and a separate decision for transfer."""

import numpy as np
import pytest

from . import charts, confirm, donors, simulate, transfer
from . import transfer_readout as audit

pytestmark = pytest.mark.research


def test_first_sixteen_are_the_first_offers_and_the_original_inputs_do_not_move():
    plan = transfer.plan(simulate.DATA)
    original = donors.plan(simulate.DATA)
    assert plan["curves"]["archive"] == original["curves"]["all"]
    assert plan["curves"]["approved"] == original["curves"]["approved"]
    for b in confirm.BLOCKS:
        assert plan["curves"]["first16"][b]["subjects"] == list(confirm.indices(b)[:16])
    pairs = list(transfer.training(simulate.DATA))
    assert len(pairs) == 12
    for j, (case, (x, y)) in enumerate(pairs):
        assert case.target == transfer.EXTRA[j % 3]
        assert case.block == confirm.BLOCKS[j // 3]
        np.testing.assert_array_equal(x, charts.fields())
        if j % 3 < 2:
            np.testing.assert_array_equal(y, pairs[j % 3][1][1])
        assert [s for _, s in case.attempts()] == [
            890010 + 1000 * (j // 3) + i for i in range(3)
        ]


def test_one_collection_per_scene_and_unavailable_fit():
    rows = []
    for j, b in enumerate(confirm.BLOCKS):
        for t in transfer.TARGETS:
            c = charts.Case(b, "cyan", "transfer", t, ())
            if t == "direct":
                rows.append((c, "fast", None, np.ones((4, 3)) * j))
            else:
                for k, s in c.attempts():
                    w = (
                        None
                        if j == 2 and t == "suffix"
                        else np.ones((4, 3)) * (j + s % 10 * 0.1)
                    )
                    rows.append((c, k, s, w))
    weights, available = audit.schedule(rows)
    for t in transfer.TARGETS:
        for i, j in enumerate(np.repeat(np.arange(4), 16)):
            missing = t == "suffix" and j == 2
            assert available[t][i] != missing
            np.testing.assert_array_equal(
                weights[t][i], np.full((4, 3), 0 if missing else j)
            )
    x = np.full((3, 3, 3), 0.1)

    def output(i):
        return dict(audit.check.pairs(x, weights, i))["suffix"][1]

    assert not np.array_equal(output(15), output(16))
    np.testing.assert_array_equal(output(0), output(32))
    with pytest.raises(ValueError, match="bad display schedule"):
        output(64)
    with pytest.raises(ValueError, match="duplicate first fit"):
        audit.schedule([*rows, rows[0]])


def test_all_decision_limits_count():
    controls = {str(a): {"working": a == 1} for a in audit.readout.DOSES}
    numeric = {k: {"other": 0, "working": 6} for k in audit.KINDS}
    visual = {k: {"useful": 45} for k in audit.KINDS}
    numeric["chart_exact"] = {"other": 0, "working": 11}
    numeric["suffix"] = {
        "other": 0,
        "working": 9,
        "by_block": dict(zip(confirm.BLOCKS, [2, 3, 2, 2], strict=True)),
    }
    visual.update(
        identity={"useful": 8},
        chart_exact={"working": True},
        suffix={"working": True, "useful": 52},
    )
    assert audit.decision(numeric, visual, controls)["passes"]
    for case, key, bad in [
        (numeric["chart_exact"], "working", 10),
        (numeric["suffix"], "working", 8),
        (numeric["suffix"]["by_block"], "set4", 1),
        (numeric["suffix"], "other", 1),
        (numeric["archive"], "working", 7),
        (visual["approved"], "useful", 46),
        (visual["identity"], "useful", 9),
        (visual["chart_exact"], "working", False),
        (controls["1.0"], "working", False),
    ]:
        old = case[key]
        case[key] = bad
        assert not audit.decision(numeric, visual, controls)["passes"]
        case[key] = old
