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


def test_weights_to_balanced_ballots_and_back(tmp_path, monkeypatch):
    import csv

    from .. import archive, study
    from . import ballot, color, donor_check, standards, votes

    goals = standards.standards(simulate.DATA)
    goal = goals["cyan"]
    zeros = np.zeros_like(goal)

    def trials(_):
        for b in confirm.BLOCKS:
            for arm, name, w in [
                ("common", "chart_exact", goal),
                ("distill", "suffix", goal),
                ("distill", "neutral", zeros),
            ]:
                c = charts.Case(b, "cyan", arm, name, ())
                for k, s in c.attempts():
                    yield c, k, s, w
            c = charts.Case(b, "cyan", "positive", "suffix", ())
            yield c, "fast", None, goal if b != "set2" else None

    def controls(_):
        for c, _ in transfer.design(simulate.DATA):
            for k, s in c.attempts():
                yield c, k, s, zeros

    tile = np.random.default_rng(147).uniform(0, 1, (64, 64, 3))
    full = color.full_gram
    monkeypatch.setattr(color, "full_gram", lambda x: 64 * full(x))
    monkeypatch.setattr(transfer.positive_game, "table", trials)
    monkeypatch.setattr(transfer, "controls", lambda s: list(controls(s)))
    monkeypatch.setattr(donor_check, "inputs", lambda *a: iter([tile] * 64))
    monkeypatch.setattr(standards, "standards", lambda s: goals)
    monkeypatch.setattr(audit, "files", lambda s: {"test": "synthetic"})
    audit.measure(tmp_path, tmp_path, None)
    measured = archive.read(tmp_path / audit.NAME)
    study.dump(tmp_path / audit.check.MEASURE, measured)
    with (tmp_path / "transfer-votes.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(votes.HEAD)
        for key, (off, on) in ballot.material(tmp_path, None, "transfer-votes"):
            for reader in votes.READERS:
                writer.writerow(
                    [*key, reader, 0, 2 * int(not np.array_equal(off, on)), 1, 1]
                )
    study.dump(
        tmp_path / "transfer-votes.json",
        donor_check.receipt(tmp_path, tmp_path, "transfer-votes"),
    )
    out = audit.evaluate(tmp_path)
    assert out["decision"]["passes"]
    assert out["visual"]["distinct_pairs"] == 128
    direct = out["visual"]["counts"]["direct"]
    assert direct["by_block"] == [16, 0, 16, 16]
    assert direct["missing"] == 16 and direct["suffix_wins"] == 16
    assert out["fits"]["direct"]["working"] == 3
    measured["panel"]["rows"][0]["scene"] = 19
    study.dump(tmp_path / audit.check.MEASURE, measured)
    with pytest.raises(ValueError, match="different archive test"):
        audit.evaluate(tmp_path)
