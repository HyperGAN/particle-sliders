"""No new game runs. Test strength, costs, transfer of errors and paired gates."""

import numpy as np
import pytest

from . import amplitude as a
from . import consensus, middle, sample, stock
from . import strength_forecast as sf

pytestmark = pytest.mark.research


def test_only_strength_changes_with_fixed_purchases(monkeypatch):
    key = next(middle.tasks(True))
    monkeypatch.setattr(a, "tasks", lambda shard=None: [key])
    rows = {row[1][3]: row for row in a.trials()}
    assert list(rows) == [*a.TARGETED, *a.COARSE[1:]]
    assert [r[-1] for r in rows.values()] == [0, 96, 96, 96, 64, 74, 74, 96, 96, 74, 74]
    for target, control in (
        ("full_upper", "full_common"),
        ("upper", "middle"),
        ("coarse_upper", "coarse_middle"),
    ):
        t, head, ids, change, cost = rows[target]
        _, base, original, median, prior = rows[control]
        np.testing.assert_array_equal(ids, original)
        assert head[4:] == base[4:] and cost == prior
        ratio = (change * median).sum() / (median**2).sum()
        assert ratio >= 1 - 1e-12
        np.testing.assert_allclose(change, ratio * median)
    t, _, ids, raw, _ = rows["agreement"]
    x, y = stock.training(t, ids, raw)
    np.testing.assert_allclose(
        x @ rows["full_upper"][3], consensus.clean(x, y, a.UPPER), atol=1e-9
    )


def test_new_panel_keys_have_exactly_two_shards_per_cell():
    keys = list(a.tasks())
    assert len(set(keys)) == 320
    assert [key for j in range(stock.SHARDS) for key in a.tasks(j)] == keys
    assert sum(seed % 1000 < a.SUBSET for _, _, seed in keys) == 80


def test_ordered_claims_stop_at_first_miss():
    comparisons = {k: {c: True} for k, c in a.GATES}
    assert all(a.gate(True, comparisons).values())
    assert not any(a.gate(False, comparisons).values())
    comparisons["agreement"]["cost_gate"] = False
    assert list(a.gate(True, comparisons).values()) == [True, False, False]
    comparisons["middle"]["gain_gate"] = False
    assert not any(a.gate(True, comparisons).values())


def test_nearest_keeps_one_per_request_and_breaks_ties_by_price():
    lengths = np.arange(80)[:, None] + np.array([0.0, 0.5, 0.75])
    bank = np.broadcast_to(np.arange(240).reshape(80, 3, 1, 1), (80, 3, 13, 3))
    chosen = sf.nearest(0.625, lengths, bank)
    np.testing.assert_array_equal(chosen[:, 0, 0], [1, *range(3, 24 * 3, 3)])
    with pytest.raises(ValueError):
        sf.nearest(0, lengths[:79], bank)


def test_doubled_half_sample_and_predictions_are_paired():
    rows = [
        [c, e, seed, arm, 16, "receipt", 1, 60, 20 if arm == "upper" else 18]
        for c, e, seed in a.tasks()
        for arm in ("middle", "upper")
    ]
    pred, orders = sf.arrange(rows)
    assert pred.shape == (2, 320, 3)
    np.testing.assert_allclose(pred[0, :, 2] - pred[1, :, 2], 2 / 24)
    weights = np.array([r[-3:] for r in orders]).T
    assert ((weights > 0).sum(1) == 160).all()
    assert (weights[0] == 5).sum() == 40
    assert (weights[0] == 1).sum() == 120
    assert (weights[2].reshape(10, -1).sum(1) == 32).all()
    truth = np.tile([-1, 0, 0, 1], 80)
    d = sample.measure(truth, truth, weights)
    assert d["designs"]["cell_corrected"]["rms_pp"] == 0
    assert d["passes"]
    with pytest.raises(ValueError):
        sf.arrange(rows + rows[:1])


def test_strength_cli_keeps_panels_and_versions_separate(monkeypatch):
    from . import __main__ as cli

    calls = []
    monkeypatch.setattr(
        cli, "run", lambda prices, version: calls.append((prices, version))
    )
    monkeypatch.setattr(cli, "strength", lambda: calls.append("strength"))
    cli.main([])
    cli.main(["--prices", "--release", "0.20.1"])
    cli.main(["--strength"])
    assert calls == [(False, "0.20.0"), (True, "0.20.1"), "strength"]
    with pytest.raises(SystemExit):
        cli.main(["--strength", "--prices"])
    with pytest.raises(SystemExit):
        cli.main(["--strength", "--release", "0.20.0"])


def test_strength_graph_has_one_mark_per_paired_request():
    import xml.etree.ElementTree as ET

    from .strength_chart import chart

    actual = np.tile([[1, 0, 1, 0], [0, 1, 1, 0]], 80)
    tree = ET.fromstring(chart(actual, actual / 2))
    assert len(tree.findall(".//{*}circle")) == 162
    assert len(tree.findall(".//{*}path")) == 162
    with pytest.raises(ValueError):
        chart(actual[:, 1:], actual)


def test_opposite_effects_and_unequal_sampling_remain_visible():
    upper = np.array([int(e == "prismatic") for _, e, _ in a.tasks()])
    actual = np.stack([upper, 1 - upper])
    stats = sf.breakdown(actual, (2 * upper - 1) / 2, upper)
    assert stats["prismatic"]["game"]["wins"] == stats["prismatic"]["sampled"] == 160
    assert stats["cyanotype"]["game"]["losses"] == 160
    assert stats["cyanotype"]["sampled"] == 0
    assert stats["cyanotype"]["prediction_pp"] == -50


def test_strength_readout_refuses_changed_predictions(tmp_path):
    for name in sf.FROZEN:
        (tmp_path / name).write_bytes((sf.simulate.DATA / name).read_bytes())
    assert sf.verified(tmp_path) == sf.FROZEN
    with (tmp_path / sf.FILE).open("ab") as output:
        output.write(b"\n")
    with pytest.raises(ValueError, match="different pre-training"):
        sf.evaluate(tmp_path)
