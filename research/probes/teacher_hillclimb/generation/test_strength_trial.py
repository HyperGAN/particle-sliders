import numpy as np
import pytest

from . import recovery, simulate, stock
from . import strength_trial as trial

pytestmark = pytest.mark.research


def test_fresh_draws_mirrored_across_training_strengths():
    rows = list(trial.tasks())
    assert len({s for _, _, s in rows}) == len(rows) == 320
    assert {s for _, _, s in rows}.isdisjoint(s for *_, s in recovery.tasks())
    assert rows == [row for i in range(stock.SHARDS) for row in trial.tasks(i)]
    assert all(len(list(trial.tasks(i))) == 16 for i in range(stock.SHARDS))
    for row in (rows[0], rows[-1]):
        _, estimates = trial.options(simulate.DATA, *row)
        assert tuple(estimates) == trial.ARMS
        for k in ("paid", "full"):
            a, b = estimates[k], estimates[k + "95"]
            assert a.record()[:-1] == b.record()[:-1]
            assert len(a.selected) == 16 and len(a.direction) == 6
            assert a.record()[-1] != b.record()[-1]
            np.testing.assert_array_equal(b.weight, a.weight * 0.95)


def test_frozen_plan_must_match_all_forecasts(tmp_path):
    import csv

    from .. import archive
    from . import recovery_game as game

    path = tmp_path / "plan.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label"])
        w.writerows([[str(i)] for i in range(stock.SHARDS)])
    digest = archive.digest(path.read_bytes())

    def check(val):
        return list(
            game.compare_plan(
                path, digest, ["label"], 1, 2, iter([(None, [val], None)])
            )
        )

    assert check("2") == [(None, {"label": "2"}, None)]
    with pytest.raises(ValueError, match="prediction"):
        check("0")
    path.write_bytes(path.read_bytes() + b"extra\n")
    with pytest.raises(ValueError, match="different recovery plan"):
        check("2")


def test_short_cyanotype_is_a_failure_at_both_strengths_and_both_prices():
    bank, entries = trial.options(simulate.DATA, "scarce", "cyanotype", 1271020)
    for arm in ("paid", "paid95", "full", "full95"):
        item = entries[arm]
        assert item.weight is None and len(item.selected) == 15
        assert recovery.score((bank, bank), "cyanotype", item.weight) == [0, 0, 0, 0]
    assert len(entries["full"].paid) == 64 and entries["full"].starts == 32
    assert entries["clean"].weight is not None


def example():
    data = {a: np.tile([1, 1, 1, 0], (10, 32, 1)) for a in trial.ARMS}
    log = {}
    for a in trial.ARMS:
        item = {
            "teachers": 16,
            "renders": 50 if a.startswith("paid") else 96,
            "votes": "",
            "targeted_pairs": 16,
            "direct": 1,
            "pilot": 2,
            "length": 2,
        }
        log[a] = [item.copy() for _ in range(320)]
    return data, log


def test_stronger_full_price_can_overturn_a_saving():
    y, ledger = example()
    y["full"][:, :6, :3] = 0
    y["paid"][:, :2, :3] = 0
    s = trial.summarize(y, ledger)
    assert s["common_reduction"] and s["gained_stopped"] and s["gained_full"]
    assert s["saving"] == {"paid": False, "paid95": True}
    assert s["contrasts"]["paid/full"]["preserved"]
    assert len(s["contrasts"]) == 6
    assert not s["forecasts"]["length"]["errors"]["full95/full"]["within_five_points"]
    for row, actual in zip(ledger["full"], y["full"][..., 2].ravel(), strict=True):
        row["length"] = 2 * actual
    s = trial.summarize(y, ledger)
    assert s["forecasts"]["length"]["errors"]["full95/full"]["within_five_points"]
    assert s["forecasts"]["length"]["errors"]["full95/full"]["forecast_pp"] == 18.75


def test_wrong_or_isolated_losses_and_failed_control_prevent_adoption():
    y, ledger = example()
    y["full"][:, :6, :3] = 0
    assert trial.summarize(y, ledger)["common_reduction"]
    y["paid95"][0, :2, :3] = 0
    s = trial.summarize(y, ledger)
    assert s["gained_full"] and not s["preserved_stopped"] and not s["common_reduction"]
    y["paid95"][0, :2, :3] = 1
    y["paid"][0, 0, 3] = 1
    s = trial.summarize(y, ledger)
    assert (
        not s["controls"]
        and not s["common_reduction"]
        and not any(s["saving"].values())
    )
    y["paid"][0, 0, 3] = 0
    y["clean"][2, :2, :3] = 0
    assert not trial.summarize(y, ledger)["controls"]
    y["clean"][2, 1, :3] = 1
    assert trial.summarize(y, ledger)["controls"]


def test_scaled_fit_must_reproduce_decisions_not_only_the_average_gain():
    from . import scale_check

    y = np.tile([1, 1, 1, 0], (10, 32, 1))
    y[:, 16:, :3] = 0
    opposite = y[:, ::-1].copy()
    assert scale_check.agreement(y, opposite, opposite)["usable"]
    assert not scale_check.agreement(y, opposite, y)["usable"]
    close = y.copy()
    close[0, :4, 3] = 1
    audit = scale_check.agreement(y, y, close)
    assert audit["agreements"]["joint"] == 320
    assert audit["all_four"] == 316 and not audit["usable"]


def test_same_training_targets_and_close_inputs_do_not_imply_identical_exports():
    from . import scale_check

    rows = iter(trial.checked(simulate.DATA, 0))
    next(rows)
    full, less = next(rows)[0], next(rows)[0]
    _, same_y, dx, dy, ds = scale_check.checks(full, less)
    assert same_y and dy == 0 and dx < 1e-6 and ds < 1e-12
    with pytest.raises(ValueError, match="incompatible strength"):
        scale_check.checks(full, full)
    y = np.ones((13, 3))
    r = scale_check.describe([(["0", "1", dx, dy, ds], y, y * 0.5)])
    assert r["same_exports"] == 0 and r["relative_errors"] == [1, 1, 1]
