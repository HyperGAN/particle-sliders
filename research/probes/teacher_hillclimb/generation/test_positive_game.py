"""The only targets for this game are the prospectively fixed color maps."""

import numpy as np
import pytest

from . import charts, confirm, positive, positive_game, simulate, standards

pytestmark = pytest.mark.research


def test_every_map_gets_exactly_the_same_game_inputs_and_seeds(monkeypatch):
    def forbidden(*args):
        raise AssertionError("test data, goals and matched pairs are unnecessary")

    monkeypatch.setattr(confirm, "table", forbidden)
    monkeypatch.setattr(confirm, "choices", forbidden)
    monkeypatch.setattr(standards, "standards", forbidden)
    source = simulate.DATA
    estimates = positive.verified(source)
    fields = charts.fields()
    assert len(estimates) == 32
    for i, cell in enumerate(confirm.CELLS):
        data = list(positive_game.training(source, i))
        assert [r.target for r, _ in data] == list(positive.ARMS)
        for (case, examples), (original, _, _, w) in zip(
            data, estimates[i * 4 : i * 4 + 4], strict=True
        ):
            assert (case.block, case.effect) == cell and case.target == original.target
            expected = confirm.Case(*cell, "clean", "exact", ())
            assert list(case.attempts()) == list(expected.attempts())[1:]
            if w is None:
                assert not case.complete and examples is None
            else:
                assert case.complete and len(set(case.choices)) == 16
                x, y = examples
                np.testing.assert_array_equal(x, fields)
                np.testing.assert_allclose(y, fields @ w, rtol=0, atol=1e-15)


def test_missing_map_charges_a_trial_but_cannot_train(monkeypatch):
    missing = positive.Case(*confirm.CELLS[0], "positive", "clear", ())
    monkeypatch.setattr(
        positive_game, "estimates", lambda _: [(missing, "fast", None, None)]
    )
    [(trial, examples)] = positive_game.training(None, 0)
    assert not trial.complete and examples is None
    assert len(list(trial.attempts())) == 3


def test_screen_counts_each_of_three_trials_and_counts_changes_both_ways():
    from . import distill_readout as r

    rows = []
    for j in range(8):
        h = {"block": j, "effect": "cyan", "target": "clear"}
        rows.append(dict(**h, arm="positive", visible=int(j < 6)))
        for seed in range(3):
            rows.append(dict(**h, arm="distill", visible=int(j < 6), seed=seed))
    rows[2]["visible"] = 0
    one = r.retained(rows, ("clear",))
    assert one["passes"] and one["losses"] == 1 and one["all_three"] == 5
    rows[3]["visible"] = 0
    two = r.retained(rows, ("clear",))
    assert not two["passes"] and two["all_three"] == 5
    rows[-1]["visible"] = 1
    three = r.retained(rows, ("clear",))
    assert not three["passes"] and three["wins"] == 1 and three["comparisons"] == 24
    with pytest.raises(ValueError, match="unmatched"):
        r.retained(rows[:-1], ("clear",))
    with pytest.raises(ValueError, match="duplicate"):
        r.retained(rows + [rows[-1]], ("clear",))


def test_distilled_grades_and_discount_need_separate_gains():
    from . import distill_readout as r

    def scores(n):
        return {
            "/".join(k): {"visible": v * n, "other": 0}
            for k, v in zip(r.GAMES, [11, 11, 11, 0, 9, 10, 12], strict=True)
        }

    data = {"controls": {}, "styles": {}, "all": {"games": scores(2)}}
    visual = {"styles": {}}
    for e in r.DESIGN.styles:
        data["controls"][e] = {str(a): {"working": a == 1} for a in r.readout.DOSES}
        data["styles"][e] = {"games": scores(1)}
        visual["styles"][e] = {
            k: {"useful": 27 if v["visible"] else 1} for k, v in scores(1).items()
        }
        visual["styles"][e]["identity/zero"] = {"useful": 1}
    d = r.decision(data, visual)
    assert d["passes"] and d["suffix_passes"] and not d["grade_credited"]
    data["styles"]["cyan"]["games"]["distill/all"]["visible"] -= 1
    data["all"]["games"]["distill/all"]["visible"] -= 1
    visual["styles"]["sepia"]["distill/suffix"]["useful"] = 26
    d = r.decision(data, visual)
    assert d["passes"] and not d["suffix_passes"] and d["grade_credited"]
    data["styles"]["cyan"]["games"]["distill/clear"]["other"] = 1
    assert not r.decision(data, visual)["passes"]
    data["styles"]["cyan"]["games"]["distill/clear"]["other"] = 0
    data["styles"]["sepia"]["games"]["common/chart_exact"]["visible"] = 8
    assert not r.decision(data, visual)["passes"]


def test_condition_only_on_paired_availability():
    from . import distill_readout as r

    rows = []
    for i, (new, old) in enumerate([(None, 1), (0, None), (1, 0), (1, 1), (0, 1)]):
        for (arm, t), value in [
            (("distill", "clear"), new),
            (r.positive_game.PAIRED[0], old),
        ]:
            rows.append(
                {
                    "block": i,
                    "seed": 0,
                    "effect": "sepia",
                    "arm": arm,
                    "target": t,
                    "visible": int(bool(value)),
                    "teachers": 0 if value is None else 16,
                }
            )
    result = r.paired_available(rows, "clear", r.positive_game.PAIRED[0])
    assert result["all"]["both_complete"] == 3
    assert result["paired_available"] == {
        "attempts": 4,
        "distill": 2,
        "paired": 3,
        "wins": 1,
        "losses": 2,
    }
    with pytest.raises(ValueError, match="unmatched"):
        r.paired_available(rows[:-1], "clear", r.positive_game.PAIRED[0])


def test_reused_photos_require_identical_image_and_row_receipts(tmp_path):
    from .. import study
    from . import readout

    original = {"source": {"digest": "original"}, "rows": [[1, 2]], "receipts": ["old"]}
    study.dump(tmp_path / "confirm-test.json", original)
    readout.same_photographs(dict(original, receipts=["new"]), tmp_path)
    for key in ("source", "rows"):
        with pytest.raises(ValueError, match="different confirmation"):
            readout.same_photographs(dict(original, **{key: []}), tmp_path)
