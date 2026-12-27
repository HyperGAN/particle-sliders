"""All paths must agree with the purchase API, including persistent errors."""

from itertools import product

import numpy as np
import pytest

from . import dispute, modes, simulate, votes
from . import dispute_readout as d

pytestmark = pytest.mark.research


def paths():
    return np.array(list(product([0, 1], repeat=9)))


@pytest.mark.parametrize("limit", d.LIMITS)
def test_each_vote_path_buys_exactly_the_prefix_it_needs(limit):
    membership = np.array([0] * 13 + [1] * 3)
    central = np.arange(16)
    order = modes.questions(membership, central)
    seq = paths()
    for path, (winner, n, extra) in zip(seq, d.decisions(seq, limit), strict=True):

        def answer(j, path=path):
            return bool(path[order.index(j)] == membership[j])

        group, answers = modes.choose(membership, central, answer, limit=limit)
        assert [j for j, _ in answers] == order[:n]
        assert group == winner and n <= limit and extra == int(n > 5)
        if limit == 5:
            assert group == int(path[:5].sum() > 2)


@pytest.mark.parametrize("limit", [0, 1, 4, 6, 8, 10, True, 5.0, None])
def test_wrong_budget_fails_before_any_purchase(limit):
    def no_calls(*args):
        raise AssertionError("purchases must be validated first")

    with pytest.raises(ValueError, match="review limit"):
        modes.run(no_calls, no_calls, no_calls, seed=81, limit=limit)


def test_nine_independent_judgments_and_one_persistent_failure():
    aligned = (False,) * 9
    a, b = d.average(aligned, 9, 0.9)
    assert a[0] == pytest.approx(0.00856)
    assert a[1] == pytest.approx(3.3186) and a[2] == 0
    assert b[0] == pytest.approx(0.001894, abs=1e-6)
    assert b[1] > a[1] and b[2] > 0
    np.testing.assert_allclose(d.average(aligned, 1, 0.9), [[0.1, 3, 0], [0.1, 3, 0]])
    np.testing.assert_allclose(d.average(aligned, 3, 0.9)[:, 0], 0.028)
    for readers in d.READERS:
        np.testing.assert_allclose(d.average(aligned, readers, 0.5)[:, 0], 0.5)
        np.testing.assert_allclose(d.average((), readers, 0.9), np.zeros((2, 3)))


def test_perfect_answers_can_disagree_when_one_group_mixes_locations():
    row = {"other_group": "010101010", "correct": "111111111"}
    truth = d.truth_votes(row)
    assert truth == (False, True, False, True, False, True, False, True, False)
    np.testing.assert_allclose(d.average(truth, 9, 1), [[0, 5, 0], [0, 9, 1]])
    np.testing.assert_allclose(d.average(truth, 9, 0), [[1, 5, 0], [1, 9, 1]])
    with pytest.raises(ValueError, match="question"):
        d.truth_votes({**row, "correct": "1111-1111"})


def test_frozen_two_map_trace_and_query_order():
    rows = votes.records(simulate.DATA / dispute.PLAN, dispute.COLUMNS)
    n = 0
    for data in rows:
        row = dict(zip(dispute.COLUMNS, data, strict=True))
        d.check_trace(row)
        assert len(set(row["order"].split())) == 9
        assert len(d.truth_votes(row)) == 9
        n += 1
    assert n == 320
    row["switched"] = str(1 - int(row["switched"]))
    with pytest.raises(ValueError, match="different survey"):
        d.check_trace(row)


def test_cost_intervals_stay_paired_and_a_risk_increase_is_worse():
    choices = np.zeros((320, 2, 3))
    choices[:, 0, 1] = 3
    choices[:, 1] = [0.25, 7, 1]
    outcomes = np.zeros((320, 2, 2))
    outcomes[:40, 0, 0] = 1
    outcomes[40:80, 1, 1] = 1
    scores = d.report(choices, outcomes, compare=True)
    assert scores["joint_change"]["worst_cell_pp"] == -25
    assert scores["wrong_change"]["worst_cell_pp"] == 25
    assert scores["reviews_change"]["interval"] == [4, 4]
    assert scores["beyond_five_change"]["interval_pp"] == [100, 100]


def test_same_stopping_rules_consume_only_the_expected_extra_questions():
    from . import reconsider, reconsider_readout

    rows = [
        dict(zip(reconsider.COLUMNS, row, strict=True))
        for row in votes.records(simulate.DATA / reconsider.PLAN, reconsider.COLUMNS)
    ]
    n = len(rows)
    assert n == 320 and len({r["seed"] for r in rows}) == 320
    for r, (tag, c, e, seed, _) in zip(rows, reconsider.tasks(), strict=True):
        assert [tag, c, e, str(seed)] == [
            r["study"],
            r["condition"],
            r["effect"],
            r["seed"],
        ]
        assert r["extended_votes"].startswith(r["first_votes"])
        d.check_trace(r)
    ok = np.tile([1, 1, 1, 0], (n, 1))
    wrong = np.tile([0, 0, 0, 1], (n, 1))
    result = reconsider_readout.summarize(
        rows, {"clean": ok, "game": ok, "direct": ok}, {"game": wrong, "direct": wrong}
    )
    assert result["clean"] and result["forecast"]["interval_pp"] == [0, 0]
    assert result["switched"] == 2
    assert (result["five_reviews"], result["nine_reviews"], result["full_reviews"]) == (
        1076,
        1219,
        6089,
    )
    assert result["observed"]["game"]["nine"] == [318, 318, 318, 2]


def test_votes_cannot_rescue_an_unlearnable_location():
    n = 320
    rows = [{"other_group": "101010101", "correct": "101010101"}] * n
    scores = np.zeros((n, 2, 2), int)
    scores[:, 1, 0] = 1
    scores[:, 0, 1] = 1
    f = d.policy_test(rows, {"game": scores}, full=n * 19, clean=True)
    assert f["passes"]["game"]
    assert f["estimates"]["9/90"]["game"]["joint_change"]["difference_pp"] > 0
    assert f["estimates"]["1/90"]["game"]["nine"]["wrong"] == pytest.approx(0.1)
    assert not d.policy_test(rows, {"game": scores}, full=n * 19, clean=False)[
        "passes"
    ]["game"]
    assert not d.policy_test(rows, {"game": scores}, full=n * 3, clean=True)["passes"][
        "game"
    ]
    assert not d.policy_test(rows, {"game": scores * 0}, full=n * 19, clean=True)[
        "passes"
    ]["game"]
