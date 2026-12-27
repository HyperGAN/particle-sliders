"""Behavior of the dependency-free image teacher reviewer."""

from dataclasses import replace
from itertools import product

import pytest
from particle_sliders_vibe import digest, read_json, write_json
from particle_sliders_vibe.teacher_review import Pair, review_pairs


def pair(row, scene, effect, kept=False):
    return Pair(row, 0, scene, effect, kept, {"seed": row, "positive": f"p{row}"})


def test_late_candidates_cannot_displace_a_suitable_first_choice(tmp_path):
    rows = [
        pair(0, "a", 0.6, True),
        pair(1, "b", 0.7, True),
        pair(2, "c", 0.7, True),
        pair(3, "a", 0.94),
        pair(4, "b", 0.8),
        pair(5, "d", 0.8),
        pair(6, "a", 0.5),
    ]
    # Compare every binary review with exhaustive ranking. A higher scoring
    # edit with a positive answer still cannot evict an approved incumbent.
    for n, scores in enumerate(product((0, 1), repeat=len(rows))):
        asked = []

        def judge(p, state, questions, scores=scores, asked=asked):
            assert list(questions) == ["useful"]
            assert "mist" in state
            assert p.key not in asked
            asked.append(p.key)
            return scores[p.row]

        ranked = sorted(
            rows, key=lambda p: (scores[p.row], p.kept, p.effect), reverse=True
        )
        best = {}
        for p in ranked:
            best.setdefault(p.scene, p)
        winners = list(best.values())[:3]
        new = iter(p for p in winners if not p.kept)
        expected = [p if p in winners else next(new) for p in rows[:3]]
        chosen = review_pairs(tmp_path / str(n), vibe="mist", pairs=rows, judge=judge)
        assert chosen == expected


@pytest.mark.parametrize(
    "incumbent,challenger,replaced",
    [
        (0.25, 0.75, True),
        (0.25001, 1, False),
        (0, 0.74999, False),
        (0.5, 0.5, False),
    ],
)
def test_reviews_require_two_decisive_answers(
    tmp_path, incumbent, challenger, replaced
):
    rows = [pair(0, "a", 0.9, True), pair(1, "b", 0.45)]
    result = review_pairs(
        tmp_path,
        vibe="ink",
        pairs=rows,
        judge=lambda p, *_: incumbent if p.kept else challenger,
    )
    assert result == [rows[int(replaced)]]


def test_recovery_does_not_revisit_a_successful_question_or_change_the_pool(tmp_path):
    rows = [pair(0, "portrait", 0.9, True), pair(1, "portrait", 0.8)]
    answers = iter([0.95, None, 0.05])
    calls = []

    def judge(p, *_):
        calls.append(p.key)
        return next(answers)

    def review(callback, candidates=rows):
        return review_pairs(tmp_path, vibe="ink", pairs=candidates, judge=callback)

    with pytest.raises(RuntimeError, match="unmeasured"):
        review(judge)
    with pytest.raises(ValueError, match="Missing completed"):
        review(None)
    for change in (
        list(reversed(rows)),
        [rows[0], replace(rows[1], teacher={"seed": 9})],
    ):
        with pytest.raises(ValueError, match="inputs changed"):
            review(judge, change)
    assert review(judge) == review(None) == review(judge) == [rows[1]]
    assert calls == [(1, 0), (0, 0), (0, 0)]
    path = tmp_path / "teacher-review.json"
    saved = read_json(path)
    saved["selected"] = [[0, 0]]
    write_json(path, saved)
    with pytest.raises(ValueError, match="receipt"):
        review(judge)
    saved.pop("sha256")
    write_json(path, {**saved, "sha256": digest(saved)})
    with pytest.raises(ValueError, match="decisions changed"):
        review(judge)


def test_no_questions_without_competition(tmp_path):
    rows = [pair(0, "a", 0.6, True)]
    assert (
        review_pairs(tmp_path, vibe="ink", pairs=rows, judge=lambda *_: pytest.fail())
        == rows
    )
    assert not read_json(tmp_path / "teacher-review.json")["readings"]


@pytest.mark.parametrize("bad", [True, "0.6", -0.1, 1.01, float("nan"), float("inf")])
def test_invalid_answers_cannot_decide_a_swap(tmp_path, bad):
    rows = [pair(0, "a", 0.6, True), pair(1, "a", 0.6)]
    with pytest.raises(ValueError, match="normalized"):
        review_pairs(tmp_path, vibe="ink", pairs=rows, judge=lambda *_: bad)


def test_reject_ambiguous_identities_before_spending(tmp_path):
    a = pair(0, "a", 0.6, True)
    for rows in (
        [a, a],
        [a, replace(a, row=1)],
        [replace(a, kept=False)],
        [replace(a, effect=True)],
    ):
        with pytest.raises(ValueError):
            review_pairs(
                tmp_path, vibe="ink", pairs=rows, judge=lambda *_: pytest.fail()
            )
    assert not (tmp_path / "teacher-review.json").exists()


def test_paused_review_can_close_offline_without_assuming_consent(tmp_path):
    rows = [
        pair(0, "a", 0.5, True),
        pair(1, "b", 0.6, True),
        pair(2, "a", 0.9),
        pair(3, "b", 0.8),
    ]

    def review(judge, *, early=False, model="1"):
        return review_pairs(
            tmp_path,
            vibe="ink",
            pairs=rows,
            judge=judge,
            context={"model": model},
            finish_early=early,
        )

    with pytest.raises(ValueError, match="existing"):
        review(None, early=True)
    answers = iter([1, 0, None])
    with pytest.raises(RuntimeError, match="unmeasured"):
        review(lambda *_: next(answers))
    with pytest.raises(ValueError, match="inputs changed"):
        review(None, early=True, model="2")
    result = review(None, early=True)
    assert result == [rows[2], rows[1]] == review(None)
    assert review(lambda *_: pytest.fail()) == result
    data = read_json(tmp_path / "teacher-review.json")
    assert data["finished_early"]
    assert len(data["readings"]) == 2
