from dataclasses import replace

import numpy as np
import pytest

from . import (
    breadth,
    collect,
    grade_game,
    grade_order,
    grade_search,
    middle,
    mode_game,
    simulate,
    stock,
    strength_trial,
    teaching,
    units,
)
from . import few_callbacks as callbacks
from . import few_game as game
from . import few_pairs as few
from . import few_search as search
from . import recovery as r
from . import recovery_game as demonstration

pytestmark = pytest.mark.research


def test_screen_reuses_dose_and_spill_without_changing_answers():
    source = simulate.DATA
    design = teaching.locked(source)
    for c, e in stock.CELLS[:2]:
        t = simulate.draw(e, c, 344, n=breadth.STREAM)
        x = units.goal(e)
        proposals = np.array([x, x * 0.41, x * 1.29, x + 0.0006])
        factors = (0.85, 0.925, 1, 1.1)
        errors = design.errors(e, False)
        banks = (t.test, mode_game.first(source))
        table = search.sweep(banks, e, proposals, errors, factors)
        for i, w in enumerate(proposals):
            for j, f in enumerate(factors):
                direct, pilot = demonstration.predict(banks, e, w * f, errors * f)
                assert table[i, j].tolist() == [2 * direct, pilot]


def test_block_scores_agree_on_random_weights_and_exact_boundaries():
    rng = np.random.default_rng(723)
    factors = (0.75, 1, 1.25)
    for c, e in stock.CELLS[:2]:
        t = simulate.draw(e, c, 344, n=breadth.STREAM)
        x = units.goal(e)
        boards = (t.test, mode_game.first(simulate.DATA))
        trials = x + rng.normal(0, 0.013, size=(32, 13, 3))
        trials[:5] = np.array([0.6, 0.75, 1, 1.25, 5 / 3])[:, None, None] * x
        errors = np.zeros((2, 13, 3))
        call = (boards, e, trials, errors, factors)
        np.testing.assert_array_equal(
            search.sweep(*call), search.sweep(*call, original=True)
        )
        with pytest.raises(ValueError, match="nonpositive"):
            search.batch_readings(t.test, trials, x, [0])


def test_unsolicited_answers_and_unpaid_rgb_do_not_affect_the_small_estimate():
    for c, e, seed in list(middle.tasks(True))[::40]:
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        previous = set()
        for n in (*few.SIZES, 16):
            rule = replace(few.REFERENCE, count=n)
            entry = few.simulate_choice(t, rule)
            assert previous <= set(entry.paid)
            assert len(entry.selected) <= n and len(entry.checks) <= 4
            assert (len(entry.selected) == n) == (entry.weight is not None)
            previous = set(entry.paid)
            mask = np.zeros(t.menu.valid.shape, bool)
            mask.flat[list(entry.paid)] = True
            hidden = np.full_like(t.coef, np.nan)
            hidden[mask & t.menu.valid] = t.coef[mask & t.menu.valid]
            ratings = np.full_like(t.menu.review, np.nan)
            for index, _ in entry.checks:
                ratings.flat[index] = t.menu.review.flat[index]
            altered = replace(t, menu=replace(t.menu, review=ratings), coef=hidden)
            assert few.simulate_choice(altered, rule).record() == entry.record()
        (reference,) = grade_search.estimates(
            t, [grade_search.locked()["few"]], floor=16, stop_order=grade_order.locked()
        )
        assert reference.record() == entry.record()


def test_no_filter_without_the_specified_number_of_inputs():
    def start(i):
        return collect.Neutral(i % 4, 0, -1, np.eye(3))

    def edit(i, k):
        if i >= 3:
            return None
        return collect.Edit(0.8, -1, 1, 1, np.eye(3))

    for n in few.SIZES:
        result = few.run(
            start, edit, None, seed=12, rule=replace(few.REFERENCE, count=n)
        )
        z = result.collection
        assert z.starts == 32 and len(z.chosen) == 3 and z.common is None
        assert z.renders == 93 and not result.answers and not z.direction
        assert z.required == n
        assert z.readiness(dict.fromkeys(z.chosen, True))["action"] == "collect"


@pytest.mark.parametrize("count", [*few.SIZES, 16])
def test_review_counts_purchased_subjects_separately_from_demonstrations(count):
    def start(i):
        return collect.Neutral(i % 4, 0, -1, np.eye(3))

    def edit(i, k):
        return collect.Edit(0.8, -1, 1, 1, np.eye(3) * (1 + 0.05 * i))

    rule = replace(few.REFERENCE, count=count)
    paid = few.run(start, edit, lambda i, k: 2, seed=81, rule=rule).collection
    assert len(paid.chosen) == paid.required == count
    assert paid.common is not None and paid.readiness()["action"] == "review"
    reviews = dict.fromkeys(paid.chosen, True)
    assert paid.readiness(reviews)["action"] == "confirmed"
    reviews[paid.chosen[0]] = False
    assert paid.readiness(reviews)["action"] == "collect"


def test_shortlist_and_full_price_from_pixels():
    source = simulate.DATA
    design = teaching.locked(source)
    p = mode_game.first(source)
    for c, e, seed in list(middle.tasks(True))[::160]:
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        for count in (4, 10, 16, 32):
            if count == 32:
                rule = few.REFERENCE
                runner = callbacks.full
                value = strength_trial.options(source, c, e, seed)[1]["full95"]
            else:
                rule = replace(few.REFERENCE, count=count)
                runner = few.run
                value = few.simulate_choice(t, rule)
            job, row, _ = demonstration.lesson(
                design, "few", c, e, seed, "full", value, (t.test, p)
            )
            info = dict(zip(demonstration.COLUMNS, row, strict=True))
            assert (
                grade_game.verify_one(t, rule, info, job[3], design, runner=runner)
                < 1e-9
            )


def test_select_counts_and_shortfalls_before_price(tmp_path):
    assert len(few.GRID) == 3465 and len(set(few.GRID)) == 3465
    costs = {n: (2 * n, 2, 0) for n in (*few.SIZES, 16)}
    previous = np.full((len(stock.CELLS), 2), 60)
    data = np.tile(previous, (len(few.GRID), 1, 1))
    result = search.choose(tmp_path, data, previous, costs)
    assert result["winner"]["count"] == 4 and result["winner"]["multiplier"] == 1
    # Two fewer hits in one cell disqualify 4 even if other cells tie.
    data[: len(few.GRID) // 5, 3] -= 4
    result = search.choose(tmp_path, data, previous, costs)
    assert result["qualified"] and result["winner"]["count"] == 6
    result = search.choose(tmp_path, data - 5, previous, costs)
    assert not result["qualified"] and result["winner"]["count"] == 6


def test_holds_out_1000_requests_with_equal_shards():
    rows = list(game.tasks())
    assert len(rows) == len({s for _, _, s in rows}) == 1000
    assert rows == [z for k in range(stock.SHARDS) for z in game.tasks(k)]
    assert all(len(list(game.tasks(k))) == 50 for k in range(stock.SHARDS))
    assert all(
        sum(s % 1000 < 10 for *_, s in game.tasks(k)) == 5 for k in range(stock.SHARDS)
    )
    assert game.SIZE == 210 and not {s for *_, s in rows} & {s for *_, s in r.tasks()}


def test_attribution_keeps_evidence_fixed():
    from . import shrink

    options = shrink.choices(simulate.DATA)
    for n, key in ((12, "plain"), (16, "shrunk")):
        c, e, seed = next(middle.tasks(True))
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        old = few.simulate_choice(
            t, replace(few.SHRUNK if n == 12 else few.REFERENCE, count=n)
        )
        new = few.simulate_choice(t, options[key])
        assert (old.selected, old.direction, old.checks, old.paid) == (
            new.selected,
            new.direction,
            new.checks,
            new.paid,
        )
        assert not np.array_equal(old.weight, new.weight)


def test_display_rescaling_checks_complete_rows_and_both_banks():
    from . import few_display

    row = ["condition", "effect", "1", "lower", "16", "selection"]
    one = [*row, "1", "1", "1", "0"]
    zero = [*row, "0", "0", "0", "0"]
    assert few_display.check(one, one, True) == [True] * 4
    assert few_display.check(one, zero, True) == [False, False, False, True]
    assert few_display.check(zero, zero, False) is None
    with pytest.raises(ValueError, match="missing fit"):
        few_display.check(zero, one, False)
    with pytest.raises(ValueError, match="wrong scaled"):
        few_display.check(one, [*row, "1", "1", "0", "0"], True)
