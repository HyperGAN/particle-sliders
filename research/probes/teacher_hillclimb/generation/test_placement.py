"""Stopping uses purchased data only. Votes must remain valid after an extension."""

from dataclasses import replace

import numpy as np
import pytest

from . import graded, menu, modes, placement, placement_game, region, simulate, stock


def groups(n, least=0.85, cosine=0.0):
    gram = np.broadcast_to(np.eye(13), (n, 13, 13))
    y = np.zeros((n, 13, 3))
    y[::2, 4, 0] = 1
    y[1::2, 4, 0] = cosine
    y[1::2, 5, 0] = np.sqrt(1 - cosine**2)
    intensity = np.ones(n)
    intensity[::2] = least
    return graded.Groups(
        np.arange(n) * menu.ACTIONS,
        gram,
        y,
        np.ones(n),
        intensity,
        np.arange(6),
        modes.split(gram, y),
    )


def test_require_two_strong_distinct_groups_before_stopping():
    assert placement.represented(groups(6, cosine=0.5))
    assert not placement.represented(groups(6, cosine=0.51))
    assert not placement.represented(groups(6, least=0.849))
    assert not placement.represented(groups(6, cosine=1))
    assert not placement.represented(groups(3))


@pytest.mark.parametrize("start", [6, 8])
def test_hold_unresolved_votes_across_new_examples(start):
    calls = []
    visits = []

    def buy(n):
        visits.append(n)
        g = groups(n)
        if n == 10:
            labels, order = g.partition
            return replace(g, partition=(1 - labels, order))
        return g

    def ask(i, k):
        assert k == 0 and i not in calls
        calls.append(i)
        # End with a split at six or eight. New votes all favor even indices.
        return True if len(calls) <= start else i % 2 == 0

    result = placement.decide(buy, ask, plan="both" if start == 6 else "eight")
    assert visits == [start, 10] and result.count == 10
    assert len(result.answers) == len(calls) == (8 if start == 6 else 9)
    assert set(result.direction) == set(range(0, 10 * menu.ACTIONS, 2 * menu.ACTIONS))
    assert result.weight[4, 0] > 0.99


def test_one_group_is_weak_until_eight():
    stops = []

    def buy(n):
        stops.append(n)
        return groups(n, 0.83 if n == 6 else 0.9)

    result = placement.decide(buy, lambda i, k: i % 2 == 1)
    assert stops == [6, 8] and len(result.answers) == 3
    assert result.weight[5, 0] > 0.99
    assert np.count_nonzero(result.weight) == 1


def test_no_erasure_or_nonbinary_answer():
    with pytest.raises(ValueError, match="lost response"):
        placement.poll(groups(6), lambda *_: False, {1000: True})
    with pytest.raises(ValueError, match="binary"):
        placement.poll(groups(6), lambda *_: 0.5, {})


def test_no_more_questions_on_short_or_indistinguishable_purchase():
    def fail(*_):
        raise AssertionError("asked")

    first = placement.decide(lambda n: groups(n - 1), fail)
    assert not first.answers and first.weight is None
    last = placement.decide(lambda n: groups(n, cosine=1), fail)
    assert last.trace == placement.STAGES
    assert not last.answers and last.weight is not None


def test_reference_unchanged_and_price_blind_to_unasked_grades():
    source = simulate.DATA
    c, e = region.CELLS[-1]
    t = region.draw(region.photos(source), c, e, 2487095)
    plans = placement_game.choices(t, e, source)
    for key in placement.PRICES:
        chosen, _ = plans[key]
        review = 1 - t.menu.review
        for i, v in chosen.checks:
            review.flat[i] = int(v)
        other = replace(t, menu=replace(t.menu, review=review))
        alternative, _ = placement_game.purchase(other, key)
        assert alternative.record() == chosen.record()


def test_each_trial_covered_by_one_shard():
    jobs = [trial for i in range(stock.SHARDS) for trial in placement_game.tasks(i)]
    assert jobs == list(placement_game.tasks())
    assert len(set(jobs)) == 1000 and len({seed for _, _, seed in jobs}) == 1000
    assert all(len(list(placement_game.tasks(i))) == 50 for i in range(stock.SHARDS))
