from dataclasses import replace

import numpy as np
import pytest

from . import breadth, collect, few_pairs, simulate, sparse, sparse_game, staged

pytestmark = pytest.mark.research


def products(values):
    n = len(values)
    g = np.repeat(np.eye(13)[None], n, axis=0)
    z = np.zeros((n, 13, 3))
    z[:, 0, 0] = np.array(values) * 1.001
    return g, z


@pytest.mark.parametrize(
    "values,n",
    [
        ([15, 0, 0, 0], 4),
        ([11] * 6, 6),
        ([10] * 8, 8),
        ([9] * 12, 12),
        ([1] * 4 + [40, 40], 6),
    ],
)
def test_only_measure_the_required_prefix(values, n):
    calls = []

    def buy(k):
        calls.append(k)
        assert k <= len(values)
        return products(values[:k])

    got, trace = staged.choose(buy)
    assert n == got and calls == [k for k in staged.COUNTS if k <= n]
    wanted = [max(values[:4])]
    for k in (6, 8):
        if k <= n:
            wanted.append(np.mean(values[:k]))
    np.testing.assert_allclose(trace, wanted)


def test_strength_measures_every_map_across_all_subjects():
    g, z = products([0] * 4)
    g[0] *= 4
    z[0, 0, 0] = 4.001
    assert staged.strength(g, z) == pytest.approx(np.sqrt(7 / 4))
    z[3] = np.nan
    with pytest.raises(ValueError, match="invalid"):
        staged.strength(g, z)


def test_simulated_stop_has_no_access_to_unpaid_products_or_questions():
    arms = set()
    for c, e, seed in sparse_game.tasks():
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        n, trace = staged.simulate_count(t)
        if n in arms:
            continue
        arms.add(n)
        result = few_pairs.simulate_choice(t, staged.rule(n), refine=sparse.prune)
        coef = np.full_like(t.coef, np.nan)
        for key in result.paid:
            i, k = divmod(key, t.menu.valid.shape[1])
            coef[i, k] = t.coef[i, k]
        hidden = replace(
            t,
            coef=coef,
            menu=replace(t.menu, review=np.full_like(t.menu.review, np.nan)),
        )
        assert staged.simulate_count(hidden) == (n, trace)
        if arms == set(staged.COUNTS):
            break
    assert arms == set(staged.COUNTS)


@pytest.mark.parametrize("valid", [0, 3, 4, 5, 6, 8, 11, 12])
def test_each_attempt_is_billed_once_including_failures_and_retries(valid):
    opened = []
    proposals = []
    queries = []
    x = np.eye(13)

    def start(i):
        assert not queries and i == len(opened)
        opened.append(i)
        return collect.Neutral(i, 0.1, -1, x, admitted=i % 3 != 2)

    def edit(i, k):
        assert not queries and i in opened and (i, k) not in proposals and i % 3 != 2
        retry = any(j == i for j, _ in proposals)
        proposals.append((i, k))
        if i // 3 * 2 + i % 3 >= valid or (i == 0 and not retry):
            return None
        return collect.Edit(0.5, -1, 1.0, 1.0, x[:, :3] * 0.05)

    def ask(i, k):
        assert (i, k) in proposals and (i, k) not in queries
        queries.append((i, k))
        return 2

    result = staged.run(start, edit, ask, seed=3)
    group = result.collection
    assert group.renders == len(opened) + len(proposals) <= 96
    assert group.bought == tuple(proposals) and len(group.eligible) == valid
    assert len(queries) <= 4
    if valid < 12:
        assert group.common is None and not queries
        assert group.required == next(k for k in staged.COUNTS if k > valid)
    else:
        assert group.required == 12 and group.common is not None


def test_mixture_can_skip_an_expensive_option_or_not_spend_the_budget():
    from . import staged_readout as readout

    prices = np.array(
        [[8, 12, 16, 24], [8, 12, 16, 24], [8, 8, 8, 16], [16, 8, 24, 12]]
    )
    values = np.array(
        [[60, 65, 90, 95], [98, 95, 99, 96], [70, 80, 60, 50], [95, 80, 95, 85]]
    )
    budget = np.array([12, 8, 12, 11])
    with np.errstate(all="raise"):
        best, weights = readout.best(prices, values, budget)
    np.testing.assert_allclose(best, [75, 98, 80, 85.625])
    np.testing.assert_allclose(
        weights, [[0.5, 0, 0.5, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0.375, 0.625, 0, 0]]
    )
    with pytest.raises(ValueError, match="unaffordable"):
        readout.best(prices, values, budget - 1)


def test_price_mix_is_chosen_again_for_every_draw(monkeypatch):
    from . import staged_readout as readout

    monkeypatch.setattr(readout, "SAMPLES", 128)
    # 2 cells, 3 requests, 3 policies, price and value, including one adaptive price.
    v = np.array(
        [
            [
                [[8, 0], [16, 1], [8, 1]],
                [[8, 0], [16, 1], [16, 1]],
                [[8, 0], [16, 1], [8, 1]],
            ],
            [[[8, 1], [16, 1], [16, 1]]] * 3,
        ]
    )
    totals = readout.draws(v)
    np.testing.assert_array_equal(totals[0], v.sum((0, 1)))
    assert totals.shape == (129, 3, 2)
    value, w = readout.best(totals[:, :2, 0], totals[:, :2, 1], totals[:, 2, 0])
    assert len(np.unique(totals[:, 2, 0])) == len(np.unique(w[:, 0])) == 4
    np.testing.assert_allclose(value, 3 + 3 * w[:, 1])
    np.testing.assert_array_equal(totals[:, 0, 1], np.full(129, 3))


def test_bought_effect_is_independent_of_the_plan_generator():
    from . import grade_game, staged_game, teaching

    source = simulate.DATA
    jobs = staged_game.checked(source, 0)
    for (_, head, _, _), row, _ in jobs:
        if row["winner"] == "four":
            continue
        c, e, seed = head[:3]
        t = simulate.draw(e, c, seed, n=breadth.STREAM)
        info = staged_game.earlier(source)[seed, row["winner"]]
        n = int(info["eligible_goal"])
        w = few_pairs.simulate_choice(t, staged.rule(n), refine=sparse.prune).weight

        def runner(start, edit, ask, *, seed, rule):
            return staged.run(start, edit, ask, seed=seed)

        assert (
            grade_game.verify_one(
                t, None, info, w, teaching.locked(source), runner=runner
            )
            < 1e-10
        )
        return
    pytest.fail("no trace with extra purchases")
