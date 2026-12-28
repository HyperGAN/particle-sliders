"""Check the held-out diagnostic independently of the real outcomes."""

import numpy as np
import pytest

from . import backtest as b

pytestmark = pytest.mark.research


def simulated():
    rng = np.random.default_rng(42)
    rows = {}
    for arm in ("balanced", "retry", "breadth"):
        bits = rng.integers(2, size=(*b.PANEL, 3))
        bits[..., :2] *= bits[..., 2:]
        votes = rng.integers(25, size=(*b.PANEL, 15)) * bits[..., 2:]
        rows[arm] = np.concatenate((bits, votes), axis=-1)
    return rows


@pytest.mark.parametrize("coarse", [False, True])
def test_subsets_retain_the_same_paired_raw_bootstrap(coarse):
    w = b.weights(coarse)
    n = 12 if coarse else 24
    assert np.all(w.sum(axis=2) == 24)
    assert np.all(w[:, :, :n].sum(axis=2) == n)
    diff = np.random.default_rng(34).integers(-2, 3, size=(10, n))
    ref = b.summarize.paired(diff)
    d = (w[:, :, :n] * diff).mean((1, 2)) * 100
    assert ref["difference_pp"] == round(d[0], 3)
    assert ref["interval_pp"] == list(np.round(np.quantile(d[1:], [0.025, 0.975]), 3))


def test_each_condition_is_excluded_for_both_effects_and_all_schedules():
    rows = simulated()
    w = b.weights(False)[:4]
    winner, rate = b.tune(rows, w)
    for j in range(0, 10, 2):
        other = {a: data.copy() for a, data in rows.items()}
        for panel in other.values():
            panel[j : j + 2] = 0
        index, freq = b.tune(other, w)
        assert np.array_equal(index[:, j : j + 2], winner[:, j : j + 2])
        assert np.array_equal(freq[:, j : j + 2], rate[:, j : j + 2])
        assert np.array_equal(winner[:, j], winner[:, j + 1])
        data = np.concatenate(
            [np.delete(x, [j, j + 1], axis=0) for x in rows.values()], axis=1
        )
        losses = ((24 * data[:, :, :1] - data[:, :, 3:]) ** 2).mean((0, 1))
        assert winner[0, j] == losses.argmin()
        for effect in [0, 1]:
            subset = data[effect::2]
            for pred in [0, 1]:
                games = subset[:, :, 0][
                    (subset[:, :, 1] == pred) & (subset[:, :, 2] == 1)
                ]
                assert rate[0, j + effect, pred] == pytest.approx(
                    (1 + games.sum()) / (2 + len(games))
                )


def test_repeated_draws_score_exactly_the_selected_grid_and_frequency():
    table = simulated()
    w = b.weights(True)[:5]
    model, rate = b.tune(table, w)
    sample = table["balanced"][:, :12]
    means = b.estimates(sample, w, model, rate)
    for i in range(len(w)):
        cases = []
        for h, panel in enumerate(sample):
            for game, raw, filled, *hits in np.repeat(panel, w[i, h, :12], axis=0):
                cases.append(
                    [game, raw, rate[i, h, raw] * filled, hits[model[i, h]] / 24]
                )
        np.testing.assert_allclose(means[:, i], np.mean(cases, axis=0), atol=1e-14)
