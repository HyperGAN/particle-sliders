from dataclasses import replace
from itertools import islice

import numpy as np
import pytest

from . import breadth, few_pairs, grade_game, simulate, sparse, teaching
from . import sparse_game as trial

pytestmark = pytest.mark.research


def test_delete_whole_rows_keep_ties_and_cap_the_restored_norm():
    w = np.zeros((13, 3))
    w[1] = [4, 0, 0]
    w[2] = [0, 0, 2]
    w[3] = [1, 1, 1]
    expected = w.copy()
    expected[3] = 0
    g = np.eye(13)
    saved = w.copy()
    np.testing.assert_allclose(sparse.prune(g, w), expected * np.sqrt(23 / 20))
    g[3, 3] = 1000
    np.testing.assert_allclose(sparse.prune(g, w), expected * 1.2)
    assert np.array_equal(saved, w)
    assert np.array_equal(sparse.prune(g, w, 0), w)
    assert not sparse.prune(g, w * 0).any()
    # Cancellation can also make the reduced map larger.
    g = np.eye(13)
    g[1, 1] = 1
    g[3, 3] = 2
    g[1, 3] = g[3, 1] = -1
    w[3] = [1.9, 0, 0]
    np.testing.assert_allclose(sparse.prune(g, w), expected * 0.8)
    with pytest.raises(ValueError, match="invalid"):
        sparse.prune(g, w, -0.1)


def test_ordinary_and_ungraded_purchases_do_not_see_hidden_grades():
    s = simulate.DATA
    rules = trial.policies(s)
    c, e, seed = next(trial.tasks())
    t = simulate.draw(e, c, seed, n=breadth.STREAM)
    rows = trial.options(t, rules, s)
    for key in ("six", "eight", "ungraded", "twelve"):
        item, required, _ = rows[key]
        offered = np.full_like(t.coef, np.nan)
        reviews = np.full_like(t.menu.review, np.nan)
        for k in item.paid:
            i, j = divmod(k, t.menu.valid.shape[1])
            offered[i, j] = t.coef[i, j]
        for k, _ in item.checks:
            reviews.flat[k] = t.menu.review.flat[k]
        hidden = replace(t, coef=offered, menu=replace(t.menu, review=reviews))
        rule, kw = rules[key]
        assert rule.count == required
        assert (
            few_pairs.simulate_choice(hidden, rule, source=s, **kw).record()
            == item.record()
        )
    assert not rows["ungraded"][0].checks


def test_sparse_callback_agrees_with_the_first_simulated_estimate():
    s = simulate.DATA
    fit, meta, _ = next(job for job in trial.jobs(s, 0) if job[0][1][3] == "eight")
    info = dict(zip(trial.COLUMNS, meta, strict=True))
    c, e, seed = fit[1][:3]
    t = simulate.draw(e, c, seed, n=breadth.STREAM)

    def callback(start, edit, ask, *, seed, rule):
        result = sparse.run(start, edit, ask, seed=seed)
        assert result.collection.required == rule.count
        return result

    error = grade_game.verify_one(
        t, sparse.rule(8), info, fit[3], teaching.locked(s), runner=callback
    )
    assert error < 1e-10


def test_caching_checks_every_training_tensor_and_configuration():
    calls = []

    def fit(x, y, **kwargs):
        calls.append(kwargs)
        return x.T @ y

    trainer = trial.Training(fit)
    first = {"arm": "eight", "reuse": ""}
    next_one = {"arm": "ungraded", "reuse": "eight"}
    x = np.eye(3)
    y = x + 2
    for change in ({}, {"seed": 7}, {"steps": 56}, {"x": x + 1e-9}, {"y": y - 1e-9}):
        trainer.current = first
        values = {"x": x, "y": y, "seed": 60, "steps": 128}
        w = trainer(**values)
        trainer.current = next_one
        if change:
            with pytest.raises(ValueError, match="different inputs"):
                trainer(**{**values, **change})
        else:
            b = trainer(**values)
            assert np.array_equal(w, b) and not np.shares_memory(w, b)
    assert len(calls) == 5


def test_shards_and_prediction_headers():
    tasks = list(trial.tasks())
    assert len(set(tasks)) == len(tasks) == 1000
    assert [key for j in range(20) for key in trial.tasks(j)] == tasks
    assert not {seed for c, e, seed in tasks} & {
        seed for c, e, seed in trial.few_game.tasks()
    }
    for job, row, _ in islice(trial.jobs(simulate.DATA, 0), len(trial.ARMS)):
        assert len(row) == len(trial.COLUMNS)
        assert not row[-1] or (row[-1] == "eight" and job[1][3] == "ungraded")


def test_spill_and_dose_vetoes_count_blank_scenes_as_misses():
    from . import sparse_readout as readout

    e = "prismatic"
    w = readout.pixels.filters(e)[0]
    g = np.repeat(np.eye(13)[None], 64, axis=0)
    g[::8] = 0
    with np.errstate(divide="raise", invalid="raise"):
        assert readout.failure([g], e, w) == ("pass", 1)
        assert readout.failure([g], e, w * 0.65) == ("dose", 0)
        shifted = w.copy()
        shifted[1, 2] = 0.4
        assert readout.failure([g], e, shifted) == ("spill", 0)
        g[::4] = 0
        assert readout.failure([g], e, w) == ("both", 0)


def test_pruning_is_sensitive_to_the_feature_basis_even_for_exact_maps():
    from . import sparse_readout as readout

    q, _ = np.linalg.qr(np.random.default_rng(42).normal(size=(13, 13)))
    w = readout.pixels.filters("prismatic")[0]
    assert np.array_equal(sparse.prune(np.eye(13), w), w)
    assert not np.allclose(readout.rotate(np.eye(13), w, q), w)
