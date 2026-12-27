"""Check weak, repeated details separately from paid acquisition and evaluation."""

from itertools import islice

import numpy as np
import pytest

from .. import pixels
from . import accent, accent_game, accent_readout, breadth, few_pairs, simulate, sparse

pytestmark = pytest.mark.research


def test_a_small_row_needs_either_coverage_or_repetition():
    w = np.zeros((13, 3))
    w[:5, 0] = [1, 0.15, 0.15, 0.25, 0.05]
    spread = np.zeros(13)
    spread[1] = spread[3] = 0.26
    keep = accent.protect(np.eye(13), w, spread)
    assert np.flatnonzero(keep[:, 0]).tolist() == [0, 2, 3]
    assert np.isclose(np.linalg.norm(keep), np.linalg.norm(w))
    # Even a very small coefficient survives on a frequently active feature.
    gram = np.eye(13)
    gram[4, 4] = 100
    assert accent.protect(gram, w, spread)[4, 0] > 0
    assert sparse.prune(gram, w)[4, 0] == 0


def test_measure_dispersion_after_removing_response_size():
    from .graded import Groups

    w = np.zeros((8, 13, 3))
    w[:, 0, 0] = np.arange(1, 9)
    w[:, 1, 1] = 0.1 * w[:, 0, 0]
    z = np.empty(0)
    g = Groups(np.arange(8), np.tile(np.eye(13), (8, 1, 1)), w, z, z, z, None)
    assert accent.evidence(g, np.arange(6)).max() < 1e-12
    w[::2, 1, 1] *= -1
    assert accent.evidence(g, np.arange(6))[1] > 1
    with pytest.raises(ValueError, match="incomplete"):
        accent.evidence(g, np.arange(7))


def test_short_collection_never_calls_the_estimator_or_grader():
    from .collect import Neutral

    def start(i):
        return Neutral(i % 4, 0.0, -1, pixels.drawing(0, i % 4, i)[1])

    survey = accent.run(start, lambda i, k: None, None, seed=2)
    assert not survey.answers and survey.collection.common is None
    assert survey.collection.renders > 8


@pytest.mark.parametrize("e", pixels.EFFECTS)
def test_adding_color_changes_only_the_proposed_image(e):
    t = simulate.draw(e, "scarce", 2010000, n=breadth.STREAM)
    u, goal = accent.compound(t)
    mask, groups, _, _ = few_pairs.draw(t, 8, source=simulate.DATA)
    paid, candidates, _, _ = few_pairs.draw(u, 8, source=simulate.DATA)
    assert np.array_equal(paid, mask) and np.array_equal(groups.ids, candidates.ids)
    assert u.menu is t.menu and u.gram is t.gram
    extra, _ = accent.tint(e, t.seed)
    primary = pixels.filters(e)[0]
    np.testing.assert_array_equal(goal, primary + extra)
    i = 0 if e == "prismatic" else 1
    delta = u.coef - t.coef
    assert np.count_nonzero(np.delete(delta, i, axis=2)) == 0
    assert np.all(delta[:, :, i, :] * (1 if i == 0 else -1) > 0)
    assert not np.array_equal(extra, accent.tint(e, t.seed + 1)[0])
    np.testing.assert_array_equal(accent.compound(t)[0].coef, u.coef)


@pytest.mark.parametrize("e", pixels.EFFECTS)
def test_predictions_agree_with_individual_pixel_measurements(e):
    t = simulate.draw(e, "null", 2012005, n=breadth.STREAM)
    _, goal = accent.compound(t)
    images = np.stack([pixels.drawing(2, i % 4, i)[1] for i in range(64)])
    gram = images.transpose(0, 2, 1) @ images
    answer = images @ goal
    weights = np.stack([goal, goal * 1.4, t.coef[0, 0], pixels.filters(e)[0]])
    errors = np.stack([goal * 0.3, -0.1 * goal])
    pred = accent.predictions([gram, gram], weights, goal, errors)

    def measure(w):
        change = images @ w
        energy = (answer**2).sum((1, 2))
        gains = (answer * change).sum((1, 2)) / energy
        err = change - gains[:, None, None] * answer
        spill = np.sqrt((err**2).sum((1, 2)) / energy)
        return int(simulate.works(pixels.passing(gains, spill)))

    for w, (hit, n) in zip(weights, pred, strict=True):
        assert hit == measure(w) and n == sum(measure(w + x) for x in errors)
        info = {"seed": t.seed, "arm": "protected", "effect": e}
        assert accent_readout.score((gram, gram), info, w)[2] == hit
    assert accent_readout.score(None, None, None) == [0] * 4


def test_missing_a_color_matters_on_some_draws():
    data = {a: np.zeros((1, 3, 4), int) for a in accent_readout.ARMS}
    data["protected"][0, 0, 2] = data["protected"][0, 2, 2] = 1
    data["eight"][0, 1, 2] = data["eight"][0, 2, 2] = 1
    table = accent_readout.split_by_omission(np.array([[False, True, True]]), data)
    assert table["fails"]["requests"] == table["fails"]["wins"] == 1
    assert not table["fails"]["losses"]
    assert table["passes"]["requests"] == 2 and table["passes"]["losses"] == 1
    assert table["passes"]["joint"]["eight"] == 2


def test_frozen_links_check_all_five_arms():
    rows = list(islice(accent_game.jobs(simulate.DATA), 5))
    assert tuple(job[1][3] for job, _, _ in rows) == accent_game.ARMS
    assert len({job[0].seed for job, _, _ in rows}) == 1
    ledger = [dict(zip(accent_game.COLUMNS, m, strict=True)) for _, m, _ in rows]
    assert all(
        len({ledger[i][k] for i in (0, 2, 3, 4)}) == 1 for k in accent_game.PAYMENT
    )
    assert all(len({r[k] for r in ledger[2:]}) == 1 for k in accent_game.REVIEW)
