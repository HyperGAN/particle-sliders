"""Ensure the contact sheet and the accelerated metric describe the same filters."""

import numpy as np
import pytest

from . import pixels as px

pytestmark = pytest.mark.research


@pytest.mark.parametrize("effect", px.EFFECTS)
def test_correct_misdirected_and_partial(effect):
    goal = px.filters(effect)[0]
    wrong = px.filters(next(k for k in px.EFFECTS if k != effect))[0]
    for seed in range(5):
        assert px.experiment(effect, seed, [])["clean"] == (1, 64, 1.0)
        gram, _ = px.bank(2, np.arange(64) % 4, np.arange(64))
        assert px.passing(*px.readings(gram, goal, goal)).all()
        for w in (goal * 0.0, goal * 2.0, goal * 0.5, wrong):
            assert not px.passing(*px.readings(gram, w, goal)).any()


@pytest.mark.parametrize("effect", px.EFFECTS)
def test_gram_scores_equal_pixels(effect):
    goal, imitate, leak = px.filters(effect)
    w = 0.92 * goal + 0.1 * imitate + 0.2 * leak
    for i in range(5):
        gray, x = px.drawing(2, i % 4, i)
        off = px.render(gray, x, w, 0.0)
        assert off.tobytes() == np.repeat(gray, 3, axis=1).tobytes()
        requested = px.render(gray, x, goal, 1.0)
        assert requested.min() >= 0 and requested.max() <= 1.0
        target = requested - off
        delta = px.render(gray, x, w, 1.0) - off
        np.testing.assert_allclose(
            2 * (px.render(gray, x, w, 0.5) - off), delta, atol=1e-12
        )
        gain = (delta * target).sum() / (target**2).sum()
        spill = np.linalg.norm(delta - gain * target) / np.linalg.norm(target)
        fast = px.readings((x.T @ x)[None], w, goal)
        np.testing.assert_allclose(np.array(fast).ravel(), [gain, spill], atol=1e-11)


def test_train_from_rendered_pairs():
    pairs = [px.drawing(0, i % 4, i) for i in range(16)]
    x = np.vstack([features for _, features in pairs])
    target, distractor, _ = px.filters("prismatic")
    coef = np.array([target if i % 3 else distractor for i in range(16)])
    y = np.vstack([features @ w for (_, features), w in zip(pairs, coef, strict=True)])
    direct = np.linalg.solve(x.T @ x + 0.001 * np.eye(x.shape[1]), x.T @ y)
    faster = px.fit(np.stack([f.T @ f for _, f in pairs]), coef)
    np.testing.assert_allclose(faster, direct, atol=1e-10)
