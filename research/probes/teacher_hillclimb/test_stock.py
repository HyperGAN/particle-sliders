"""Check that the fixed stock game can learn clean effects at the published strength."""

from functools import partial

import numpy as np
import pytest
import torch

from . import stock

pytestmark = pytest.mark.research
SEEDS = (201, 202, 203, 204, 205)
# Exercise the installed supported release without altering the experiment defaults.
RELEASE = stock.engine.PG_VERSION
fit = partial(stock.fit, release=RELEASE)


def test_wrong_stack_is_never_accepted():
    (x, y), _ = _panel(201)
    other = "0.20.1" if RELEASE == "0.20.0" else "0.20.0"
    with pytest.raises(RuntimeError, match="requires ParticleGAN"):
        stock.fit(x, y, seed=201, release=other)
    with pytest.raises(RuntimeError, match="requires ParticleGAN"):
        stock.require_release("unsupported")
    if RELEASE != "0.20.0":
        with pytest.raises(RuntimeError, match="requires ParticleGAN 0.20.0"):
            stock.fit(x, y, seed=201)


def _panel(seed):
    rng = np.random.default_rng(seed)
    families = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    edits = np.pad(np.linalg.qr(rng.normal(size=(4, 4)))[0], ((0, 0), (0, 4)))

    def sample(size):
        index = np.arange(size) % 4
        x = np.column_stack([families[index], rng.normal(0, 0.25, (size, 2))])
        return x, edits[index]

    return sample(16), sample(64)


def _works(predicted, target):
    gain = (predicted * target).sum(axis=1)
    damage = np.linalg.norm(predicted - gain[:, None] * target, axis=1)
    good = (np.abs(gain - 1) <= 0.25) & (damage <= 0.15)
    return good.mean() >= 0.80 and good.reshape(-1, 4).sum(axis=0).min() >= 8


@pytest.mark.parametrize("seed", SEEDS)
def test_clean_fit_and_shifted_family_control(seed):
    (x, y), (test_x, test_y) = _panel(seed)
    weight = fit(x, y, seed=seed)
    assert weight.shape == (6, 8)
    assert _works(test_x @ weight, test_y)
    # Preserve every target and its frequency while misaligning all four families.
    wrong = fit(x, np.roll(y, 1, axis=0), seed=seed)
    assert not _works(test_x @ wrong, test_y)


def test_null_teachers_cannot_make_the_clean_slider():
    (x, y), (test_x, test_y) = _panel(42)
    weight = fit(x, np.zeros_like(y), seed=42)
    assert not _works(test_x @ weight, test_y)


def test_private_random_stream_and_repeatable_export():
    (x, y), _ = _panel(42)
    before = torch.random.get_rng_state()
    first = fit(x, y, seed=71, steps=3)
    assert torch.equal(before, torch.random.get_rng_state())
    np.testing.assert_array_equal(fit(x, y, seed=71, steps=3), first)
    assert not np.array_equal(fit(x, y, seed=72, steps=3), first)


def test_invalid_pairs_fail_before_training():
    (x, y), _ = _panel(44)
    with pytest.raises(ValueError, match="paired rows"):
        fit(x, y[1:], seed=1)
    with pytest.raises(ValueError, match="paired rows"):
        fit(x[0], y[0], seed=1)
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fit(x, y, seed=1)


def test_field_game_consumes_full_rgb_geometry():
    from . import field, pixels
    from .field_study import maps, training

    draw = pixels.prepare("cyanotype", 933)
    x, y = maps(draw, *training(draw, "cyanotype", None))
    assert x.shape == (16, 4096, 13)
    assert y.shape == (16, 4096, 3)
    t = field.image(torch.tensor(y))
    assert t.shape == (16, 3, 64, 64)
    np.testing.assert_array_equal(t.permute(0, 2, 3, 1).reshape(16, 4096, 3).numpy(), y)
    before = torch.random.get_rng_state()
    w = field.fit(x, y, seed=933, steps=3, release=RELEASE)
    path = field.trajectory(x, y, (1, 3), seed=933, steps=3, release=RELEASE)
    short = field.trajectory(x, y, (1,), seed=933, steps=3, release=RELEASE)
    np.testing.assert_array_equal(path[1], short[1])
    np.testing.assert_array_equal(path[3], w)
    assert not np.array_equal(path[1], path[3])
    for steps in ((), (0,), (1, 1), (3, 2), (True,), (4,)):
        with pytest.raises(ValueError, match="increasing checkpoints"):
            field.trajectory(x, y, steps, seed=933, steps=3, release=RELEASE)
    assert torch.equal(before, torch.random.get_rng_state())
    assert w.shape == (13, 3) and np.isfinite(w).all() and np.any(w)
    with pytest.raises(ValueError, match="complete"):
        field.fit(x[:15], y[:15], seed=933)


def test_four_affine_color_inputs_are_opt_in():
    from . import field

    rng = np.random.default_rng(70)
    x = rng.random((16, 4096, 4))
    x[..., 3] = 1
    target = x @ rng.normal(0, 0.04, (4, 3))
    with pytest.raises(ValueError, match="complete"):
        field.fit(x, target, seed=70)
    w = field.fit(x, target, seed=70, steps=3, width=4, release=RELEASE)
    assert w.shape == (4, 3) and np.isfinite(w).all() and np.any(w)
    np.testing.assert_array_equal(
        w, field.fit(x, target, seed=70, steps=3, width=4, release=RELEASE)
    )
