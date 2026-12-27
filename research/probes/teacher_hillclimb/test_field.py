"""Check equal collection, full image geometry and stock export replay."""

import numpy as np
import pytest

from . import field_study, pixels

pytestmark = pytest.mark.research


@pytest.mark.parametrize("effect", pixels.EFFECTS)
def test_compare_full_pixel_pairs_to_fast_fit(effect):
    for seed in range(917, 922):
        draw = pixels.prepare(effect, seed)
        choices = field_study.selections(draw)
        assert len({v[1] for k, v in choices.items() if k != "clean"}) == 1
        for name, (ids, spent, _) in choices.items():
            scenes, coef = field_study.training(draw, effect, ids)
            if name != "clean":
                assert all(i < spent for i in scenes)
            if len(scenes) < 16:
                continue
            x, y = field_study.maps(draw, scenes, coef)
            assert y.shape == (16, 4096, 3)
            xp = x.reshape(-1, 13)
            direct = np.linalg.solve(
                xp.T @ xp + 1.0e-3 * np.eye(13), xp.T @ y.reshape(-1, 3)
            )
            np.testing.assert_allclose(
                direct, pixels.fit(draw.gram[scenes], coef), atol=1.0e-10
            )
            verdict = field_study.verdict(draw, direct, effect)
            if name == "clean":
                assert verdict == (1, 64, 1.0, 1, 0, 0)


def test_full_image_responses_are_gated_per_effect():
    full = [
        {
            "effect": e,
            "arm": a,
            "working": int(a != "sequential"),
            "nominal": 1,
            "wrong": 0,
            "scenes": 64,
            "damage": 0,
            "teachers": 16,
        }
        for e in pixels.EFFECTS
        for a in field_study.ARMS
        for _ in range(field_study.N)
    ]
    assert field_study.totals(full)["gate"]
    for i in range(0, len(full), field_study.N):
        full[i]["wrong"] = 1
        assert not field_study.totals(full)["qualified"]
        full[i]["wrong"] = 0
    full[0]["working"] = full[1]["working"] = 0
    assert not field_study.totals(full)["qualified"]
