import pytest

from . import render

pytestmark = pytest.mark.research


def test_shade_training_precedes_independent_reference_images():
    requests = list(render.requests("shades", render.SHADES))
    assert len(requests) == len(set(requests)) == 256
    assert len(render.shades()) == 32
    for j, subject in enumerate(render.shades()):
        group = requests[8 * j : 8 * (j + 1)]
        assert [e for i, e, k in group] == list(render.SHADES)
        for scene, name, action in group:
            assert scene == 1000 + j
            assert render.side(scene) == 384 and render.seed(scene) == 1940000 + j
            assert action == 0
            assert render.prompt(scene, name, action) == (
                subject + ", monochrome photograph printed in " + render.SHADES[name]
            )
    with pytest.raises(ValueError):
        render.prompt(1000, "sepia", 0)
    with pytest.raises(ValueError):
        render.prompt(1001, "gold", 1)
