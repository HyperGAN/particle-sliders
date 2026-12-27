import numpy as np
import pytest

from . import color, palette, simulate, swatches
from . import shade_trial as trial

pytestmark = pytest.mark.research


def test_duotone_interpolates_endpoints_and_retains_exact_off():
    rgb = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 0.5]])
    for ink, paper in swatches.COLORS.values():
        curve = swatches.curve("#" + ink, paper.lower())
        a = np.frombuffer(bytes.fromhex(ink), np.uint8) / 255.0
        b = np.frombuffer(bytes.fromhex(paper), np.uint8) / 255.0
        low = a * min(1, 0.35 / np.dot(a, palette.LUMA))
        y = rgb @ palette.LUMA
        full = (1 - y[:, None]) * low + y[:, None] * b
        assert color.edit(rgb, curve, 0) is rgb
        for alpha in (0.5, 1):
            np.testing.assert_allclose(
                color.edit(rgb, curve, alpha),
                (1 - alpha) * rgb + alpha * full,
                rtol=0,
                atol=1e-14,
            )


def test_chart_changes_only_the_input_centers():
    record = swatches.locked(simulate.DATA)
    assert [r["effect"] for r in record["rows"] if r["chart_chroma"] == 0.5] == [
        "gold",
        "turquoise",
    ]
    for case, w in trial.design(record):
        assert case.complete
        x = swatches.chart(w, record["level"])
        assert x.shape == (16, 4096, 4)
        assert x.min() >= 0 and x.max() <= 1
        unedited = x[0, :, :3]
        np.testing.assert_allclose(
            x[0] @ w, color.edit(unedited, w) - unedited, atol=1e-12
        )
        assert not np.allclose((x[0] @ w) @ palette.LUMA, 0)


@pytest.mark.parametrize(
    "ink,paper", [("fff", "ffffff"), ("zz1000", "eeeeee"), ("fffffe", "000001")]
)
def test_incomplete_or_dark_paper_is_rejected(ink, paper):
    with pytest.raises(ValueError):
        swatches.curve(ink, paper)
