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


def test_swatches_use_distinct_subjects_and_balance_positions_per_comparison(
    tmp_path, monkeypatch
):
    from . import shade_review as review

    study = review.SWATCHES
    assert not set(study.scenes) & set(review.SCENES)
    weights = {
        (e, k, "stock"): np.eye(4, 3)
        for e in trial.NAMES
        for k in ("specific", *study.alternatives)
    }
    monkeypatch.setattr(swatches, "compare", lambda _: weights)
    index = [[e, a, i, "a" * 64, "b" * 64] for e, a, i in review.targets(study)]
    review.write(tmp_path / study.index, review.INDEX, index)
    catalog = review.cases(tmp_path / study.index, weights, study)
    for reader in review.votes.READERS:
        folder = tmp_path / reader
        folder.mkdir()
        assignments = review.randomize(catalog, reader, study)
        assert len(assignments) == 288 and len({k for j, k, p in assignments}) == 288
        for e in trial.NAMES:
            for a in study.alternatives:
                assert sum(p for j, k, p in assignments if k[:2] == (e, a)) == 6
        rows = []
        for j, (e, a, i), pos in assignments:
            prefer = a == "all" or (a == "preset" and e != "rust")
            rows.append(
                [j, review.render.SHADES[e], review.OPTIONS[pos if prefer else 1 - pos]]
            )
        review.write(folder / "ratings.csv", review.FORM, rows)
    review.collect(tmp_path, tmp_path, tmp_path, study)
    answer = review.evaluate(tmp_path, study)
    assert answer["ballots"] == 864
    assert answer["preferences"]["all"]["preferred"]
    assert not answer["preferences"]["preset"]["preferred"]
    assert "preferred" not in answer["preferences"]["direct"]
