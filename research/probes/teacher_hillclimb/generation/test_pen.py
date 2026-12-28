import csv
from pathlib import Path

import numpy as np
import pytest

from .. import archive
from . import lines, pen_readout, pen_review, pen_trial, simulate

pytestmark = pytest.mark.research


def test_reflected_average_ranks_and_ties():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(16, 21))
    for radius in [1, 3, 8]:
        pad = np.pad(a, radius, mode="reflect")
        s = 2 * radius + 1
        check = np.array(
            [[pad[i : i + s, j : j + s].mean() for j in range(21)] for i in range(16)]
        )
        np.testing.assert_allclose(lines.blur(a, radius), check, atol=1.0e-14)
    v = np.array([2, 0, 2, 1])
    np.testing.assert_array_equal(lines.percentile(v), [0.75, 0.125, 0.75, 0.375])
    blank = np.ones((22, 24, 3)) * 0.42
    for tip in lines.TIPS:
        assert (lines.ranks(blank, tip) == 0.5).all()
    blank[:, 10] = 0.0
    assert lines.ranks(blank, "fine")[15, 10] < 0.05


def test_interpolation_is_an_rgb_difference_and_exactly_off():
    rng = np.random.default_rng(3)
    image = rng.random((17, 21, 3))
    colors = rng.random((10, 3))
    q = rng.uniform(size=image.shape[:2])
    q[0, :10] = lines.KNOTS
    x = lines.fields(image, q)
    w = lines.weight(colors)
    expected = np.stack([np.interp(q, lines.KNOTS, c) for c in colors.T], axis=-1)
    np.testing.assert_allclose(x[:, 3:].sum(1), 1)
    assert x.shape == (17 * 21, 13)
    np.testing.assert_array_equal(lines.apply(image, x, w, 0), image)
    np.testing.assert_allclose(lines.apply(image, x, w, 0.5), 0.5 * (image + expected))
    np.testing.assert_allclose(lines.apply(image, x, w), expected)
    with pytest.raises(ValueError, match="invalid stroke"):
        lines.apply(image, x[::-1], w)
    with pytest.raises(ValueError, match="invalid stroke"):
        lines.apply(image, x, w, np.nan)
    with pytest.raises(ValueError, match="bad rank"):
        lines.fields(image, -q)


@pytest.mark.parametrize("kind", lines.CURVES)
def test_shifted_positives_cannot_change_a_histogram_transfer(kind):
    rng = np.random.default_rng(7)
    profiles = np.stack([lines.profile(rng.random((16, 30, 3))) for _ in range(16)])
    orig = lines.curve(profiles, kind)
    assert orig.shape == (10, 3)
    np.testing.assert_array_equal(
        orig, lines.curve(profiles[rng.permutation(16)], kind)
    )
    if kind != "strokes":
        np.testing.assert_allclose(
            lines.curve(profiles * 0.5, kind), orig * 0.5, atol=1.0e-12
        )
    with pytest.raises(ValueError, match="invalid tone"):
        lines.curve(profiles[:15], kind)


def test_learning_control_and_cheap_projection_use_the_same_moments():
    rng = np.random.default_rng(0)
    x = rng.random((16, 4096, 13))
    matrix = rng.random((13, 3))
    y = x @ matrix
    g, h = lines.observations(x, y)
    np.testing.assert_allclose(
        lines.ridge(g, h), lines.ridge(g, g @ matrix), atol=1.0e-12
    )
    a, b, r = lines.lesson(x, y)
    np.testing.assert_allclose(b, a @ matrix)
    assert lines.digest(a, b) == r["digest"] and r["scale"] == 0.25


def test_separate_ink_orders_and_receipts():
    source = simulate.DATA
    examples = []
    for block, expected in [("first", 6), ("second", 4)]:
        chosen = lines.choices(source, block)
        common = set(dict(chosen["wide"]))
        assert common == set(dict(chosen["balanced"])) == set(dict(chosen["first"]))
        assert len(common) == 16
        assert len(set(chosen["wide"]) - set(chosen["balanced"])) == expected
        examples.append(common)
    assert examples[0].isdisjoint(examples[1])
    frozen = pen_trial.locked(source, pen_trial.DEV)
    cheap = pen_trial.baseline(frozen, pen_trial.DEV, source)
    assert cheap == archive.read(source / "pen-dev-ridge.json")
    groups = pen_review.catalog(source, pen_trial.DEV)
    assert sum(map(len, groups.values())) == 24 * 17
    ids = [pen_review.shuffled(groups, pen_trial.DEV, reader) for reader in "ab"]
    assert ids[0] != ids[1]
    assert all(set(dict(v).values()) == set(groups) for v in ids)


def test_double_scoring_the_same_subject_does_not_double_the_sample():
    x = np.tile([2, 1, 1], (64, 3, 1))
    x[0, 0, 0] = 1
    x[0, 1, 1] = 0
    x[0, 2, 2] = 0
    x[1, 1, 1] = -1
    accepted, score = pen_readout.decisions(x)
    # Each attribute has a majority on subject 0. No reader approves all three.
    assert not accepted[0] and accepted[1] and score["joint"] == 63
    assert score["clear_majority"] == 64 and score["unknown"] == 1
    assert score["unanimous"] == 62
    assert score["groups"] == [15, 16, 16, 16]
    for invalid in ([3, 1, 1], [0, 2, 1], [2, 0, 2]):
        with pytest.raises(ValueError, match="bad ink"):
            pen_review.valid(invalid)


def test_ink_selector_tie_breaks_are_fixed():
    def record(a, b, p):
        return {"individual": [a, b], "failed_preservation": p}

    d = {
        "a": record(22, 19, 0),
        "b": record(20, 20, 0),
        "c": record(21, 20, 1),
        "d": record(21, 20, 0),
        "e": record(20, 21, 0),
    }
    for i, a in enumerate("abcdd", 1):
        assert pen_review.select(d, list(d)[:i]) == a


def test_separate_ink_controls_and_confidence_intervals():
    arms = ("wide", *pen_readout.RIDGE, *pen_readout.CONTROL, *pen_readout.BENCHMARKS)
    v = {a: np.tile([0, 1, 1], (64, 3, 1)) for a in arms}
    for a in ("wide", "wide-ridge"):
        v[a][:, :, :] = [2, 1, 1]
    result = pen_readout.evaluate(v)
    assert result["added_value"] and result["better_than_raw"]
    assert result["ridge"]["within_five_points"]
    v["authored"][:] = v["wide"]
    v["wide-ridge"][:36] = [0, 1, 1]
    z = pen_readout.evaluate(v)
    assert not z["added_value"] and z["better_than_raw"]
    assert not z["ridge"]["within_five_points"]
    v["mono"][:3] = [2, 1, 1]
    assert not pen_readout.evaluate(v)["better_than_raw"]
    v["mono"][:] = [0, 1, 1]
    v["wide"][::4][:9] = [0, 1, 1]
    assert not pen_readout.evaluate(v)["wide_useful"]


def test_reject_an_altered_assessment_index(tmp_path: Path):
    p = "pen-dev-index.csv"
    with (tmp_path / p).open("w") as out:
        csv.writer(out).writerow(pen_review.INDEX)
    with pytest.raises(ValueError, match="changed ink pairs"):
        pen_review.catalog(tmp_path, pen_trial.DEV)


def test_failed_first_fit_is_a_miss_without_retry_or_substitute(tmp_path, monkeypatch):
    attempts = []

    def broken(*args, **kwargs):
        attempts.append(kwargs["seed"])
        raise FloatingPointError("invalid output")

    weights, reason = pen_trial.first_fit(broken, None, None, 10, {})
    assert weights is None and reason == "FloatingPointError" and attempts == [10]
    assert pen_trial.first_fit(lambda *a, **k: None, None, None, 10, {}) == (
        None,
        "invalid export",
    )
    unavailable = np.full((64, 3, 3), -1)
    mask, report = pen_readout.decisions(unavailable)
    assert not mask.any() and report["joint"] == 0 and report["unknown"] == 192
    path = tmp_path / pen_trial.WEIGHTS
    pen_trial.study.dump(
        path,
        {
            "source": pen_trial.FROZEN[pen_trial.TEST],
            "weights": {"wide": None},
            "failed": {"wide": reason},
        },
    )
    monkeypatch.setattr(pen_trial, "WEIGHT_HASH", archive.digest(path.read_bytes()))
    assert pen_trial.exports(tmp_path)["failed"] == {"wide": reason}
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="changed ink weights"):
        pen_trial.exports(tmp_path)
