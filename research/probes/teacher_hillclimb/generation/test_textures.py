from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from . import textures as t

pytestmark = pytest.mark.research


def test_independent_neutral_design_uses_no_positives_and_no_task_filter(monkeypatch):
    def reject(*args):
        raise AssertionError("no ideal color effects or images in design")

    monkeypatch.setattr(t.pixels, "filters", reject)
    monkeypatch.setattr(t.render, "load", reject)
    result = t.design(t.simulate.DATA)
    assert result == t.archive.read(t.simulate.DATA / t.LOCK)
    assert len(t.POOL) == 375
    trace = result["trace"]
    for before, after in pairwise(trace):
        assert max(before["scores"]) > max(after["scores"])
        assert (
            sum(a != b for a, b in zip(before["ids"], after["ids"], strict=True)) == 1
        )
    assert max(trace[-1]["scores"]) < min(
        max(result[k]) for k in ("drawing_reference", "photo_reference")
    )
    assert t.locked().shape == (16, 64 * 64, 13)


def test_pixel_evidence_is_required(tmp_path: Path):
    record = t.archive.read(t.simulate.DATA / t.LOCK)
    (tmp_path / t.DEV).write_bytes((t.simulate.DATA / t.DEV).read_bytes())
    record["pixel_sha256"] = "a" * 64
    t.study.dump(tmp_path / t.LOCK, record)
    with pytest.raises(ValueError, match="neutral design"):
        t.locked(tmp_path)


def test_amplification_is_whitened_response_energy():
    x = t.locked()
    h = t.moments(x).mean(0)
    g = t.moments(x[:2])
    r = np.linalg.cholesky(h + t.EPS * np.eye(13))
    expected = ((x[:2] @ np.linalg.inv(r.T)) ** 2).sum((1, 2)) / 13
    np.testing.assert_allclose(t.objectives(h, g), expected)
    np.testing.assert_allclose(
        t.objectives(np.stack([h, h]), g), np.stack([expected, expected])
    )
