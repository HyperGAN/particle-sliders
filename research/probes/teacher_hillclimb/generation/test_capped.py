"""The 24-render comparison uses earlier captions and fresh noise in every draw."""

import numpy as np
import pytest

from . import render

pytestmark = pytest.mark.research


def test_balanced_subjects_with_independent_noise():
    rows = np.array(render.capped_sources()).reshape(48, 6, 4)
    assert np.all(rows % 4 == np.arange(4))
    assert all(len(set(group.flat)) == 24 for group in rows)
    assert len(set(rows.flat)) < rows.size
    jobs = list(render.requests("capped", ("sepia",)))
    assert len(jobs) == 48 * 24
    for j, (i, e, k) in enumerate(jobs):
        assert render.seed(i) == 2420000 + j
        assert render.side(i) == 384
        old = render.FOLDS["sepia"][rows.flat[j]]
        assert render.prompt(i, e, k) == render.prompt(old, e, k)
        assert render.seed(i) != render.seed(old)
    with pytest.raises(ValueError):
        list(render.requests("capped", ("cyan",)))
