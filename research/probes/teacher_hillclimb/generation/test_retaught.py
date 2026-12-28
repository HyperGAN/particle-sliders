import numpy as np
import pytest

from .. import pixels
from . import combined, retaught, simulate, stock
from . import retaught_readout as report

pytestmark = pytest.mark.research


def test_full_pixels_reproduce_the_original_ridge_solution():
    for task in list(stock.tasks())[::120]:
        for (t, head, scenes, coef), ids, paid in combined.candidates([task]):
            if head[3] == "clean" or len(scenes) < 16:
                continue
            x, y = stock.training(t, scenes, coef)
            w = retaught.ridge(x, y)
            expected = pixels.fit(t.gram[scenes], coef)
            np.testing.assert_allclose(w, expected, rtol=0, atol=1e-9)
            with pytest.raises(ValueError, match="16 complete"):
                retaught.ridge(x[:-1], y[:-1])
            y[0, 0, 0] = np.nan
            with pytest.raises(ValueError, match="16 complete"):
                retaught.ridge(x, y)


def test_the_new_demonstrations_start_with_the_exact_old_selection():
    original = iter(retaught.ordered(simulate.DATA, shard=0))
    lessons = iter(retaught.jobs(simulate.DATA, shard=0))
    for _ in range(3):
        ((t, old, _, _), entry, fast) = next(original)
        (task, head, scenes, coef), row, drawings = next(lessons)
        assert old[:5] == head[:5]
        assert old[5] == row[-1] and old[5] != head[5]
        assert int(row[-3]) == fast
        assert list(map(str, entry.record())) == row[7:17]
        assert t.seed == task.seed
        np.testing.assert_array_equal(drawings, t.test)
        if len(scenes) == 16:
            np.testing.assert_array_equal(coef[0], entry.weight)
            assert len(set(task.fields)) == 16
        else:
            assert entry.weight is coef is None


def test_no_individual_credit_for_a_tied_pilot_or_an_empty_contrast():
    # The first five of 1000 draws are genuine wins. One vote is a tie.
    n = 10, 100
    flags = np.zeros(n, dtype=int)
    flags[0, :5] = 1
    data = {}
    ledger = {}
    for a in report.NAMES:
        x = flags if a == "agreement" else np.zeros_like(flags)
        data[a] = np.stack([x, x, x, x * 0], axis=-1)
        ledger[a] = [{"direct": int(v), "pilot": int(v)} for v in x.ravel()]
    results = report.forecast(data, ledger)
    compare = results["direct"]["tests"]
    assert compare["agreement/balanced"]["individual"]
    assert not compare["breadth/balanced"]["individual"]
    assert not results["pilot"]["tests"]["agreement/balanced"]["individual"]
    assert results["pilot"]["tests"]["agreement/balanced"]["changed"] == 5
