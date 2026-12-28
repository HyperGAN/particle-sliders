from dataclasses import asdict

import numpy as np
import pytest

from .. import archive, pixels
from . import collection_search as c
from . import color, marginal, positive, simulate, standards
from .test_positive import tinted

pytestmark = pytest.mark.research


def test_price_prefix_clear_only_and_no_zero_filling():
    calls = []

    def get(i):
        calls.append(i)
        if i in (0, 4, 15):
            return tinted()
        return None if i < 7 else tinted(-1)

    rule = c.Rule(16, "trim10", 0.5)
    out = c.collect("cyan", get, rule)
    assert out.renders == 16 and calls == list(range(16))
    assert out.measurements == (3, 3)
    assert out.apply(tinted()).shape == tinted().shape
    good = positive.read_one(tinted(), "cyan")
    other = {"grade": 2, "bands": [good["bands"][0], None]}
    short = c.estimate([good, good, other] + [None] * 13, rule)
    assert short.weight is None and short.measurements == (3, 2)
    with pytest.raises(ValueError, match="purchase count"):
        c.estimate([good] * 17, rule)


def test_trimming_across_channels_then_shrinking_preserves_midpoint():
    rng = np.random.default_rng(121)
    a, b = [rng.uniform(-0.1, 0.1, (n, 3)) for n in (11, 12)]
    items = [{"grade": 2, "bands": [x, y]} for x, y in zip([*a, None], b, strict=True)]
    items += [{"grade": 1, "bands": [np.ones(3)] * 2}] * 4
    rule = c.Rule(16, "trim25", 0.75)
    out = c.estimate(items, rule)
    assert out.measurements == (11, 12)
    folded = np.stack(
        [color.chroma(np.sort(x, axis=0)[k:-k].mean(0)) for x, k in ((a, 2), (b, 3))]
    )
    np.testing.assert_allclose(
        out.weight, color.curve(folded * 0.75 + folded.mean(0) * 0.25), atol=1e-15
    )


def test_same_median_as_old_inference_and_scalar_checks():
    data = simulate.DATA
    goals = standards.standards(data)
    gram = standards.bank(archive.read(data / "color-test.json"), "test")
    for dev in (True, False):
        for b, e, pool in positive.catalog(data, dev):
            rows = [pool[job] for job in positive.jobs(b, e, "suffix")]
            old = positive.estimate([[(2, r)] for r in rows])
            w = c.estimate(rows, c.ORIGINAL).weight
            np.testing.assert_array_equal(old["weight"], w)
            np.testing.assert_array_equal(w, c.estimate(rows[::-1], c.ORIGINAL).weight)
            other = next(x for x in marginal.TINTS if x != e)
            success, wrong, counts = c.fast_scores(
                gram, goals, e, [w, goals[other], None]
            )
            expected = color.summary(
                pixels.passing(*pixels.readings(gram, w, goals[e]))
            )
            assert success.tolist() == [expected["working"], False, False]
            assert wrong.tolist() == [
                bool(standards.wrong(gram, goals, e, w)),
                True,
                False,
            ]
            assert counts[0] == expected["passing"] and counts[-1] == 0


def test_search_tie_break_rejects_wrong_print_and_limits_worst_tint_loss():
    counts = np.zeros((len(c.GRID), 2, 3), dtype=int)
    counts[c.GRID.index(c.ORIGINAL), :, 0] = 768
    counts[-1, :, 0] = 728
    counts[0, :, 0] = 765
    counts[0, 1, 1] = 1
    counts[1, :, 0] = [704, 768]
    counts[2, :, 0] = [705, 710]
    counts[3, :, 0] = [705, 710]
    assert c.choose(counts) == c.GRID[2]
    counts[3, :, 2] = [1, 1]
    assert c.choose(counts) == c.GRID[3]
    counts[3, 0, 0] = 704
    assert c.choose(counts) == c.GRID[2]
    counts[2, 0, 0] = 704
    assert c.choose(counts) == c.GRID[-1]
    counts[:, :, 1] = 1
    with pytest.raises(ValueError, match="no eligible"):
        c.choose(counts)


def test_saved_search_has_36_rules_and_cannot_change_after_lock(tmp_path):
    data = simulate.DATA
    record = archive.read(data / c.FILE)
    assert c.locked() == c.Rule(32, "trim25", 1)
    assert record["challenger"] == asdict(c.locked())
    assert len(record["grid"]) == len(c.GRID) == 36
    (tmp_path / c.FILE).write_bytes((data / c.FILE).read_bytes() + b" ")
    with pytest.raises(ValueError, match="changed print search"):
        c.locked(tmp_path)
