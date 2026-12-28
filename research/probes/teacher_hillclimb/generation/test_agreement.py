"""Verify cross-scene comparison using complete pixel pairs and blinded future cells."""

from dataclasses import replace

import numpy as np
import pytest

from .. import pixels, study
from ..policy import COUNT
from . import agreement as a
from . import breadth, replay
from . import simulate as s

pytestmark = pytest.mark.research


def test_cross_product_matches_images_and_leaves_out_both_siblings():
    t = s.draw("prismatic", "scarce", 163, 48)
    plan = breadth.locked()
    rule = study.locked()[1]
    ids, mask = breadth.collect(t.menu, plan, rule, t.seed)
    rows, cols = np.nonzero(mask & t.menu.valid[: len(mask)])
    observed = t.coef[rows, cols]
    features = np.stack(
        [pixels.drawing(0, t.menu.frame[i], t.indices[i])[1] for i in rows]
    )
    changes = features @ observed
    gram = t.gram[: len(mask)]
    np.testing.assert_allclose(features.transpose(0, 2, 1) @ features, gram[rows])
    cross = features.transpose(0, 2, 1) @ changes
    np.testing.assert_allclose(cross, gram[rows] @ observed, atol=1e-9)
    got = a.paid(breadth.prefix(t.menu, len(mask)), mask, gram, cross, rule)
    np.testing.assert_allclose(a.prepare(t, plan, rule).gaps, got.gaps, atol=1e-9)
    eligible = np.isin(rows * 6 + cols, ids)
    assert eligible.sum() == COUNT
    first = next(j for j, i in enumerate(rows) if eligible[j] and (rows == i).sum() > 1)
    sibling = next(j for j, i in enumerate(rows) if i == rows[first] and j != first)
    x = a.gaps(gram, rows, cross, eligible)
    cross[first] *= -10
    y = a.gaps(gram, rows, cross, eligible)
    np.testing.assert_allclose(x[sibling], y[sibling])
    assert np.linalg.norm(x[rows != rows[first]] - y[rows != rows[first]]) > 0


def test_no_unseen_inputs_and_no_zero_norm_failures():
    t = s.draw("cyanotype", "null", 144, 48)
    plan = breadth.locked()
    rule = study.locked()[1]
    _, mask = breadth.collect(t.menu, plan, rule, t.seed)
    paid = np.zeros_like(t.menu.valid)
    paid[: len(mask)] = mask
    changed = t.coef.copy()
    changed[~(paid & t.menu.valid)] = np.nan
    expected = a.prepare(t, plan, rule)
    other = a.prepare(replace(t, coef=changed), plan, rule)
    np.testing.assert_array_equal(expected.gaps, other.gaps)
    zeros = a.prepare(replace(t, coef=np.zeros_like(t.coef)), plan, rule)
    assert np.isfinite(zeros.gaps).all()
    np.testing.assert_array_equal(expected.pick(a.Rank()), zeros.pick(a.Rank()))


def test_saved_image_replay():
    from ..archive import read

    rows = replay.run()
    assert rows == read(s.DATA / "replay.json")
    assert sum(x["renders"] for x in rows["pools"].values()) == 733
    assert sum(x["three"]["filled"] for x in rows["pools"].values()) == 1536


def test_two_readers_and_direction_ablation_from_saved_rows():
    import csv

    from ..archive import read
    from . import ablate

    with (s.DATA / "ablation.csv").open() as f:
        extra = list(csv.DictReader(f))
    for which in ("test", "coarse"):
        with (s.DATA / f"agreement-{which}.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert a.summarize(rows) == read(s.DATA / f"agreement-{which}.json")
        addon = [dict(r, arm="ablation") for r in extra if r["reader"] == which]
        packed = []
        for start, row in zip(range(0, len(rows), len(a.ARMS)), addon, strict=True):
            for r in (*rows[start : start + len(a.ARMS)], row):
                packed.append(
                    [
                        r["condition"],
                        r["effect"],
                        int(r["seed"]),
                        r["arm"],
                        *(int(r[k]) for k in s.METRICS),
                    ]
                )
        assert ablate.measure(packed) == read(s.DATA / "ablation.json")[which]
        with pytest.raises(ValueError):
            ablate.measure(packed[:-1])
        # Replay one complete group of decisions directly from the draws.
        from itertools import islice

        assert packed[:6] == list(islice(ablate.rows(which == "coarse"), 6))
