"""Recreate the archival split and all target identities without private images."""

import numpy as np
import pytest

from . import moonprint as m

pytestmark = pytest.mark.research


def test_published_plan_and_seed_pairs():
    plan = m.checked(m.simulate.DATA)
    assert (plan["eligible_ids"], plan["unselected_ids_seen_in_original_pool"]) == (
        68,
        36,
    )
    designs = list(m.design(m.simulate.DATA))
    assert len(designs) == 8 and len({c.selection for c in designs}) == 1
    for case in designs:
        assert case.complete
        assert list(case.attempts()) == [
            ("fast", None),
            *(("stock", s) for s in (900000, 900001, 900002)),
        ]


def test_selection_uses_distinct_scenes_and_rejects_duplicate_pixels_or_seeds():
    def row(i):
        return {
            "scene": i,
            "seed": 100 + i,
            "neutral": {"sha256": str(i)},
            "options": [{"image": {"sha256": "edit" + str(i)}}],
        }

    records = {
        v: [row(0), row(99), *(row(k) for k in range(16 + 16 * j, 32 + 16 * j))]
        for j, v in enumerate(m.POOLS)
    }
    records["cyanotype"] = [row(i) for i in range(16)]
    pairs = [[i + 1, 1] for i in range(16)]
    plan = m.select(records, pairs)
    assert plan["test"] == [[v, k] for k in range(3, 19) for v in m.POOLS]
    item = records["prismatic"][2]
    item["seed"] = 100
    with pytest.raises(ValueError, match="overlapping"):
        m.select(records, pairs)
    item["seed"] = 116
    item["neutral"]["sha256"] = "edit0"
    with pytest.raises(ValueError, match="overlapping"):
        m.select(records, pairs)


def test_training_uses_no_held_out_examples_or_reference_for_observed_targets(
    monkeypatch, tmp_path
):
    rng = np.random.default_rng(932)
    source = m.simulate.DATA
    pairs = m.training(source)
    allowed = {("cyanotype", i, v) for i, k in pairs for v in (None, k)}
    used = []

    def load(v, i, k=None):
        assert (v, i, k) in allowed
        used.append((v, i, k))
        return rng.random((64, 64, 3))

    def fake_game(x, y, width, seed, **kwargs):
        assert (
            width == 4
            and seed in m.SEEDS
            and kwargs == {"release": "0.20.0", "steps": 192, "lr": 0.005}
        )
        return m.color.linear(x, y)

    monkeypatch.setattr(m, "private", lambda root, source: (m.checked(source), load))
    m.fit(tmp_path, source, None, fake_game)
    assert set(used) == allowed and len(used) == 32
    cases = m.decoder.validated([tmp_path / m.PARAMETERS], m.design(source))
    assert len(cases) == 32
    for k in range(0, len(cases), 4):
        assert all(np.array_equal(w, cases[k][-1]) for *_, w in cases[k : k + 4])
    x, y = rng.random((2, 16, 16, 3))
    assert np.array_equal(m.target(x, y, "mean_neutral"), m.target(x, x, "mean"))
    with pytest.raises(ValueError, match="unexpected"):
        m.target(x, y, "exact")
