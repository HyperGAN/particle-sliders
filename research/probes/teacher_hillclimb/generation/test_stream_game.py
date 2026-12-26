"""Stream controls always use the same 16 examples, scale and test banks."""

import numpy as np
import pytest

from . import middle, simulate, stock
from . import stream_game as sg

pytestmark = pytest.mark.research


def test_paired_selection_including_controls(monkeypatch):
    key = next(middle.tasks(True))
    monkeypatch.setattr(sg, "tasks", lambda shard=None: [key])
    draws = list(sg.trials(simulate.DATA))
    assert len(draws) == 13
    cases = {h[3]: (t, s, w, rec) for (t, h, s, w), rec in draws}
    assert tuple(cases) == (*sg.TARGETED, *sg.COARSE)
    for k, (t, s, w, rec) in cases.items():
        assert rec[:3] == list(key)
        assert np.array_equal(t.gram, cases["clean"][0].gram)
        assert np.array_equal(s, np.arange(rec[4]))
        assert len(w) == rec[4]
        assert rec[4] == 16 and np.all(w == w[0])
        if k.endswith("all"):
            assert len(rec[8].split()) == 16
        elif k != "clean":
            assert len(rec[8].split()) == 6
        if "stopped" in k:
            assert (
                rec[6] >= 24 and rec[7] == 2 * rec[6] or rec[6] == 32 and rec[7] >= 64
            )
    for selected, all_variants in [
        ("stopped", ("stopped_all", "random")),
        ("ten", ("ten_all",)),
        ("full", ("full_all",)),
        ("coarse_ten", ("coarse_ten_all",)),
        ("coarse_stopped", ("coarse_stopped_all",)),
    ]:
        ref = cases[selected][-1]
        for arm in all_variants:
            other = cases[arm][-1]
            assert other[4:8] == ref[4:8]
            assert not set(ref[8].split()) - set(
                cases[selected + "_all"][-1][8].split()
            )
    assert cases["full"][-1][7] == 96 and cases["ten"][-1][7] == 74
    for name in ("all", "random"):
        key2 = "stopped_all" if name == "all" else name
        assert set(cases[key2][-1][8].split()) <= set(
            cases["stopped_all"][-1][8].split()
        )
    for job, _ in draws:
        assert len(job[2]) == 16
        assert (
            len(
                sg.texture_game.teaching(
                    sg.textures.locked(simulate.DATA), job[0], job[2], job[3]
                )
            )
            == 2
        )


def test_shards_and_repeated_residuals(monkeypatch):
    keys = list(sg.tasks())
    assert len(set(keys)) == 320
    assert keys == [r for i in range(stock.SHARDS) for r in sg.tasks(i)]
    assert not set(keys) & set(middle.tasks(True))
    key = next(middle.tasks(True))
    monkeypatch.setattr(sg, "tasks", lambda shard=None: [key])
    job, _ = next(sg.trials(simulate.DATA))
    history = {key[1]: (np.ones((80, 3)), np.zeros((80, 3, 13, 3)))}
    assert sg.predictions(job, job[0].test, history) == [1, 24]
    history[key[1]][1][:] = 1.0e3
    assert sg.predictions(job, job[0].test, history) == [1, 0]
    assert sg.predictions(
        (*job[:2], job[2][:12], job[3][:12]), job[0].test, history
    ) == [0, 0]
