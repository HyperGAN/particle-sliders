"""Tie the spatial control, the public collector and the frozen predictions together."""

from dataclasses import replace

import numpy as np
import pytest

from .. import pixels, study
from . import agreement, collect, region, region_game, region_readout, simulate, stream

pytestmark = pytest.mark.research


def test_operators_use_disjoint_regions_and_cover_each_half():
    y, x = pixels.drawing(2, 1, 9)
    hot = y[:, 0] > 0.5
    rim = x[:, 5] > 0
    ghost = x[:, 11] > 0
    masks = (hot & ~rim, rim, ghost, ~hot & ~ghost)
    for e, mask in zip(region.EFFECTS, masks, strict=True):
        primary = x @ region.goal(e)
        partner = x @ region.goal(region.other(e))
        assert mask.any() and region.other(region.other(e)) == e
        assert not np.any((primary > 1e-10) & (partner > 1e-10))
        np.testing.assert_array_equal((primary > 1e-10).any(1), mask)
        assert (y + 1.1 * 1.04 * primary <= 1).all()
        assert (np.abs(primary[~mask]) < 1.0e-12).all()


def test_missing_signal_counts_as_a_miss_and_wrong_region_is_checked():
    gram = region_game.heldout(simulate.DATA)
    w = region.goal("rim")
    z = np.zeros_like(gram)
    assert region_game.score([gram, gram], "rim", w)[:4] == [1, 1, 1, 0]
    assert region_game.score([gram, z], "rim", w)[:4] == [1, 0, 0, 0]
    assert region_game.score([gram, z], "interior", w)[:4] == [0, 0, 0, 1]
    assert not any(region_game.score([z, z], "rim", None))


def test_no_new_estimate_consults_an_unpaid_option():
    bank = region.photos(simulate.DATA)
    t = region.draw(bank, "rare", "background", 957003)
    mask = stream.purchase(t, t.menu, 24)
    assert len(np.unique(t.indices)) == 32
    assert np.array_equal(np.bincount(t.menu.frame), [8] * 4)

    def compare(task):
        return list(region.choices(task, mask, study.locked()[1], agreement.ranks()[1]))

    before = compare(t)
    paid = np.zeros_like(t.menu.valid)
    paid[: len(mask)] = mask
    eligible = paid & t.menu.valid
    shuffled = region.seen(t, mask, "shuffle")
    np.testing.assert_array_equal(
        np.sort(t.menu.review[eligible]), np.sort(shuffled.review[eligible])
    )
    assert not shuffled.review[~eligible].any()
    hidden = replace(
        t.menu,
        review=np.where(paid, t.menu.review, np.nan),
        valid=np.where(paid, t.menu.valid, ~t.menu.valid),
    )
    coef = t.coef.copy()
    coef[~paid] = np.nan
    g = t.gram.copy()
    g[len(mask) :] = np.nan
    after = compare(replace(t, menu=hidden, coef=coef, gram=g, correct=~t.correct))
    for a, b in zip(before, after, strict=True):
        assert (a[0], a[2], a[4]) == (b[0], b[2], b[4])
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(a[3], b[3])
    for j in range(1, 4):
        np.testing.assert_array_equal(before[0][1], before[j][1])
    assert before[2][2] == before[3][2]


def test_public_priority_and_scale_match_real_pixels():
    bank = region.photos(simulate.DATA)
    seed = 952016
    t = region.draw(bank, "common", "displaced", seed)
    fields = [pixels.drawing(0, i % 4, i)[1] for i in range(32)]
    t = replace(t, gram=np.stack([x.T @ x for x in fields]))
    mask = stream.purchase(t, t.menu, 24)
    expected = list(region.choices(t, mask, study.locked()[1], agreement.ranks()[1]))[3]

    def start(i):
        return collect.Neutral(int(t.menu.frame[i]), 0.0, 0, fields[i])

    def edit(i, k):
        if t.menu.valid[i, k]:
            return collect.Edit(
                t.menu.on[i, k],
                int(t.menu.review[i, k] * 2),
                t.menu.quality[i, k],
                t.menu.matched[i, k],
                fields[i] @ t.coef[i, k],
            )
        return None

    r = stream.run(start, edit, seed=seed, prefer_review=True, scale_on_direction=True)
    assert (
        expected[0] == "six"
        and r.starts == len(mask)
        and r.renders == r.starts + mask.sum()
    )
    assert r.direction == tuple(divmod(i, 6) for i in expected[2])
    assert r.chosen == tuple(divmod(i, 6) for i in expected[1])
    np.testing.assert_allclose(r.common, expected[3], atol=1e-9, rtol=0)
    with pytest.raises(ValueError, match="direction controls"):
        stream.run(start, edit, seed=seed, prefer_review=1)


def test_cost_and_outcome_ledger_and_controls(tmp_path):
    design = [item for i in range(20) for item in region_game.tasks(i)]
    assert design == list(region_game.tasks()) and len(set(design)) == 160
    (tmp_path / region_game.PLAN).write_text("unbound")
    with pytest.raises(ValueError, match="changed plan"):
        next(region_game.checked(tmp_path))
    quality = np.ones((8, 20, 6), dtype=int)
    quality[:, :, 3] = 0
    data = {a: quality.copy() for a in region.ARMS}
    for arm in ("top", "coarse", "shuffle"):
        data[arm][:, :4, 2] = 0
    report = region_readout.report(data)
    assert report["valid"] and report["passes"] and report["reader_credited"]
    assert region_readout.compare(data, data)["passes"]
    data["six"][3, 1, 3] = 1
    assert not region_readout.report(data)["passes"]
    data["clean"][2, :2, 2] = 0
    assert not region_readout.report(data)["valid"]


def test_quick_replays_require_their_own_release(monkeypatch):
    from . import __main__ as quick

    called = []
    monkeypatch.setattr(quick, "prints", lambda: called.append("print"))
    monkeypatch.setattr(quick, "location", lambda: called.append("place"))
    quick.main(["--prints"])
    quick.main(["--location", "--release", "0.20.1"])
    assert called == ["print", "place"]
    for args in (
        ["--location", "--release", "0.20.0"],
        ["--prints", "--release", "0.20.1"],
        ["--prints", "--location"],
    ):
        with pytest.raises(SystemExit):
            quick.main(args)


def test_compare_the_same_draw_for_each_effect(tmp_path):
    from . import geometry, region_replay, stock

    (tmp_path / geometry.FILE).write_bytes((simulate.DATA / geometry.FILE).read_bytes())
    records, exports = [], []
    for c, e, seed in region_game.tasks():
        if c != "common" or seed % 1000 != 19:
            continue
        for arm in region_replay.METHODS:
            head = [c, e, seed, arm, 16, "test"]
            w = region.goal(e if arm != "shuffle" else region.other(e))
            boards = (region.drawings(seed), region_game.heldout(tmp_path))
            records.append([*head, *region_game.score(boards, e, w)])
            exports.append([*head, *w.ravel()])

    def save():
        region_readout.write(
            tmp_path / "region.csv", [*stock.HEAD, *region_game.METRICS], records
        )

    save()
    region_readout.write(tmp_path / "region-weights.csv", stock.WEIGHTS, exports)
    rows = region_replay.examples(tmp_path, "common", 19)
    assert [e for e, _, _ in rows] == list(region.EFFECTS)
    for _, _, fits in rows:
        assert [(s[2], s[3]) for _, s in fits] == [(1, 0), (1, 0), (0, 1)]
    assert region_replay.illustration(rows, "common").mode == "RGB"
    with pytest.raises(ValueError, match="incomplete illustration"):
        region_replay.examples(tmp_path, "rare", 19)
    records[1][-1] += 1
    save()
    with pytest.raises(ValueError, match="different score"):
        region_replay.examples(tmp_path, "common", 19)
