"""Protocol checks with synthetic measurements only."""

import numpy as np
import pytest

from .. import study
from . import menu, palette, prints, render, retry

pytestmark = pytest.mark.research


def test_render_cost_and_roles():
    assert len(set(render.SCENES + render.EXTRA)) == 168
    jobs = list(render.requests("dev", ("off", *palette.PRINTS)))
    assert len(jobs) == 304
    for b in prints.BLOCKS:
        records = prints.jobs(b)
        assert len(set(records)) == len(records) == 512 + {"first": 33, "second": 36}[b]
        assert all(render.side(i) == 384 for i, _, _ in records)
        for e in palette.PRINTS:
            order = retry.schedule(32, prints.seed(b, e))
            for j, i in enumerate(prints.indices(b)):
                assert all((i, e, a) in records for a in order[j, :2])
                assert all((i, e, a) in records for a in prints.DESCRIPTIONS)
        jobs.extend(records)
    for fold in ("cal", "test"):
        jobs.extend(render.requests(fold, ("off",)))
    assert len(jobs) == len(set(jobs)) == 1416 + 69


def tones():
    y = np.linspace(0, 1, 64)
    x = np.tile(y, (64, 1))[..., None]
    neutral = np.clip(
        x + np.sin(np.arange(64) * 1.2)[:, None, None] * [0.25, -0.08, 0.14], 0, 1
    )
    return neutral, np.repeat(x, 3, axis=2)


def test_grades_layout_and_flat_control():
    neutral, silver = tones()
    off = palette.describe(neutral)
    for effect, color in zip(
        palette.PRINTS,
        ([0, 0, 0], [0.09, 0.01, -0.1], [-0.12, 0.01, 0.12]),
        strict=True,
    ):
        target = palette.describe(np.clip(silver + color, 0, 1))
        assert palette.reading(target, effect)[1] == 2
        assert all(
            palette.reading(target, other)[1] < 2
            for other in palette.PRINTS
            if other != effect
        )
        assert palette.measure(off, target, effect)[-1] == 1
        assert palette.measure(target, target, effect)[-1] == 0
        wrong = palette.describe(np.clip(silver[:, ::-1] + color, 0, 1))
        assert palette.measure(off, wrong, effect)[-1] == 0
        blank = palette.describe(np.ones_like(silver) * 0.5 + color)
        assert palette.reading(blank, effect)[1] == -1
        assert palette.measure(off, blank, effect)[-1] == 0


def test_affine_field_reduction():
    x = np.random.default_rng(42).random((384, 384, 3))
    w = np.arange(12).reshape(4, 3) / 12
    y = x @ w[:3] + w[3]
    np.testing.assert_allclose(prints.features(prints.area(x)) @ w, prints.area(y))


def fake_table(jobs):
    rows = []
    for i, e, k in jobs:
        if e == "off":
            continue
        on = 0.5 + 0.08 * k
        values = [i, e, k, 0.05, on, 0.8, 0.9, 0, 2 if k > 2 else 1, 1]
        rows.append(dict(zip(palette.HEAD, values, strict=True)))
    return rows


def test_private_render_free_replay_and_priority(tmp_path):
    dev = fake_table(render.requests("dev", palette.PRINTS))
    p = tmp_path / "scores.csv"
    palette.save(p, dev)
    assert palette.read(p) == dev
    locked = prints.optimize(dev)
    assert all(lock["best"]["actions"] == [0, 1, 5] for lock in locked.values())
    b, e = "first", "silver"
    data = fake_table(prints.jobs(b))
    book = {
        str(i): {
            "gram": np.eye(4),
            "cross": {f"{e}-{k}": np.ones((4, 3)) for k in range(6)},
        }
        for i in prints.indices(b)
    }
    cases = prints.compare(b, e, data, book, locked)
    assert tuple(cases) == prints.ARMS
    assert cases["middle"][1].sum() == 42
    assert not (cases["minimum"][1] & ~cases["middle"][1]).any()
    for name, (ids, mask) in cases.items():
        assert len(ids) == 16 and len(set(ids // 6)) == 16
        assert mask.ravel()[ids].all()
        if name in prints.DISCOUNTED:
            assert (
                64 <= len(mask) + mask.sum() <= 96
                and not (mask & ~cases["wide"][1]).any()
            )
        else:
            assert len(mask) + mask.sum() == 96
        if name in prints.WIDE:
            np.testing.assert_array_equal(mask, cases["wide"][1])
        if name in prints.VISUAL:
            assert (
                mask[:, prints.DESCRIPTIONS].all()
                and np.isin(ids % 6, prints.DESCRIPTIONS).all()
            )
        if name in prints.BASE[:6]:
            assert (mask.sum(1) == 3).all()
    assert (cases["wide"][1].sum(1) == 2).all()
    assert (cases["prefix"][0] % 6 == 5).all()
    assert (cases["suffix"][0] % 6 == 2).all()
    with pytest.raises(ValueError):
        prints.compare(b, e, data[1:], book, locked)
    # Only an absent-to-clear jump earns a full feedback reward.
    m = palette.panel(dev, render.FOLDS["dev"], e)
    panel = menu.Counter(m).buy(np.tile([0, 1, 5], (16, 1)))
    assert panel.reward(m.off, "clear").sum() == 16
    assert study.locked()[1].peers == 0


def test_new_description_cells_cannot_affect_primary_comparisons():
    b, e = "second", "cyan"
    ordinary = set(prints.extra_jobs(b))
    added = set(prints.extra_with_descriptions(b)) - ordinary
    lock = prints.optimize(fake_table(render.requests("dev", palette.PRINTS)))
    data = fake_table(prints.jobs(b))
    # Plan a deliberately incomplete extra pool with just a handful of valid images.
    book = {
        str(i): {
            "gram": np.eye(4),
            "cross": {f"{e}-{k}": np.ones((4, 3)) for k in range(6)},
        }
        for i in prints.indices(b)
    }
    baseline = prints.compare(b, e, data, book, lock)
    for r in data:
        if (r["scene"], r["effect"], r["action"]) in added:
            r.update(valid=0, on=0.0, on_grade=-1)
    masked = prints.compare(b, e, data, book, lock)
    for arm in prints.BASE + prints.WIDE + prints.DISCOUNTED:
        for old, new in zip(baseline[arm], masked[arm], strict=True):
            np.testing.assert_array_equal(old, new)
    for r in data:
        r.update(valid=0, on=0.0, on_grade=-1)
    empty = prints.compare(b, e, data, book, lock)
    assert all(len(ids) == 0 for ids, _ in empty.values())


@pytest.mark.parametrize("baseline", ("balanced", "agreement"))
def test_print_rescue_borrows_complementary_cell(baseline):
    b, e = "first", "cyan"
    lock = prints.optimize(fake_table(render.requests("dev", palette.PRINTS)))
    order = retry.schedule(32, prints.seed(b, e))
    needed = {(i, order[i, 0]) for i in range(15)}
    last = (24, order[24, 1]) if baseline == "balanced" else (21, order[21, 2])
    needed.add(last)
    data = fake_table(prints.jobs(b))
    scenes = prints.indices(b)
    for r in data:
        r["valid"] = int((scenes.index(r["scene"]), r["action"]) in needed)
    book = {
        str(i): {
            "gram": np.eye(4),
            "cross": {f"{e}-{k}": np.ones((4, 3)) for k in range(6)},
        }
        for i in scenes
    }
    cases = prints.compare(b, e, data, book, lock)
    original, _ = cases[baseline]
    new, mask = cases[baseline + "_rescue"]
    assert len(original) == 15 and len(new) == 16
    assert mask[last] and (6 * last[0] + last[1]) in new
    assert int(mask.sum()) + len(mask) == 96
    for arm, previous in prints.FALLBACKS.items():
        if previous != baseline:
            for expected, actual in zip(cases[previous], cases[arm], strict=True):
                np.testing.assert_array_equal(expected, actual)


def test_minimum_cost_keeps_every_possible_fit_and_hides_unseen_cells():
    for seed in range(64):
        rng = np.random.default_rng(seed)
        order = retry.schedule(32, seed)
        valid = rng.random(order.shape) < seed / 63
        full = valid[np.arange(32)[:, None], order[:, :2]]
        mask = prints.minimum(valid, order)
        assert 32 <= mask.sum() <= 64
        assert np.array_equal(mask[np.arange(32), order[:, 0]], np.ones(32, bool))
        assert not (mask[np.arange(32), order[:, 1]] & full[:, 0]).any()
        assert not mask[np.arange(32)[:, None], order[:, 2:]].any()
        assert min(16, int((mask & valid).any(1).sum())) == min(
            16, int(full.any(1).sum())
        )
        hidden = np.where(mask, valid, ~valid)
        np.testing.assert_array_equal(mask, prints.minimum(hidden, order))
        if full[:, 0].sum() >= 16:
            assert mask.sum() == 32
        elif full.any(1).sum() >= 16:
            assert int((mask & valid).sum()) == 16
        else:
            assert mask.sum() == 64 - full[:, 0].sum()


def test_extraction_covers_third_attempts_without_inventing_extra_actions(monkeypatch):
    """Exercise the real extraction path, including each fallback's purchases."""
    neutral, gray = tones()
    colors = {
        "off": neutral,
        "silver": gray,
        "sepia": np.clip(gray + [0.09, 0.01, -0.10], 0, 1),
        "cyan": np.clip(gray + [-0.12, 0.01, 0.12], 0, 1),
    }
    lock = prints.optimize(fake_table(render.requests("dev", palette.PRINTS)))
    monkeypatch.setattr(render, "load", lambda path, i, e, k: colors[e])
    for b in prints.BLOCKS:
        data, book = prints.measures(None, b)
        assert all(r["valid"] for r in data)
        for e in palette.PRINTS:
            order = retry.schedule(32, prints.seed(b, e))
            third = set(order[:24, 2]) - set(prints.DESCRIPTIONS)
            assert third
            for j, i in enumerate(prints.indices(b)):
                keys = book[str(i)]["cross"]
                count = 3 if j < 24 else 2
                need = set(order[j, :count]) | set(prints.DESCRIPTIONS)
                assert {k for k in range(6) if f"{e}-{k}" in keys} == need
            cases = prints.compare(b, e, data, book, lock)
            for arm, base in prints.FALLBACKS.items():
                for old, new in zip(cases[base], cases[arm], strict=True):
                    np.testing.assert_array_equal(old, new)


def test_print_decisions_must_replay_before_opening_votes(tmp_path):
    from ..study import dump
    from . import votes

    jobs = [j for b in prints.BLOCKS for j in prints.jobs(b)]
    palette.save(tmp_path / "print-measures.csv", fake_table(jobs))
    book = {
        str(i): {"gram": np.eye(4).tolist(), "cross": {}}
        for i, e, k in jobs
        if e == "off"
    }
    for i, e, k in jobs:
        if e != "off":
            book[str(i)]["cross"][f"{e}-{k}"] = np.ones((4, 3)).tolist()
    dump(tmp_path / "print-products.json", book)
    prints.select(tmp_path, tmp_path)
    prints.verify(tmp_path)
    assert votes.choices(tmp_path)
    choices = tmp_path / "print-choices.csv"
    past = choices.read_bytes()
    choices.write_bytes(b"\n".join(past.split(b"\n")[:-2]) + b"\n")
    with pytest.raises(ValueError, match="different teacher order"):
        votes.evaluate(tmp_path)
    choices.write_bytes(past)
    dump(tmp_path / "print-paid.json", {})
    with pytest.raises(ValueError, match="different purchases"):
        votes.evaluate(tmp_path)
