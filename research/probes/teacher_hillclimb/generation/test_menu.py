"""Guard the information boundary, render budget and simulation."""

import csv
from dataclasses import replace

import numpy as np
import pytest

from .. import pixels, study
from ..archive import read
from ..policy import Pool, choose
from . import menu, render
from . import simulate as s

pytestmark = pytest.mark.research


def test_splits_and_tokens():
    assert len(set(render.SCENES)) == 152
    assert [i for rows in render.FOLDS.values() for i in rows] == [
        *range(152),
        *range(400, 592),
        *range(600, 664),
        *range(700, 956),
        *range(1000, 1032),
        *range(1100, 1612),
        *range(1700, 2852),
    ]
    all_scenes = [i for rows in render.FOLDS.values() for i in rows]
    assert len(set(map(render.seed, all_scenes))) == len(all_scenes)
    for fold in ("dev", "first", "second"):
        for i in render.FOLDS[fold]:
            for effect in render.PHRASES:
                prompts = [render.prompt(i, effect, k) for k in range(menu.ACTIONS)]
                assert len(set(prompts)) == 6
                assert all(render.prompt(i, "off", 0) in p for p in prompts)
    for fold in ("cal", "test", "subjects"):
        assert all(render.side(i) == 512 for i in render.FOLDS[fold])
        with pytest.raises(ValueError):
            list(render.requests(fold, ["silver"]))


def test_fresh_sepia_uses_one_positive_per_subject():
    jobs = list(render.requests("sepia", ("sepia",)))
    assert len(jobs) == 512
    assert len({render.prompt(*job) for job in jobs}) == 512
    assert [render.seed(i) for i, _, _ in jobs] == list(range(2310000, 2310512))
    assert all(render.side(i) == 384 for i, _, _ in jobs)
    assert all(render.prompt(*job).endswith(render.PHRASES["sepia"][2]) for job in jobs)
    with pytest.raises(ValueError):
        list(render.requests("sepia", ("off",)))
    with pytest.raises(ValueError):
        render.prompt(jobs[0][0], "sepia", 5)


def test_unique_subjects_never_supply_positive_examples():
    ids = render.FOLDS["subjects"]
    assert list(map(render.seed, ids)) == list(range(890000, 890064))
    assert len({render.prompt(i, "off", 0) for i in ids}) == 64
    with pytest.raises(ValueError, match="test images"):
        render.prompt(ids[0], "cyan", 2)


def test_new_description_pool_and_test_bank_are_disjoint():
    jobs = list(render.requests("confirmation", ("off", "sepia", "cyan")))
    heldout = list(render.requests("heldout", ("off",)))
    assert len(set(jobs)) == len(jobs) == 640 and len(heldout) == 64
    assert jobs[:5] == [
        (400, "off", 0),
        (400, "sepia", 2),
        (400, "sepia", 5),
        (400, "cyan", 2),
        (400, "cyan", 5),
    ]
    assert len({render.seed(i) for i, _, _ in jobs + heldout}) == 192
    assert len({render.prompt(*k) for k in jobs + heldout}) == 704
    assert all(render.side(i) == 384 for i, _, _ in jobs)
    assert all(render.side(i) == 512 for i, _, _ in heldout)
    with pytest.raises(ValueError):
        list(render.requests("heldout", ["sepia"]))
    with pytest.raises(ValueError):
        render.prompt(528, "cyan", 2)


def test_signature(tmp_path):
    import json

    item = (2, "silver", 3)
    image = np.zeros((384, 384, 3), dtype=np.float32)
    p = render.path(tmp_path, *item)
    np.save(p, image)
    p.with_suffix(".json").write_text(json.dumps(render.signature(*item, image)))
    assert render.verify_cache(tmp_path, [item])["renders"] == 1
    with pytest.raises(ValueError):
        render.verify_cache(tmp_path, [item, item])
    np.save(p, image + 0.1)
    with pytest.raises(ValueError):
        render.verify_cache(tmp_path, [item])


def test_counter_before_reading():
    m = s.draw("prismatic", "null", 135).menu
    shop = menu.Counter(m)
    for record in ([[0, 1]], [[0, 1, 0]], [[1, 3, -1]], [[0, 5, 6]], [[2, 4, 3.0]]):
        with pytest.raises(ValueError):
            shop.buy(np.array(record))
    shop.buy(np.tile([2, 3, 4], (2, 1)))
    with pytest.raises(ValueError):
        shop.finish(study.locked()[1])
    shop.buy(np.tile([2, 3, 4], (len(m.frame) - 2, 1)))
    with pytest.raises(ValueError):
        shop.buy(np.array([[2, 3, 4]]))


@pytest.mark.parametrize("sham", (True, False))
def test_future_and_unobserved_cells_cannot_change_trace(sham):
    m = s.draw("prismatic", "scarce", 707).menu
    plan, rule = s.locked(), study.locked()[1]

    def run(table):
        return menu.collect(table, plan, rule, 71, sham=sham)

    ids, trace = run(m)
    assert len(set(ids // 6)) == len(ids) <= 16
    assert np.all(np.diff(trace, axis=1) > 0)
    assert np.all(np.bincount(trace[: plan.pilot].ravel()) == plan.pilot // 2)
    seen = np.zeros_like(m.valid)
    seen[np.arange(len(m.frame))[:, None], trace] = True
    assert seen.sum() == 72 and seen.ravel()[ids].all()
    fields = ("on", "quality", "matched", "valid", "review")
    hidden = replace(
        m,
        **{
            k: np.where(seen, getattr(m, k), 0).astype(getattr(m, k).dtype)
            for k in fields
        },
    )
    ids2, trace2 = run(hidden)
    np.testing.assert_array_equal(ids, ids2)
    np.testing.assert_array_equal(trace, trace2)
    # Changing all outcomes in or after a batch cannot change that batch's actions.
    for start in range(plan.pilot, len(trace), plan.batch):
        later = replace(m, valid=m.valid & (np.arange(len(trace))[:, None] < start))
        end = start + plan.batch
        np.testing.assert_array_equal(run(later)[1][:end], trace[:end])


def test_reveal_matches_original_selector_for_fixed_menu():
    t = s.draw("cyanotype", "unmasked", 708)
    m = t.menu
    rule = study.locked()[1]
    selected, schedule = menu.collect(m, menu.PREFIX, rule, 123)
    p = Pool(
        m.frame, m.off, m.on[:, 3:], m.quality[:, 3:], m.matched[:, 3:], m.valid[:, 3:]
    )
    ids = np.array(choose(p, rule, m.review[:, 3:]))
    np.testing.assert_array_equal(selected, ids // 3 * 6 + 3 + ids % 3)
    np.testing.assert_array_equal(schedule, np.tile(menu.PREFIX, (24, 1)))


def test_persistent_ranking_reassigns_exactly_the_same_six_candidates():
    for e in pixels.EFFECTS:
        groups = [s.draw(e, c, 714) for c in ("scarce", "weak", "reversal", "null")]
        for t in groups:
            # All scarce variants use the same interventions before permutation.
            for a, b in zip(t.coef, groups[0].coef, strict=True):
                assert sorted(v.tobytes() for v in a) == sorted(v.tobytes() for v in b)
            np.testing.assert_array_equal(
                t.menu.valid.sum(1), groups[0].menu.valid.sum(1)
            )
            scenes, coef = s.teachers(t, None)
            assert s.evaluate(t, scenes, coef) == (16, 1, 64, 1, 64, 16)
            assert s.evaluate(t, scenes[:0], coef[:0]) == (0, 0, 0, 0, 0, 0)


def test_first_scene_per_cell_and_full_summary():
    with (s.DATA / "feedback-test.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert s.summarize(rows) == read(s.DATA / "feedback-test.json")
    with pytest.raises(ValueError):
        s.summarize(rows[:-1])
    for i in range(0, len(rows), s.N * len(s.ARMS)):
        item = rows[i]
        task = s.draw(item["effect"], item["condition"], int(item["seed"]))
        arms = s.collect(task, s.locked(), study.locked()[1])
        for row in rows[i : i + len(s.ARMS)]:
            ids = arms[row["arm"]]
            assert tuple(int(row[k]) for k in s.METRICS) == s.evaluate(
                task, *s.teachers(task, ids)
            )


def test_gate_uses_balanced_even_when_fixed_is_first(monkeypatch):
    # The default comparison has two controls. A win over an easy fixed
    # recipe alone must not clear the primary screen.
    monkeypatch.setattr(s, "N", 1)
    monkeypatch.setattr(s, "paired", lambda d: {"interval_pp": [100 * d.mean()] * 2})
    rows = []
    for c, e, k in s.tasks(False):
        for arm in s.ARMS:
            ok = int(arm != "fixed")
            rows.append(
                dict(
                    zip(
                        ["condition", "effect", "seed", "arm", *s.METRICS],
                        [c, e, k, arm, 16, ok, ok * 64, ok, ok * 64, 16],
                        strict=True,
                    )
                )
            )
    assert not s.summarize(rows)["gate"]
    assert s.summarize(rows, reference="fixed")["gate"]
