import numpy as np
import pytest

from . import texture_game as t

pytestmark = pytest.mark.research


def test_altered_neutrals_leave_purchases_goals_and_test_drawings_intact():
    x = t.textures.locked()
    original = (job for job in t.amplitude.panel(0) if job[1][3] in t.ARMS)
    changed = t.panel(0)
    for i in range(3):
        task, head, scenes, coef = next(original)
        new, paid, slots, targets = next(changed)
        assert head == paid and head[3] == t.ARMS[i]
        np.testing.assert_array_equal(targets, coef)
        np.testing.assert_array_equal(task.test, new.test)
        assert not np.array_equal(task.gram[scenes], new.gram)
        neutral, rgb = t.teaching(x, new, slots, targets)
        np.testing.assert_array_equal(neutral, x)
        np.testing.assert_allclose(rgb, x @ coef[0])
        with pytest.raises(ValueError, match="neutral bank"):
            t.teaching(x[::-1], new, slots, targets)


def test_joint_outcome_requires_the_same_fit():
    def results(bank):
        return {
            (*k, "upper", "stock"): {
                "drawings": [0, bank, 0, 0],
                "heldout": [0, 1 - bank, 0, 0],
            }
            for k in t.amplitude.tasks()
        }

    for b in (0, 1):
        assert not t.measure(results(b), "stock", "upper", "both").any()


def test_transfer_requires_coverage_in_each_cell_and_both_domains():
    before = np.ones((10, 32), int)
    before[:, 0:4] = 0
    after = np.ones_like(before)
    assert t.contrast(before, after)["gain"]
    after[0, :6] = 0
    assert not t.contrast(before, after)["gain"]
    assert not t.contrast(before, after)["preserved"]


def test_bad_controls_block_credits():
    new = {}
    prior = {}
    for i, k in enumerate(t.amplitude.tasks()):
        for arm in t.ARMS:
            key = (*k, arm, "stock")
            prior[key] = {f: [0, int(arm == "clean"), 0, 0] for f in t.BANKS[:-1]}
            new[key] = {f: [0, 1, 0, 0] for f in t.BANKS[:-1]}
            if arm == "clean" and i < 2:
                new[key]["heldout"][1] = 0
    assert not t.report(prior, new, "stock")["passes"]
    row = new[*next(t.amplitude.tasks()), "clean", "stock"]["heldout"]
    row[1] = 1
    assert t.report(prior, new, "stock")["joint_passes"]
    row[-1] = 1
    assert not t.report(prior, new, "stock")["joint_passes"]


def test_rendered_neutral_tiles_are_the_training_inputs():
    example = np.asarray(t.illustrate(t.simulate.DATA))
    bank = t.textures.locked()
    assert example.shape == (574, 1256, 3)
    for col, i in ((1, 13), (2, 0)):
        for y in (81, 330):
            x = 18 + 414 * col
            patch = example[y : y + 192 : 3, x : x + 192 : 3]
            values = bank[i, :, 1].reshape(64, 64)
            np.testing.assert_array_equal(patch[..., 0], np.rint(255 * values))
            np.testing.assert_array_equal(patch[..., 0], patch[..., 2])


def test_initial_design_fixes_the_filter_and_changes_only_training_inputs():
    initial = t.textures.locked(initial=True)
    chosen = t.textures.locked()
    assert t.textures.signature(t.textures.START) == t.textures.START_SHA
    assert not np.array_equal(chosen, initial)
    primary = (job for job in t.panel(0) if job[1][3] in t.CONTROL)
    alternative = t.panel(0, initial=True)
    for _ in range(2):
        task, head, scenes, filter_ = next(primary)
        other, receipt, slots, coef = next(alternative)
        assert receipt == head
        np.testing.assert_array_equal(task.test, other.test)
        np.testing.assert_array_equal(scenes, slots)
        np.testing.assert_array_equal(filter_, coef)
        x, y = t.teaching(initial, other, slots, coef)
        np.testing.assert_array_equal(y, x @ filter_)
        with pytest.raises(ValueError, match="neutral bank"):
            t.teaching(chosen, other, slots, coef)


def test_improving_the_start_is_a_separate_decision():
    start, final = {}, {}
    for i, k in enumerate(t.amplitude.tasks()):
        for arm in t.ARMS:
            key = (*k, arm, "stock")
            before = int(arm == "clean" or i % 32 >= 3)
            if arm in t.CONTROL:
                start[key] = {f: [0, before, 1, 0] for f in t.BANKS[:-1]}
            final[key] = {f: [0, 1, 1, 0] for f in t.BANKS[:-1]}

    def result(passed=True):
        return t.search_result(start, start, final, "stock", {"joint_passes": passed})

    assert result()["credited"]
    assert not result(False)["credited"]
    assert not result()["search"]["stricter_joint"]["gain"]
    assert not t.search_result(final, final, final, "stock", {"joint_passes": True})[
        "credited"
    ]
    start[*next(t.amplitude.tasks()), "clean", "stock"]["heldout"][-1] = 1
    assert not result()["credited"]
