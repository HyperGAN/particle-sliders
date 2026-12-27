"""Unfiltered observations must not become extra measurements or votes."""

import numpy as np
import pytest

from .. import archive
from . import identify as task
from . import identify_readout as readout
from . import shade_budget, simulate, votes

pytestmark = pytest.mark.research


def test_old_horizon_replay_changes_only_training_steps():
    for split in (task.trial.PAID, task.trial.CONTROL):
        changed = shade_budget.plan(simulate.DATA, split)
        old = task.trial.locked(simulate.DATA, split)
        assert changed == {**old, "config": {"lr": 0.005, "steps": 128}}
        assert old["config"]["steps"] == 192
    assert shade_budget.PANEL.scenes == task.shade_review.SHADES.scenes
    assert shade_budget.PANEL.alternatives == task.shade_review.SHADES.alternatives


def test_fixed_four_use_no_grade_and_never_retry():
    original = task.locked(simulate.DATA)
    assert original["config"] == {"lr": 0.005, "steps": 192}
    inputs = archive.read(simulate.DATA / task.trial.FILES["paid"][0])["rows"]
    for row in original["rows"]:
        assert row["subjects"] == list(range(1000, 1004))
        group = [r[3] for r in inputs if r[1] == row["effect"]][:4]
        n, w = task.four([dict(q, grade=-1) for q in group])
        assert n == row["measurements"] and np.array_equal(w, row["weight"])
        assert task.four([None, None, *group[2:]])[1] is None
        with pytest.raises(ValueError, match="four positive"):
            task.four(group[:3])


def sample():
    return {
        key: (
            task.trial.family(key[1]),
            ""
            if key[0] == "specific"
            else str(key[2])
            if key[0] == "preset"
            else str(key),
        )
        for key in task.targets()
    }


def perfect(catalog):
    for reader in votes.READERS:
        for j, family, digest, options in task.assignments(catalog.values(), reader):
            name = next((e for e in options if "'" + e + "'" in digest), options[0])
            yield [
                reader,
                j,
                family,
                digest,
                *options,
                task.LABELS[options.index(name)],
            ]


def test_identical_displays_cannot_reveal_multiple_names():
    catalog = sample()
    assert len(catalog) == 576
    rows = list(perfect(catalog))
    assert len(rows) == 3 * (64 * 7 + 16)
    answers = readout.decode(catalog, iter(rows))
    data, stats = readout.observations(catalog, answers)
    assert stats["preset"]["correct"] <= 16
    assert stats["specific"]["missing"] == 64 and stats["specific"]["correct"] == 0
    assert stats["all"]["correct"] == 64 and stats["all"]["per_reader"] == [64] * 3
    results = readout.comparisons(data, stats)
    assert results["tests"]["all/specific"]["both_available"] == [0, 0]
    assert results["tests"]["four/all"]["saved"] and results["screen"]["accurate"]
    with pytest.raises(ValueError):
        readout.decode(catalog, iter(rows[:-1]))
    rows[0][-1] = "e"
    with pytest.raises(ValueError):
        readout.decode(catalog, iter(rows))


def test_abstentions_splits_and_missing_remain_in_denominator():
    catalog = sample()
    answers = readout.decode(catalog, iter(perfect(catalog)))
    scene = task.PHOTOS[0]
    for method, choices in (
        ("four", ["rust", "unsure", "gold"]),
        ("all", ["rust", "rust", "unreadable"]),
    ):
        answers[catalog[method, "rust", scene]] = choices
    data, stats = readout.observations(catalog, answers)
    assert stats["four"]["correct"] == 63
    assert stats["all"]["correct"] == 64
    assert readout.contrast(data["four"], data["all"])["losses"] == 1


def test_one_missing_name_prevents_a_savings_claim():
    catalog = sample()
    answers = readout.decode(catalog, iter(perfect(catalog)))
    for scene in task.PHOTOS:
        answers[catalog["four", "sky", scene]] = ["unsure"] * 3
    data, stats = readout.observations(catalog, answers)
    results = readout.comparisons(data, stats)
    assert stats["four"]["correct"] == 56 and not stats["four"]["qualifies"]
    assert not results["tests"]["four/all"]["saved"]
    assert not results["screen"]["accurate"]
    assert {
        info["missing"] for method, info in stats.items() if method != "specific"
    } == {0}
