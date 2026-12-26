"""Check the new fallback panel on fixtures outside its reserved seed ranges."""

import csv
import io
from dataclasses import replace

import numpy as np
import pytest

from .. import pixels, study
from ..policy import COUNT
from . import breadth, retry
from . import rescue_toy as probe
from . import simulate as s

pytestmark = pytest.mark.research


def fixture():
    t = s.draw("prismatic", "scarce", 2189, n=breadth.STREAM)
    # Every paid teacher gives an exact training target. Keep ties across
    # treatments to check that a full cache retains its original order.
    valid = np.ones_like(t.menu.valid)
    table = replace(
        t.menu,
        off=np.zeros_like(t.menu.off),
        on=np.full_like(t.menu.on, 0.9),
        valid=valid,
        matched=np.ones_like(t.menu.matched),
        quality=np.ones_like(t.menu.quality),
        review=np.ones_like(t.menu.review),
    )
    coef = np.broadcast_to(pixels.filters(t.effect)[0], t.coef.shape)
    return replace(t, menu=table, coef=coef)


def test_seeds_and_mask_use_the_declared_order():
    tasks = list(probe.tasks())
    assert len({k for _, _, k in tasks}) == len(tasks) == 4 * 256
    assert tasks[::256] == [
        ("scarce", "prismatic", 790000),
        ("scarce", "cyanotype", 791000),
        ("strong", "prismatic", 792000),
        ("strong", "cyanotype", 793000),
    ]
    t = fixture()
    t.menu.valid[::2] = False
    before = t.menu.valid.copy()
    expected = before.copy()
    rng = np.random.default_rng([t.seed, 790])
    flags = rng.permuted(s.flags()[rng.integers(234, size=32)], axis=1)
    for i, order in enumerate(retry.schedule(32, t.seed)):
        expected[i, order[:3]] &= flags[i]
    changed = probe.stronger(t)
    assert changed.menu.valid.sum() < before.sum()
    np.testing.assert_array_equal(changed.menu.valid, expected)
    np.testing.assert_array_equal(t.menu.valid, before)
    assert changed.coef is t.coef and changed.menu.review is t.menu.review
    assert changed.test is t.test and changed.calibration is t.calibration


@pytest.mark.parametrize("baseline", probe.PLANS)
def test_complete_rescued_and_impossible(baseline):
    rule = study.locked()[1]
    t = fixture()
    complete = probe.trial(t, "scarce", baseline, rule)
    assert complete["same_paid"] == complete["same_order"] == 1
    assert complete["before_raw"] == complete["after_raw"] == 1
    t.menu.valid[COUNT - 1 :] = False
    if baseline == "balanced":
        t.menu.valid[24] = True
    else:
        action = retry.schedule(32, t.seed)[COUNT - 1, 2]
        t.menu.valid[COUNT - 1, action] = True
    recovered = probe.trial(t, "scarce", baseline, rule)
    assert recovered["renders"] == complete["renders"] == 96
    assert recovered["before_teachers"] == 15
    assert recovered["before_raw"] == recovered["same_paid"] == 0
    assert recovered["after_teachers"] == 16 and recovered["after_raw"] == 1
    t.menu.valid[:] = False
    empty = probe.trial(t, "scarce", baseline, rule)
    assert empty["after_teachers"] == empty["after_raw"] == 0


def test_summary_rejects_missing_and_credited_failures(monkeypatch):
    # Construct a tiny CSV in memory. No reserved requests are simulated.
    monkeypatch.setattr(probe, "N", 1)
    tasks = [(c, e, 3400 + i) for i, (c, e) in enumerate(probe.CELLS)]
    monkeypatch.setattr(probe, "tasks", lambda: iter(tasks))
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(probe.HEAD)
    for c, e, k in tasks:
        for plan in probe.PLANS:
            writer.writerow(
                [c, e, k, plan, 32, 96, 0, 0, 15, 0, 0, 0, 0, 14, 16, 1, 62, 1, 63, 15]
            )
    stream.seek(0)
    rows = list(csv.DictReader(stream))
    report = probe.summarize(rows)
    for plan in probe.PLANS:
        d = report[plan]["overall"]
        assert d["requests"] == d["rescued"] == d["rescued_raw_pass"] == 4
        assert d["before"]["mean_fill"] == 15 and d["after"]["mean_fill"] == 16
        assert d["paired"]["raw"]["wins"] == 4
    with pytest.raises(ValueError, match="missing"):
        probe.summarize(rows[:-1])
    with pytest.raises(ValueError, match="unearned"):
        probe.summarize([dict(rows[0], before_raw="1"), *rows[1:]])
    with pytest.raises(ValueError, match="changed a complete"):
        probe.summarize([dict(rows[0], before_teachers="16"), *rows[1:]])
