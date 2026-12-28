from dataclasses import replace

import numpy as np
import pytest

from . import changed
from . import recovery as r
from . import recovery_game as game

pytestmark = pytest.mark.research


def example(seed=40, arm="few", *, complete=True):
    ids = tuple(range(16))
    task = game.Lesson(seed, np.zeros((16, 13, 13)), ids, 1.0)
    n = 16 if complete else 14
    u = np.zeros((16, 13, 3)) if complete else None
    head = ["scarce", "prismatic", seed, arm, n, "selection-" + arm]
    return (task, head, np.arange(n), u), {}, np.zeros((64, 13, 13))


def test_compare_full_lesson_not_the_arm_or_selection_name():
    a = example()
    b = example(arm="none")
    assert changed.identical(a, b)
    (task, head, ids, w), record, g = b
    for t in (
        replace(task, scale=np.nextafter(1.0, 2)),
        replace(task, fields=task.fields[::-1]),
    ):
        assert not changed.identical(a, ((t, head, ids, w), record, g))
    assert not changed.identical(a, ((task, head, ids[::-1], w), record, g))
    w[0, 0, 0] = -0.0
    assert not changed.identical(a, b)
    with pytest.raises(ValueError, match="different requests"):
        changed.identical(a, example(seed=41))
    g[0, 0, 0] = 0.1
    with pytest.raises(ValueError, match="different requests"):
        changed.identical(a, b)
    assert changed.identical(example(complete=False), example(complete=False))
    assert not changed.identical(a, example(complete=False))


def test_unchanged_requests_are_counted_without_reading_them(monkeypatch):
    # Measure one change with 319 ties, supplying only two game exports.
    a = example()
    b = example(arm="none")
    c = example(arm="none")
    c[0][3][0, 0, 0] = 1
    group = [(r.REGULAR, (a, c), False)] + [(r.REGULAR, (a, b), True)] * 319
    monkeypatch.setattr(changed, "pairs", lambda *_: iter(group))
    monkeypatch.setattr(changed, "score", lambda row, *_: [row, row, row, 0])

    def missing(*_args, **_kwargs):
        raise AssertionError("read full results")

    monkeypatch.setattr(changed.stock, "read_exports", missing)
    result = changed.measure(changed.simulate.DATA, "graded", partial=[1, 0])[r.REGULAR]
    assert result["fits"] == 2 and result["unchanged"] == 319
    joint = result["differences"]["metrics"]["joint"]
    assert joint["ties"] == 319 and joint["wins"] == 1 and joint["losses"] == 0
    assert joint["difference_pp"] == round(100 / 320, 3)
    with pytest.raises(ValueError, match="extra changed"):
        changed.measure(changed.simulate.DATA, "graded", partial=[1, 0, 1])
