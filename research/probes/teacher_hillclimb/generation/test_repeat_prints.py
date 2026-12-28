"""Compare repeat majorities once per panel and pixel identity."""

import pytest

from . import repeat_prints as r

pytestmark = pytest.mark.research


def test_repeated_votes_count_once_and_keep_scene_and_effect():
    key = ("cyan", 1, "one")
    other = ("sepia", 1, "one")
    group = ("original", "mean")
    panels = [
        (
            "first",
            [(key, group, True), (key, ("other", "same"), True), (other, group, False)],
        ),
        ("second", [(key, group, True), (other, group, True)]),
        ("third", [(key, group, False), (other, group, False)]),
    ]
    results, identity, shared = r.repeats(panels)
    assert not identity and shared == {key, other}
    assert r.describe(results.values()) == {
        "pairs": 2,
        "first_only": 0,
        "second_only": 1,
        "both": 1,
        "neither": 0,
        "any_change": 2,
    }
    panels[0][1].append((key, group, False))
    with pytest.raises(ValueError, match="conflicting"):
        r.repeats(panels)


def test_missing_or_remapped_comparison_rejected():
    with pytest.raises(ValueError, match="paired mean"):
        r.repeats(
            [
                (n, [(("sepia", i, "same"), ("original", "mean"), True)])
                for i, n in enumerate(("first", "second"))
            ]
        )
    with pytest.raises(ValueError, match="single"):
        r.describe([{"only": False}])
