"""Reviewing a poor score never changes the admissible pool."""

import pytest

from .. import archive, paired
from . import second_look as second

pytestmark = pytest.mark.research


def test_public_overlap_includes_all_low_scores():
    report = second.historical(second.DATA)
    assert report == archive.read(second.DATA / "overlap.json")
    total = report["majority"]["total"]
    assert [total[k]["options"] for k in second.GROUPS] == [236, 43, 164]
    assert len(second.evening_index()) == 80
    assert all(name != "quality" for _, name in second.evening_index().values())


def test_confirmation_counts_unique_new_prompts_after_retries():
    # Five unique flagged prompts but one already has a useful admitted pair.
    keys = [("demo", i, 1) for i in range(8)]
    index = {k: (max(0, i - 2), "quality") for i, k in enumerate(keys)}
    index[keys[0]] = 1, "valid"
    labels = {
        name: {k: {"useful": k != keys[-1]} for k in keys} for name in paired.READERS
    }
    forwarded = list(map(list, keys[1:]))
    result = second.audit(index, forwarded, labels)
    flags = result["groups"]["quality"]
    assert result["human_audit"]
    assert flags["confirmed"] == 6 and flags["confirmed_prompts"] == 5
    assert flags["confirmed_new_prompts"] == 4
    assert flags["ceiling_after_referrals"] == 5
    assert not second.audit(index, forwarded[:-2], labels)["human_audit"]
    with pytest.raises(ValueError, match="invalid referrals"):
        second.audit(index, forwarded * 2, labels)
    with pytest.raises(ValueError, match="wrong comparison"):
        second.audit(index, [], {"r": labels["f"]})


def test_low_precision_does_not_qualify():
    keys = [("demo", i, 2) for i in range(8)]
    index = {k: (i, "quality") for i, k in enumerate(keys)}
    for n in (5, 6):
        labels = {
            name: {k: {"useful": i < n} for i, k in enumerate(keys)}
            for name in paired.READERS
        }
        result = second.audit(index, keys, labels)
        assert result["human_audit"] == (n == 6)


def test_quality_formula_distinguishes_relative_from_absolute_damage():
    info = second.components(second.DATA)
    assert (
        info == archive.read(second.DATA / "components.json")
        and info["verified"] == 702
    )
    assert sum(g["options"] for g in info["majority"].values()) == 207
    assert info["majority"]["increase"]["ceiling_with_valid"] == 34
    flag = {"off_broken": 0.0, "broken": 0.15, "matched": 0.9, "quality": 0.5}
    assert not second.failed_checks(flag)
    assert second.failed_checks(dict(flag, broken=0.45, quality=0.0)) == "increase"
    assert second.failed_checks(dict(flag, broken=0.7, quality=0.0)) == "on+increase"
    with pytest.raises(ValueError, match="different quality"):
        second.failed_checks(dict(flag, quality=0.1))
