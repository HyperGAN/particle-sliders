"""Synthetic ballots for the two distinct ink fallback routes."""

import pytest

from ..archive import read
from . import ink, prints, rescue_ink, retry
from .test_ink import ALL, ballots

pytestmark = pytest.mark.research
FAIL = (1, 1, 1, 1)


def partial(root, good):
    ballots(root, {(k, "d"): FAIL for k in ALL if k not in good}, select=True)


def test_rescue_both_directions_and_preserve_complete_baselines(tmp_path):
    # Pass 15 first tries in each panel. One more succeeds on the extension
    # in the first panel, or on a third try on an old scene in the second.
    good = set()
    for block, b in enumerate(prints.BLOCKS):
        order = retry.schedule(32, 710003 + 1000 * block)
        scenes = prints.indices(b)
        for i, j in [*((i, 0) for i in range(15)), (24, 0) if block == 0 else (15, 2)]:
            good.add((scenes[i], "ink", int(order[i, j])))
    partial(tmp_path, good)
    out = tmp_path / "frozen"
    rescue_ink.main(["select", str(out), "--source", str(tmp_path)])
    path = out / rescue_ink.LOCK
    blocks = read(path)["blocks"]
    for b, arm in (("first", "wide"), ("second", "balanced")):
        assert blocks[b][arm]["baseline"] == blocks[b][arm]["fallback"]
    ballots(tmp_path, {}, select=False)
    rescue_ink.main(
        ["evaluate", str(out), "--source", str(tmp_path), "--lock", str(path)]
    )
    result = read(out / "rescue-ink.json")
    for b, arm in (("first", "balanced"), ("second", "wide")):
        row = result["blocks"][b][arm]
        assert row["baseline"]["useful"] == 15
        assert row["baseline"]["credited_useful"] == 0
        assert row["fallback"]["credited_useful"] == 16
        assert row["rescued"] == row["gained"] == row["delta"] == 1
        assert row["credited_delta"] == 16
        total = result["overall"][arm]
        assert total["baseline"]["renders"] == total["fallback"]["renders"] == 192
        assert total["baseline"]["complete"] == total["fallback"]["complete"] - 1 == 1
        assert total["fallback"]["short"] == 0
        assert total["fallback"]["useful"] == 32


def test_short_collections_and_heldout_majority(tmp_path):
    # All three options at a scene share one OFF. Select just that scene
    # regardless of how the two schedules differ.
    first = {k for k in ALL if k[0] == prints.indices("first")[0]}
    partial(tmp_path, first)
    rescue_ink.main(["select", str(tmp_path), "--source", str(tmp_path)])
    ballots(tmp_path, {(k, "c"): (-1, 2, 1, 1) for k in first}, select=False)
    result = rescue_ink.evaluate(tmp_path)
    for arm in ink.ARMS:
        row = result["overall"][arm]
        assert row["rescued"] == 0
        for name in ("baseline", "fallback"):
            assert row[name]["useful"] == 1
            assert row[name]["credited_useful"] == 0
            assert row[name]["unknowns"] == row[name]["disagreement"] == 1
            assert row[name]["short"] == 2


def test_modified_lock_rejected_before_opening_votes(tmp_path):
    ballots(tmp_path, {}, select=True)
    rescue_ink.main(["select", str(tmp_path), "--source", str(tmp_path)])
    (tmp_path / rescue_ink.LOCK).write_text("{}")
    with pytest.raises(ValueError, match="lock changed"):
        rescue_ink.evaluate(tmp_path)


def test_substitution_on_full_request_is_an_error(tmp_path, monkeypatch):
    ballots(tmp_path, {}, select=True)
    buy = rescue_ink.rescue.purchase

    def changed(valid, order, baseline):
        return buy(valid, order, "agreement" if baseline == "balanced" else "balanced")

    monkeypatch.setattr(rescue_ink.rescue, "purchase", changed)
    with pytest.raises(ValueError, match="complete ink"):
        rescue_ink.lock(tmp_path)
