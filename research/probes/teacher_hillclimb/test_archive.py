"""Audit the matched-scene-v2 option table without the original private renders."""

from collections import Counter

import pytest

from research.probes.teacher_hillclimb import archive

pytestmark = pytest.mark.research


def test_budgets_and_vibes():
    rows = archive.load()
    assert len(rows) == len({(r["vibe"], r["scene"], r["option"]) for r in rows}) == 702
    pools = archive.read(archive.POOLS)
    assert sum(p["starts"] for p in pools.values()) == 279
    assert Counter(r["vibe"] for r in rows if r["kept"]) == dict.fromkeys(pools, 16)
    for key, n, scenes in (
        ("valid", 236, 141),
        ("eligible", 110, 80),
        ("kept", 80, 80),
    ):
        selected = [r for r in rows if r[key]]
        assert len(selected) == n
        assert len({(r["vibe"], r["scene"]) for r in selected}) == scenes


def test_archived_studio_readings():
    for r in archive.load():
        # Independently recompute scene_score.py and working_score.effect on the
        # public scores. Ambiguous and failed structure contribute zero.
        assert r["original"] <= 0.35 and r["baseline_structure"] == "pass"
        assert r["candidate_structure"] in {"pass", "fail", "ambiguous"}
        damage = max(0, r["broken"] - r["off_broken"]) / 0.30
        q = min(1 - r["broken"], 1 - r["off_broken"], max(0, 1 - damage), r["matched"])
        assert r["quality"] == pytest.approx(q)
        floor = max(r["original"], 0.25)
        effect = min(1, max(0, r["boss"] - floor) / (0.75 - floor))
        score = 0 if r["candidate_structure"] != "pass" else effect * q
        assert r["case"] == pytest.approx(score)


@pytest.mark.parametrize("flag", archive.FLAGS)
def test_recomputed_decisions_reject_mutations(flag):
    group = [r for r in archive.load() if r["vibe"] == "gravity"]
    chosen = next(r for r in group if r["kept"])
    chosen[flag] = 0
    with pytest.raises(ValueError, match="mismatch"):
        archive.replay(group)


def test_missing_or_changed_data_rejected(tmp_path):
    edited = tmp_path / "options.csv"
    edited.write_bytes(archive.TABLE.read_bytes().replace(b"framing", b"label"))
    with pytest.raises(ValueError, match="table changed"):
        archive.load(edited)
    with pytest.raises(ValueError, match="missing"):
        archive.rebuild(tmp_path)
