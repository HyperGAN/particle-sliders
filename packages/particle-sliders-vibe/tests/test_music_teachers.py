"""Exercise selection without paid calls, including an old partially filled journal."""

from types import SimpleNamespace

import pytest

from particle_sliders_vibe import digest, read_json, write_json
from particle_sliders_vibe.music_teachers import POLICY
from particle_sliders_vibe.music_workflow import MusicVibeRun


def attempt(number, *effects):
    return {
        "case": {"id": f"teachers-{number:03}"},
        "neutral": {"sha256": f"{number:064x}"},
        "treatments": [
            {
                "caption": f"take {i}",
                "reading": {"scores": {"effect": effect}},
                "match": {"scores": {"effect_increases": 0.6, "keeps_context": 0.8}},
            }
            for i, effect in enumerate(effects)
        ],
    }


def run_for(root, rows, **kwargs):
    run = MusicVibeRun(
        root, SimpleNamespace(identity={"id": "fixture"}), "bright", seed=7, steps=1600, **kwargs
    )

    def songs(_):
        yield from rows
        pytest.fail("Requested extra scenes despite enough saved comparisons")

    run.teacher_attempts = songs
    return run


def legacy_history(rows, strong):
    # The original rule only eased the score after a batch with zero admissions.
    return {
        "attempts": rows,
        "admitted": [rows[n - 1]["case"]["id"] for n in strong],
        "admission": {
            "minimum_score": 60,
            "batch_size": 8,
            "attempts": 0,
            "admitted": 0,
            "changes": [{"after": i * 8, "previous": 80 - 5 * i, "current": 75 - 5 * i} for i in (1, 2, 3)],
        },
    }


def test_recheck_original_nine_of_twelve_after_48_before_more_work(tmp_path, monkeypatch):
    monkeypatch.setenv("SLIDERS_VIBE_TEACHER_BATCH_SIZE", "8")
    # The first 24 songs yield none at 60%. The final three batches each
    # contribute three strong teachers. Five earlier borderline pairs remain.
    strong = [25, 26, 27, 33, 34, 35, 41, 42, 43]
    rows = [attempt(n, 0.75 if n in strong else 0.575 if n <= 5 else 0.45) for n in range(1, 49)]
    original = legacy_history(rows, strong)
    path = tmp_path / "teacher-search.json"
    write_json(path, original)
    run = run_for(tmp_path, rows)
    run.collect(48, verify_only=True)
    assert read_json(path) == original and not (tmp_path / "teachers.json").exists()
    chosen = run.collect(48)
    saved = read_json(path)
    assert saved["attempts"] == rows
    assert saved["admitted"] == original["admitted"] + [r["case"]["id"] for r in rows[:5]]
    assert saved["admission"]["changes"] == original["admission"]["changes"] + [
        {"after": 48, "previous": 60, "current": 55}
    ]
    assert saved["schedule"] == {
        "policy": POLICY,
        "review_after": 48,
        "legacy_attempts": 48,
        "legacy_cutoff": 60,
        "legacy_admitted": 9,
        "legacy_search_sha256": digest(original),
    }
    assert [r["case"]["id"] for r in chosen["selected"]] == saved["admitted"][:12]
    assert chosen["search_sha256"] == digest(saved)
    assert run_for(tmp_path, rows).collect(96) == chosen
    assert read_json(path) == saved


def test_bounded_policy_preserves_the_original_cutoffs_and_limit_on_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("SLIDERS_VIBE_TEACHER_BATCH_SIZE", "8")
    strong = [25, 26, 27, 33, 34, 35, 41, 42, 43]
    rows = [attempt(n, 0.75 if n in strong else 0.575 if n <= 5 else 0.45) for n in range(1, 49)]
    original = legacy_history(rows, strong)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="Qualified 9 of 12 music teachers after 48 scenes"):
            run_for(tmp_path, rows, allow_extensions=False).collect(48)
        assert read_json(tmp_path / "teacher-search.json") == original
    assert not (tmp_path / "teachers.json").exists()


def test_bounded_policy_rejects_a_copied_schedule_before_loading_more_songs(tmp_path):
    rows = [attempt(1, 0.9), attempt(2, 0.9)]
    run_for(tmp_path, rows, teachers=2).collect(4)
    with pytest.raises(ValueError, match="extended collection"):
        run_for(tmp_path, [], teachers=2, allow_extensions=False).collect(4)
    with pytest.raises(ValueError, match="boolean"):
        run_for(tmp_path, [], teachers=2, allow_extensions="true")


def test_mixed_batches_relax_when_behind_and_keep_earlier_winners(tmp_path, monkeypatch):
    monkeypatch.setenv("SLIDERS_VIBE_TEACHER_BATCH_SIZE", "8")
    rows = [attempt(1, 0.75, 0.8, 0.8), attempt(2, 0.7), *[attempt(i) for i in range(3, 9)]]
    rows.extend(attempt(i, 0.75) for i in range(9, 19))
    manifest = run_for(tmp_path, rows).collect(48)
    saved = read_json(tmp_path / "teacher-search.json")
    assert saved["admission"]["changes"] == [{"after": 8, "previous": 75, "current": 70}]
    assert saved["schedule"] == {"policy": POLICY, "legacy_attempts": 0, "review_after": 48}
    assert manifest["selected"][0]["winner"]["caption"] == "take 1"
    assert manifest["selected"][1]["case"]["id"] == "teachers-002"
    assert len(manifest["selected"]) == 12


def test_on_pace_does_not_relax(tmp_path, monkeypatch):
    monkeypatch.setenv("SLIDERS_VIBE_TEACHER_BATCH_SIZE", "4")
    rows = [attempt(1, 0.8), attempt(2, 0.73), attempt(3), attempt(4), attempt(5, 0.8)]
    result = run_for(tmp_path, rows, teachers=2).collect(8)
    assert [r["case"]["id"] for r in result["selected"]] == ["teachers-001", "teachers-005"]
    assert read_json(tmp_path / "teacher-search.json")["admission"]["changes"] == []


def test_review_mid_batch_uses_highest_sufficient_saved_cutoff(tmp_path, monkeypatch):
    monkeypatch.setenv("SLIDERS_VIBE_TEACHER_BATCH_SIZE", "8")
    rows = [attempt(1, 0.57), attempt(2, 0.47), attempt(3, 0.58), attempt(4, 0.8), attempt(5)]
    result = run_for(tmp_path, rows, teachers=3).collect(5)
    log = read_json(tmp_path / "teacher-search.json")
    assert [r["case"]["id"] for r in result["selected"]] == ["teachers-004", "teachers-001", "teachers-003"]
    assert [change["current"] for change in log["admission"]["changes"]] == [70, 65, 60, 55]
    assert all(change["after"] == 5 for change in log["admission"]["changes"])


def test_replay_preserves_frozen_legacy_search_after_the_new_policy_would_finish(tmp_path, monkeypatch):
    monkeypatch.setenv("SLIDERS_VIBE_TEACHER_BATCH_SIZE", "4")
    rows = [attempt(1, 0.8), attempt(2, 0.71), attempt(3), attempt(4), attempt(5, 0.85)]
    original = {
        "attempts": rows,
        "admitted": ["teachers-001", "teachers-005"],
        "admission": {"minimum_score": 75, "batch_size": 4, "attempts": 1, "admitted": 1, "changes": []},
    }
    write_json(tmp_path / "teacher-search.json", original)
    run = run_for(tmp_path, rows, teachers=2)
    assert run.collect(4)["search_sha256"] == digest(original)
    assert read_json(tmp_path / "teacher-search.json") == original


@pytest.mark.parametrize("field", ["admitted", "cutoff", "attempt", "schedule"])
def test_edits_to_saved_decisions_cannot_silently_change_a_replay(tmp_path, field):
    rows = [attempt(1, 0.8), attempt(2, 0.7), attempt(3)]
    run = run_for(tmp_path, rows, teachers=2)
    run.collect(3)
    path = tmp_path / "teacher-search.json"
    edited = read_json(path)
    if field == "admitted":
        edited["admitted"].reverse()
    elif field == "cutoff":
        edited["admission"]["minimum_score"] = 40
    elif field == "attempt":
        edited["attempts"][0]["treatments"][0]["reading"]["scores"]["effect"] = 0.9
    else:
        edited["schedule"]["policy"] = "unknown"
    write_json(path, edited)
    with pytest.raises(ValueError, match="Saved song decisions changed|Unknown music teacher policy"):
        run.collect(3)
    assert read_json(path) == edited


def test_cutoff_floor_keeps_pair_checks_and_continues_past_96(tmp_path, monkeypatch):
    monkeypatch.setenv("SLIDERS_VIBE_TEACHER_BATCH_SIZE", "8")
    rows = [attempt(n, 0.95) for n in range(1, 103)]
    for i, row in enumerate(rows[:100]):
        option = row["treatments"][0]
        if i % 3 == 0:
            option["match"] = None
        else:
            option["match"]["scores"]["keeps_context" if i % 3 == 1 else "effect_increases"] = 0.59
    run = run_for(tmp_path, rows, teachers=2, minimum=0.08)
    manifest = run.collect(48)
    assert [r["case"]["id"] for r in manifest["selected"]] == ["teachers-101", "teachers-102"]
    log = read_json(tmp_path / "teacher-search.json")
    assert log["admission"]["minimum_score"] == 0
    assert log["admission"]["changes"] == [
        {"after": 8, "previous": 8, "current": 3},
        {"after": 16, "previous": 3, "current": 0},
    ]
    assert run.collect(48) == manifest


def test_interrupted_after_soft_review_keeps_history_and_cadence(tmp_path, monkeypatch):
    monkeypatch.setenv("SLIDERS_VIBE_TEACHER_BATCH_SIZE", "4")
    rows = [attempt(1, 0.85), *[attempt(n) for n in range(2, 9)], attempt(9)]
    rows += [attempt(10), attempt(11), attempt(12, 0.55)]

    def stop(stage, message):
        if (
            stage == "teachers"
            and message.startswith("Qualified")
            and len(read_json(tmp_path / "teacher-search.json")["attempts"]) == 9
        ):
            raise InterruptedError

    with pytest.raises(InterruptedError):
        run_for(tmp_path, rows, teachers=2, progress=stop).collect(6)
    partial = read_json(tmp_path / "teacher-search.json")
    assert len(partial["attempts"]) == 9 and len(partial["admitted"]) == 1
    resumed = run_for(tmp_path, rows, teachers=2).collect(48)
    clean = run_for(tmp_path / "clean", rows, teachers=2).collect(6)
    assert resumed == clean
    assert read_json(tmp_path / "teacher-search.json")["attempts"][:9] == partial["attempts"]


def test_rolling_collection_resumes_ten_of_twelve_without_easing_at_48(tmp_path, monkeypatch):
    monkeypatch.setenv("SLIDERS_VIBE_TEACHER_BATCH_SIZE", "8")
    hits = {15, 17, 22, 23, 30, 31, 38, 41, 42, 46}
    rows = [attempt(n, 0.8 if n in hits else 0.65) for n in range(1, 49)]
    path = tmp_path / "teacher-search.json"
    with pytest.raises(RuntimeError, match="after 48 scenes"):
        run_for(tmp_path, rows, allow_extensions=False).collect(48)
    original = read_json(path)
    assert len(original["admitted"]) == 10 and original["admission"]["minimum_score"] == 70
    rows += [attempt(49), attempt(50, 0.7), attempt(51, 0.8)]
    run = run_for(tmp_path, rows, allow_extensions=False, rolling_window=True)
    run.collect(48, verify_only=True)
    assert read_json(path) == original
    result = run.collect(48)
    saved = read_json(path)
    assert saved["attempts"][:48] == original["attempts"]
    assert saved["admitted"] == original["admitted"] + ["teachers-050", "teachers-051"]
    assert saved["admission"]["changes"] == original["admission"]["changes"]
    assert saved["miss_window"] == {"limit": 48, "misses": 0}
    assert "schedule" not in saved
    assert result["search_sha256"] == digest(saved)
    assert run.collect(48) == result
    with pytest.raises(ValueError, match="rolling window"):
        run_for(tmp_path, [], allow_extensions=False).collect(48)


@pytest.mark.parametrize("extended", [False, True])
@pytest.mark.parametrize("first_hit", [None, 48])
def test_exact_miss_window_stops_before_next_song_even_after_replay(tmp_path, extended, first_hit):
    n = (first_hit or 0) + 48
    rows = [attempt(i, 0.9) if i == first_hit else attempt(i) for i in range(1, n + 1)]
    options = dict(teachers=2, allow_extensions=extended, rolling_window=True)
    for _ in range(2):
        with pytest.raises(RuntimeError, match=f"No new qualifying pair in 48 consecutive songs.*after {n} songs"):
            run_for(tmp_path, rows, **options).collect(48)
        saved = read_json(tmp_path / "teacher-search.json")
        assert saved["miss_window"] == {"limit": 48, "misses": 48}
        assert saved["attempts"] == rows
        assert len(saved["admitted"]) == int(first_hit is not None)
        assert not (tmp_path / "teachers.json").exists()
    run_for(tmp_path, rows, **options).collect(48, verify_only=True)


def test_admission_on_last_song_and_after_recheck_resets_window(tmp_path, monkeypatch):
    monkeypatch.setenv("SLIDERS_VIBE_TEACHER_BATCH_SIZE", "4")
    # The first song qualifies only at the review on song four. Song eight
    # is the final chance in the *next* window. Neither hit may be lost.
    rows = [attempt(1, 0.70), *(attempt(n) for n in range(2, 8)), attempt(8, 0.80)]
    path = tmp_path / "teacher-search.json"
    options = dict(teachers=2, allow_extensions=False, rolling_window=True)

    def interrupt(stage, message):
        if message.startswith("Qualified") and len(read_json(path)["attempts"]) == 7:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        run_for(tmp_path, rows, **options, progress=interrupt).collect(4)
    before = read_json(path)
    assert before["miss_window"] == {"limit": 4, "misses": 3}
    assert before["admitted"] == ["teachers-001"]
    for key in ("limit", "misses"):
        window = dict(before["miss_window"], **{key: 0})
        write_json(path, dict(before, miss_window=window))
        with pytest.raises(ValueError, match="Saved song decisions changed"):
            run_for(tmp_path, rows, **options).collect(4)
    write_json(path, before)
    result = run_for(tmp_path, rows, **options).collect(4)
    assert [row["case"]["id"] for row in result["selected"]] == ["teachers-001", "teachers-008"]
    assert result == run_for(tmp_path / "clean", rows, **options).collect(4)


def test_rolling_host_preserves_frozen_legacy_journal_and_manifest(tmp_path):
    rows = [attempt(1, 0.9), attempt(2, 0.9)]
    result = run_for(tmp_path, rows, teachers=2, allow_extensions=False).collect(4)
    assert result == run_for(tmp_path, rows, teachers=2, allow_extensions=False, rolling_window=True).collect(4)
    assert "miss_window" not in read_json(tmp_path / "teacher-search.json")
