import base64
import io
import json
import struct
import subprocess
import wave
from functools import partial
from itertools import pairwise
from pathlib import Path
from shutil import which
from typing import ClassVar

import pytest
from particle_sliders_vibe import (
    ProposalLimit, ProviderRefused, _call, _request_scope, digest, file_digest, read_json, write_json,
)
from particle_sliders_vibe.music_judge import LEGACY_AUDIO_RUBRIC, MUSIC_ONLY_RUBRIC, MusicJudge
from particle_sliders_vibe.music_workflow import (
    LEGACY_BRIEF,
    MusicVibeRun,
    final_checkpoint,
    intact,
    listening_review,
    pin,
    select_music_strength,
)


def fixtures(tmp_path):
    if not which("ffmpeg"):
        pytest.skip("music workflow requires FFmpeg")
    clips = {}
    for name, hz in [("off", 210), ("medium", 450), ("on", 650)]:
        path = tmp_path / f"{name}.mp3"
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={hz}:duration=3",
                str(path),
            ],
            check=True,
        )
        clips[name] = path.read_bytes()
    return clips


class Host:
    identity: ClassVar = {"id": "music3-fixture"}

    def __init__(self, clips):
        self.clips, self.renders = clips, []
        self.fit_calls = 0

    def render(self, settings, path, artifact):
        self.renders.append(settings)
        caption = settings["caption"]
        assert isinstance(settings["lyrics"], str)
        if "confirmation" in settings["case"]:
            assert any(Path(path).parents[2].glob("confirmation-selection.json"))
        if caption.endswith("winner") or (
            artifact and settings["strength"] in (0.5, 1)
        ):
            key = "on" if not artifact or settings["strength"] == 0.5 else "medium"
        else:
            key = "off"
        path.write_bytes(self.clips[key])
        return [settings["seed"]]

    def rows(self, selected):
        return [
            (
                row["winner"]["caption"],
                row["case"]["lyrics"],
                row["winner"]["positive"]["semantic"],
            )
            for row in selected
        ]

    def fit(self, root, rows, steps, seed, progress):
        self.fit_calls += 1
        assert len(rows) == 2
        for caption, lyrics, semantic in rows:
            assert caption.endswith("winner") and lyrics.startswith("[Verse]")
            assert semantic[0] in (seed, seed + 3)
        artifact = root / "test-raw.pt"
        artifact.write_text("fixture RAW")
        return [dict(pin(root, artifact), step=steps)]


def typed_request(route, payload, request_id):
    assert request_id and route == "chat/completions"
    content = payload["messages"][-1]["content"]
    if isinstance(content, str):
        request = json.loads(content)
        scenes = [
            {
                "id": case,
                "lyrics": f"[Verse]\nNew words for {case}",
                "neutral": f"{case} ordinary",
                "treatments": ["alternate", "clear winner", "last"]
                if request["split"] == "teachers"
                else [],
            }
            for case in request["ids"]
        ]
        result = {"scenes": scenes}
    else:
        audio = next(part for part in content if part["type"] == "input_audio")
        wav = base64.b64decode(audio["input_audio"]["data"])
        with wave.open(io.BytesIO(wav)) as recording:
            data = struct.unpack(
                "<" + "h" * (recording.getnframes() * 2),
                recording.readframes(recording.getnframes()),
            )[::2]
        count = sum(left <= 0 < right for left, right in pairwise(data))
        hz = count * 16000 / len(data)
        if "continuous, steady musical pitch" in content[0]["text"]:
            scores = {"effect": 3.9 if 400 < hz < 500 else 0.1}
        elif "effect_increases" in content[0]["text"]:
            scores = {"effect_increases": 0.95, "keeps_context": 0.94}
        else:
            scores = {
                "effect": 3.7 if hz > 550 else 2.6 if hz > 300 else 0.3,
                "broken": 0.05,
                "words_changed": 0.04,
            }
        result = {"heard": "audible fixture waveform", "scores": scores}

    return {
        "model": "audio-fixture",
        "choices": [{"message": {"content": json.dumps(result)}}],
    }


def writer_run(root, request, **kwargs):
    run = MusicVibeRun(root, Host({}), "melody", seed=7, steps=100, request=request, **kwargs)
    run.scope = _request_scope(root, run.spec)
    run.call = partial(_call, root, scope=run.scope, before_replacement=run.before_replacement)
    return run


def invalid_writer(content, finish="stop"):
    return {"choices": [{"finish_reason": finish, "message": {"content": content}}]}


def scene_objects():
    return [
        dict(id=f"teachers-{n:03}", lyrics=f"All the words {n}", neutral="plain",
             treatments=["strong drums", "more guitar", "brisk"])
        for n in range(1, 5)
    ]


def test_recovery_reuses_exhausted_writer_in_receipt_order_with_no_new_charge(tmp_path):
    originals = scene_objects()
    keys, replacements = [], []

    def proposal(route, payload, key):
        rows = [dict(s, neutral=f"take {len(keys)}") for s in originals]
        keys.append(key)
        return invalid_writer(json.dumps({"scenes": rows})[:-2] + " collaboration}")

    run = writer_run(tmp_path, proposal, before_replacement=lambda *args: replacements.append(args))
    with pytest.raises(ValueError, match="JSON completion"):
        run.write_cases("teachers", 0, 4, [])
    assert len(set(keys)) == 3
    assert replacements == [("write", 1, keys[0]), ("write", 2, keys[1])]
    originals_on_disk = {p.name: file_digest(p) for p in (tmp_path / "calls").iterdir()}

    def no_charge(*args):
        pytest.fail("an exhausted batch cannot spend again")

    with pytest.raises(ProposalLimit):
        writer_run(tmp_path, no_charge).write_cases("teachers", 0, 4, [])
    for _ in range(2):
        restored = writer_run(tmp_path, no_charge, recover_writer=True, before_replacement=no_charge)
        rows = restored.write_cases("teachers", 0, 4, [])
        assert rows == [dict(row, neutral="take 0", seed=7 + 3 * i) for i, row in enumerate(originals)]
    proof, = (tmp_path / "writer-repairs").glob("*.json")
    recovered = read_json(proof)
    assert originals_on_disk[recovered["source"]] == recovered["receipt_sha256"]
    assert {p.name: file_digest(p) for p in (tmp_path / "calls").iterdir()} == originals_on_disk
    write_json(proof, dict(recovered, scenes_sha256="0" * 64))
    with pytest.raises(ValueError, match="recovery changed"):
        restored.write_cases("teachers", 0, 4, [])


@pytest.mark.parametrize("fault", [
    "truncated", "incomplete", "extra", "duplicate", "field", "two tokens", "unknown token",
    "ambiguous", "wrong id", "inside", "length", "reused lyrics",
])
def test_complete_teacher_objects_are_required_for_local_recovery(tmp_path, fault):
    rows = scene_objects()
    if fault == "incomplete":
        rows.pop()
    if fault == "extra":
        rows.append(rows[-1])
    if fault == "field":
        del rows[0]["lyrics"]
    if fault == "wrong id":
        rows[0]["id"] = "other"
    if fault == "reused lyrics":
        rows[0]["lyrics"] = rows[1]["lyrics"]
    prefix = json.dumps({"scenes": rows})[:-2]
    if fault == "duplicate":
        prefix = prefix.replace('"lyrics":', '"lyrics": "old", "lyrics":', 1)
    if fault == "inside":
        prefix = prefix.replace('"neutral":', 'spoiled "neutral":', 1)
    if fault == "truncated":
        prefix = prefix[:-2]
    suffix = {"two tokens": " collaboration extra}", "unknown token": " other}"}
    reply = invalid_writer(prefix + suffix.get(fault, " collaboration}"), "length" if fault == "length" else "stop")
    if fault == "ambiguous":
        reply["choices"] *= 2
    run = writer_run(tmp_path, lambda *_: reply)
    with pytest.raises(ValueError):
        run.write_cases("teachers", 0, 4, [])
    recovered = writer_run(tmp_path, lambda *_: pytest.fail("paid fourth proposal"), recover_writer=True)
    with pytest.raises(ProposalLimit):
        recovered.write_cases("teachers", 0, 4, [])
    assert not (tmp_path / "writer-repairs").exists()


@pytest.mark.parametrize("kind", ["write", "listen"])
@pytest.mark.parametrize("mode", ["content_filter", "refusal", "legacy", "legacy-invalid"])
def test_refusal_is_final_even_with_retry_pending_and_saved_receipts(tmp_path, kind, mode):
    requests = []
    answer = invalid_writer("private provider text", "content_filter" if mode == "content_filter" else "stop")
    if mode != "content_filter":
        answer["choices"][0]["message"]["refusal"] = "private reason"
    result = {"body": answer, "sha256": digest(answer)} if kind == "listen" else answer

    def request(key):
        requests.append(key)
        return result

    def forbidden(*args):
        pytest.fail("a refusal must never be validated or replaced")

    call = partial(_call, tmp_path, kind, {"input": 1}, request, validate=forbidden,
                   before_replacement=forbidden, proposal_limit=2)
    with pytest.raises(ProviderRefused):
        call()
    receipt, = (tmp_path / "calls").glob("*.json")
    record = read_json(receipt)
    assert record["status"] == "refused" and "private" not in receipt.read_text()
    if mode == "legacy":
        write_json(receipt, dict(record, status="failed", provider="Music training provider"))
    if mode == "legacy-invalid":
        record.pop("http_status")
        write_json(receipt, dict(record, status="failed", invalid_proposal=True, result=result))
    before = receipt.read_bytes()
    for retry in (False, True):
        with pytest.raises(ProviderRefused):
            call(retry_pending=retry)
    assert requests == [record["request_id"]] and receipt.read_bytes() == before
    assert list((tmp_path / "calls").glob("*.json")) == [receipt]


def test_recover_writer_cannot_salvage_an_earlier_reply_after_refusal(tmp_path):
    keys = []

    def request(route, payload, key):
        keys.append(key)
        if len(keys) == 1:
            return invalid_writer(json.dumps({"scenes": scene_objects()})[:-2] + " collaboration}")
        return invalid_writer("private", "content_filter")

    for recover in (False, True):
        with pytest.raises(ProviderRefused):
            writer_run(tmp_path, request, recover_writer=recover).write_cases("teachers", 0, 4, [])
    assert len(keys) == 2 and not (tmp_path / "writer-repairs").exists()


def test_recovered_judge_has_only_the_unspent_proposal_and_no_writer_repair(tmp_path):
    keys = []

    class Interrupted(Exception):
        pass

    def stop(*args):
        raise Interrupted

    def judge(route, payload, key):
        keys.append(key)
        return invalid_writer('{"scores":{"effect":1}, "heard":"test" collaboration}')

    def measure(hook=None):
        run = writer_run(tmp_path, judge, recover_writer=True, before_replacement=hook)
        worker = MusicJudge(tmp_path, "melody", "judge", run.call, judge)
        worker.measure([b"sample"], "fixture", {"effect": (1, "test")}, "fixture")

    with pytest.raises(Interrupted):
        measure(stop)
    assert len(keys) == 1
    with pytest.raises(ProposalLimit):
        measure()
    with pytest.raises(ProposalLimit):
        measure()
    assert len(keys) == len(set(keys)) == 2
    assert not (tmp_path / "writer-repairs").exists()


def test_music_fit_binds_the_winning_audio_and_reserves_confirmation(tmp_path):
    host = Host(fixtures(tmp_path))
    directory = tmp_path / "run"

    def run(request=typed_request):
        return MusicVibeRun(
            directory,
            host,
            "higher melody",
            seed=17,
            steps=4,
            teachers=2,
            panel_size=2,
            seconds=3,
            request=request,
        ).fit_and_qualify(4)

    outcome = run()
    assert outcome["strength"] == 0.5
    assert outcome["confirmation_gain"] > outcome["development_gain"] - 1e-9
    assert (
        read_json(directory / "teachers.json")["selected"][0]["winner"]["caption"]
        == "clear winner"
    )
    assert outcome["replay"]["sha256"] == outcome["samples"][0]["on"]["sha256"]
    assert (directory / "leaderboard.md").exists()
    from particle_sliders.calibration import read_calibration
    served = read_calibration(read_json(directory / "calibration.json"))
    assert served.alpha == outcome["strength"] and served.confirmation == "passed"
    assert served.detail["gain"] == outcome["development_gain"]
    assert served.detail["confirmation_gain"] == outcome["confirmation_gain"]
    renders = list(host.renders)

    def offline(*_args):
        pytest.fail("A measured run must reuse its writer and decisions")

    assert run(offline) == outcome
    assert host.renders == renders
    (directory / outcome["samples"][0]["on"]["path"]).write_bytes(b"edited")
    with pytest.raises(ValueError, match="differs from its receipt"):
        run(offline)


def test_music_only_rubric_preserves_evidence_without_lyric_gates(tmp_path):
    host = Host(fixtures(tmp_path))
    directory = tmp_path / "run"
    prompts = []

    def changed_words(route, payload, request_id):
        reply = typed_request(route, payload, request_id)
        content = payload["messages"][-1]["content"]
        if isinstance(content, str):
            return reply
        prompt = content[0]["text"]
        if "effect_increases" in prompt:
            assert "Ignore the lyrics" in prompt and "New words for" not in prompt
            assert "lyrical brief" not in prompt and "unrelated words" not in prompt
            prompts.append(prompt)
        elif "words_changed" in prompt:
            assert "Ignore those differences" in prompt
            msg = reply["choices"][0]["message"]
            result = json.loads(msg["content"])
            result["scores"]["words_changed"] = 1.0
            msg["content"] = json.dumps(result)
        return reply

    def run(request, rubric=MUSIC_ONLY_RUBRIC):
        return MusicVibeRun(
            directory, host, "higher melody", seed=17, steps=4, teachers=2,
            panel_size=2, seconds=3, request=request, advisory_final=True, audio_rubric=rubric,
        ).fit_and_qualify(4)

    outcome = run(changed_words)
    assert prompts and outcome["strength"] == 0.5
    assert read_json(directory / "spec.json")["audio_rubric"] == MUSIC_ONLY_RUBRIC
    assert all(t["intact"] for t in read_json(directory / "strength-search.json"))
    assert read_json(directory / "confirmation.json")["intact"]
    detail = read_json(directory / "calibration.json")["alpha_detail"]
    assert detail["audio_rubric"] == MUSIC_ONLY_RUBRIC and detail["confirmation"] == "passed"
    assert all(p[side]["words_changed"] == 1 for p in detail["listening_review"] for side in ("off", "on"))
    assert "changed words" not in (directory / "leaderboard.md").read_text()
    assert all(read_json(p)["inputs"]["protocol"] == MUSIC_ONLY_RUBRIC
               for p in (directory / "calls").glob("*.json") if read_json(p)["kind"] == "listen")

    def offline(*args):
        pytest.fail("paid request repeated")

    assert run(offline) == outcome
    with pytest.raises(ValueError, match="spec.json"):
        run(offline, LEGACY_AUDIO_RUBRIC)


def test_lyric_independence_requires_a_known_rubric_and_keeps_defect_checks():
    off = dict(effect=.35, broken=.25, words_changed=.99)
    on = dict(effect=.6, broken=.26, words_changed=1)
    assert not intact(off)
    assert intact(off, MUSIC_ONLY_RUBRIC) and not intact(on, MUSIC_ONLY_RUBRIC)
    with pytest.raises(ValueError, match="rubric"):
        intact(off, "unspecified")
    pair = dict(off_reading=dict(scores=off), on_reading=dict(scores=on))
    trial = dict(pairs=[pair, pair], intact=False, mean_gain=.25)
    assert listening_review(trial, audio_rubric=MUSIC_ONLY_RUBRIC) == [dict(off=off, on=on)] * 2
    with pytest.raises(ValueError, match="summary"):
        listening_review(dict(trial, intact=True), audio_rubric=MUSIC_ONLY_RUBRIC)
    off["words_changed"] = None
    with pytest.raises(ValueError, match="scores"):
        listening_review(trial, audio_rubric=MUSIC_ONLY_RUBRIC)


def test_only_the_final_update_gets_an_alpha_search_even_when_one_fails(tmp_path):
    class Checkpoints(Host):
        def fit(self, root, rows, steps, seed, progress):
            final, = super().fit(root, rows, steps, seed, progress)
            # Recovery snapshots can arrive in any order.
            return [dict(final, step=400), final, dict(final, step=800), dict(final, step=1200)]

        def render(self, settings, path, artifact):
            if artifact:
                assert settings["raw"]["step"] == 1600
            history = super().render(settings, path, artifact)
            if artifact and settings["strength"] == 1:
                path.write_bytes(self.clips["off"])
            return history

    host = Checkpoints(fixtures(tmp_path))
    run = MusicVibeRun(tmp_path / "music", host, "drum break", seed=17, steps=1600,
                       teachers=2, seconds=3, panel_size=2, request=typed_request)
    outcome = run.fit_and_qualify(4)
    assert outcome["raw"]["step"] == 1600 and outcome["strength"] == 0.5
    trials = read_json(run.root / "strength-search.json")
    assert [t["strength"] for t in trials] == [0.25, 0.5, 0.75, 1]
    assert trials[-1]["mean_gain"] == 0
    assert all(t["raw"] == outcome["raw"] for t in trials)
    development = [s for s in host.renders if s["case"].startswith("development-")]
    assert [s["strength"] for s in development] == [0, 0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1, 1]
    assert not (run.root / "checkpoint-screen.json").exists()
    gallery = (run.root / "leaderboard.md").read_text()
    assert "Strength search at final update 1600" in gallery and "Development checkpoints" not in gallery
    # A search from a legacy run is immutable. Never pay to re-test it.
    trials[0]["raw"]["step"] = 400
    write_json(run.root / "strength-search.json", trials)
    before = list(host.renders)
    with pytest.raises(ValueError, match="different checkpoint"):
        run.fit_and_qualify(4)
    assert host.renders == before


@pytest.mark.parametrize("updates", [[], [400, 800, 1200], [1600, 1600]])
def test_final_checkpoint_must_exist_exactly_once(updates):
    with pytest.raises(ValueError, match="final music checkpoint at update 1600"):
        final_checkpoint([{"step": step} for step in updates], 1600)


def test_alpha_search_rejects_damage_and_prefers_the_lower_strength_on_a_tie():
    raw = {"step": 1600}
    trials = [
        dict(raw=raw, strength=alpha, mean_gain=gain, intact=ok)
        for alpha, gain, ok in [(0.25, 0, True), (0.5, 0.3, True), (0.75, 0.3, True), (1, 0.8, False)]
    ]
    assert select_music_strength(raw, trials)["strength"] == 0.5
    with pytest.raises(ValueError, match="full strength search"):
        select_music_strength(raw, trials[1:])
    with pytest.raises(ValueError, match="final music checkpoint"):
        select_music_strength({"step": 400}, trials)
    assert select_music_strength(raw, [dict(t, mean_gain=0) for t in trials])["strength"] == 0.25
    negative = [dict(t, mean_gain=t["mean_gain"] - 0.5) for t in trials]
    assert select_music_strength(raw, negative)["strength"] == 0.5
    for invalid in (None, True, float("nan"), -1.01, 1.01):
        with pytest.raises(RuntimeError, match="No intact, measured"):
            select_music_strength(raw, [dict(t, mean_gain=invalid) for t in trials])
    with pytest.raises(RuntimeError, match="No intact, measured"):
        select_music_strength(raw, [dict(t, intact=False) for t in trials])


def test_legacy_run_keeps_its_prompt_binding_and_listening_interval(tmp_path):
    host = Host(fixtures(tmp_path))
    directory = tmp_path / "old-run"
    directory.mkdir()
    kwargs = {"seed": 17, "steps": 4, "teachers": 2, "panel_size": 2}
    old_spec = MusicVibeRun(directory, host, "higher melody", seconds=3, **kwargs).spec
    old_spec["writer_brief_sha256"] = digest(LEGACY_BRIEF)
    spec_path = directory / "spec.json"
    write_json(spec_path, old_spec)
    original = spec_path.read_bytes()

    def request(route, payload, request_id):
        content = payload["messages"][-1]["content"]
        if isinstance(content, str):
            assert payload["messages"][0]["content"] == LEGACY_BRIEF
            assert "previous_ratings" not in json.loads(content)
        return typed_request(route, payload, request_id)

    outcome = MusicVibeRun(
        directory, host, "higher melody", request=request, **kwargs
    ).fit_and_qualify(4)
    assert outcome["seconds"] == 3
    assert spec_path.read_bytes() == original


@pytest.mark.parametrize("model", ["ace-music-v1-flash", "minimax-music3", "yue2-3b", "yue2-ftw-4.6b"])
def test_native_music_cli_takes_one_vibe_and_the_local_checkpoint(tmp_path, monkeypatch, model):
    from particle_sliders_vibe import music_cli

    calls = []

    def train(model, options, out, **kwargs):
        calls.append((model, options, out, kwargs["vibe"], kwargs["max_attempts"]))
        return {"strength": 0.25, "confirmation_gain": 0.4}

    monkeypatch.setattr(music_cli, "train", train)
    location = "cache_dir" if model.startswith("yue2-") else "model_dir"
    args = ["--" + location.replace("_", "-"), str(tmp_path), "--vibe", "big drums", "--out", str(tmp_path)]
    music_cli.product_main(model, args)
    music_cli.main(["train", "--model", model, *args, "--review-after", "40"])
    music_cli.product_main(model, [*args, "--max-attempts", "40"])
    assert calls == [(model, {location: str(tmp_path)}, tmp_path, "big drums", point)
                     for point in (48, 40, 40)]


def test_listening_warnings_must_match_complete_scores():
    off = dict(effect=0.25, broken=0.1, words_changed=0.2)
    on = dict(effect=0.75, broken=0.2, words_changed=0.4)
    pair = dict(off_reading=dict(scores=off), on_reading=dict(scores=on))
    trial = dict(mean_gain=0.5, intact=False, pairs=[pair, pair])
    assert listening_review(trial) == [dict(off=off, on=on)] * 2
    for invalid in (dict(trial, mean_gain=-0.25), dict(trial, intact=True), dict(trial, pairs=[])):
        with pytest.raises(ValueError):
            listening_review(invalid)
    for bad in (None, False, -1, 1.1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            listening_review(dict(trial, pairs=[pair, dict(pair, on_reading=dict(scores=dict(on, effect=bad)))]))


@pytest.mark.parametrize(("improved", "fresh_gain", "warning"), [
    (True, None, None), (False, 0, None), (True, -0.05, None),
    (True, None, "words_changed"), (True, None, "broken"),
])
def test_playback_uses_the_calibrated_serving_copy_once(tmp_path, improved, fresh_gain, warning):
    from particle_sliders.calibration import load_calibration

    class Native(Host):
        identity = {"id": "yue2-ftw-4.6b", "native_export": "calibrated-audio-v1"}

        def fit(self, root, rows, steps, seed, progress):
            # A tiny safetensors header is sufficient for the byte-preserving stamp.
            (root / "fit").mkdir(exist_ok=True)
            raw = root / "fit" / "test.safetensors"
            record = {"model": self.identity["id"], "completed_steps": steps}
            header = json.dumps({"__metadata__": {"audio_slider": json.dumps(record)}}).encode()
            raw.write_bytes(struct.pack("<Q", len(header)) + header + b"weights")
            return [dict(pin(root, raw), step=steps)]

        def render(self, settings, path, artifact):
            if settings.get("published"):
                assert settings["strength"] == 1 and settings["replay"]
                settings = dict(settings, strength=load_calibration(artifact).dose(settings["strength"]))
            history = super().render(settings, path, artifact)
            if artifact and not improved:
                path.write_bytes(self.clips["off"])
            return history

    class Run(MusicVibeRun):
        def read_clip(self, case, ref):
            pcm, reading = super().read_clip(case, ref)
            if fresh_gain is not None and case["id"].startswith("confirmation-"):
                strength = read_json((self.root / ref["path"]).with_name("receipt.json"))["settings"]["strength"]
                effect = 0.25 + (fresh_gain if strength else 0)
                reading = dict(reading, scores=dict(reading["scores"], effect=effect))
            if warning and case["id"].startswith("confirmation-"):
                settings = read_json((self.root / ref["path"]).with_name("receipt.json"))["settings"]
                if settings["strength"] and (warning == "broken" or case["id"] == "confirmation-002"):
                    reading = dict(reading, scores=dict(reading["scores"], **{warning: 0.4}))
            return pcm, reading

    host = Native(fixtures(tmp_path))
    run = Run(tmp_path / "music", host, "drum break", seed=1, steps=4,
              teachers=2, seconds=3, panel_size=2, request=typed_request)
    if warning:
        with pytest.raises(RuntimeError, match="held-out"):
            run.fit_and_qualify(4)
        original = {p: file_digest(p) for p in run.root.rglob("*") if p.is_file()}
        prior = host.identity
        host.identity = dict(prior, loader="advisory")
        run = Run(run.root, host, "drum break", seed=1, steps=4, teachers=2, seconds=3,
                  panel_size=2, advisory_final=True, request=lambda *_: pytest.fail("Repeated a paid call"))
        with pytest.raises(ValueError, match="different evidence"):
            run.fit_and_qualify(4)
        host.previous_identity = prior
    result = run.fit_and_qualify(4)
    assert result["raw"]["step"] == 4
    adapter = run.root / result["adapter"]["path"]
    assert adapter.read_bytes().endswith(b"weights")
    assert load_calibration(adapter).alpha == (0.5 if improved else 0.25)
    if warning:
        assert all(file_digest(path) == sha for path, sha in original.items())
        assert read_json(run.root / "loader-transition.json") == dict(
            original=digest(prior), current=digest(host.identity))
        assert result["model"] == host.identity
        detail = load_calibration(adapter).detail
        assert detail["confirmation"] == ("mixed" if warning == "words_changed" else "failed")
        assert detail["listening_review"][1]["on"][warning] == 0.4
        assert "Listen to song 2" in (run.root / "leaderboard.md").read_text()
    if not improved:
        assert result["development_gain"] == 0
    if fresh_gain is not None:
        assert result["confirmation_gain"] == pytest.approx(fresh_gain)
        assert load_calibration(adapter).detail["confirmation_gain"] == result["confirmation_gain"]
        assert "No measured improvement" in (run.root / "leaderboard.md").read_text()
    assert result["replay"]["sha256"] == result["samples"][0]["on"]["sha256"]
    assert run.fit_and_qualify(4) == result
    adapter.write_bytes(b"altered")
    with pytest.raises(ValueError, match="differs"):
        run.fit_and_qualify(4)


@pytest.mark.parametrize("kind", ["write", "listen"])
def test_only_a_confirmed_temporary_error_envelope_can_retry_a_failed_200(tmp_path, kind):
    from particle_sliders_vibe import TemporaryServiceError, refused_music_receipt

    keys = []

    def outage(key):
        keys.append(key)
        raise TemporaryServiceError("fixture")

    with pytest.raises(TemporaryServiceError):
        _call(tmp_path, kind, {}, outage)
    receipt, = (tmp_path / "calls").glob("*.json")
    failed = read_json(receipt)
    assert failed["http_status"] == 200 and failed["status"] == "failed"
    assert not refused_music_receipt(failed)
    for altered in (dict(failed, failure_kind=None), dict(failed, status="refused"), dict(failed, result={})):
        write_json(receipt, altered)
        with pytest.raises(ProviderRefused):
            _call(tmp_path, kind, {}, outage)
    write_json(receipt, failed)
    _call(tmp_path, kind, {}, lambda key: keys.append(key) or {"ok": True})
    assert len(keys) == 2 and keys[0] == keys[1]
    assert read_json(receipt)["status"] == "done"


def test_music_keeps_writing_in_stable_batches_and_rechecks_pairs(tmp_path, monkeypatch):
    """A teacher shortfall must never truncate a writer batch or bypass pair checks."""
    monkeypatch.setenv("SLIDERS_VIBE_TEACHER_BATCH_SIZE", "4")
    requests = []

    def writer(route, payload, key):
        requests.append(json.loads(payload["messages"][-1]["content"]))
        return typed_request(route, payload, key)

    class Run(MusicVibeRun):
        def render(self, case, caption):
            return (case["id"], caption)

        def read_clip(self, case, ref):
            scene, caption = ref
            val = .1 if caption == case["neutral"] else .625
            broken = 1. if scene in ("teachers-003", "teachers-004") else 0.
            if caption == "last":
                val = .05
            return b"audio", {"scores": {"effect": val, "broken": broken, "words_changed": 0.}}

    class Judge:
        def pair(self, neutral, positive, *args):
            assert positive[1] != "last"
            match = .59 if neutral[0] == "teachers-002" else .7
            return {"scores": {"effect_increases": match, "keeps_context": .8}}

    run = Run(tmp_path, Host({}), "bright", seed=7, steps=10, teachers=2, request=writer)
    run.scope = _request_scope(tmp_path, run.spec)
    run.call = partial(_call, tmp_path, scope=run.scope)
    run.judge = Judge()
    selected = run.collect(3)
    assert [row["case"]["id"] for row in selected["selected"]] == ["teachers-001", "teachers-005"]
    assert [row["case"]["seed"] for row in selected["selected"]] == [7, 19]
    assert [r["ids"] for r in requests] == [
        [f"teachers-{i:03d}" for i in range(1, 5)], [f"teachers-{i:03d}" for i in range(5, 9)],
    ]
    assert len(requests[1]["seen"]) == len(requests[1]["previous_ratings"]) == 4
    log = read_json(tmp_path / "teacher-search.json")
    assert len(log["attempts"]) == 5
    assert log["admission"]["minimum_score"] == 60
    assert [r["after"] for r in log["admission"]["changes"]] == [3, 4, 5]
    assert run.collect(3) == selected and len(requests) == 2


@pytest.mark.parametrize("allow_extensions", [True, False])
def test_refill_both_music_panels_from_off_scores_and_replay_without_spending(tmp_path, allow_extensions):
    class Panels(Host):
        def render(self, settings, path, artifact):
            result = super().render(settings, path, artifact)
            split, case = settings["case"].rsplit("-", 1)
            if split != "teachers" and not settings["strength"] and 2 <= int(case) <= 4:
                path.write_bytes(self.clips["on"])  # Already strong before applying the slider.
            return result

    host = Panels(fixtures(tmp_path))
    calls = []

    def request(route, payload, request_id):
        data = payload["messages"][-1]["content"]
        if isinstance(data, str):
            calls.append(json.loads(data))
        return typed_request(route, payload, request_id)

    def train(request):
        return MusicVibeRun(tmp_path / "music", host, "brighter", seed=17, steps=4, teachers=2,
                            panel_size=2, seconds=3, request=request, allow_extensions=allow_extensions
                            ).fit_and_qualify(4)

    if not allow_extensions:
        with pytest.raises(RuntimeError, match="Too few intact, vibe-neutral"):
            train(request)
        assert [r["split"] for r in calls] == ["teachers", "development", "confirmation"]
        assert not (tmp_path / "music" / "extra-panels").exists()
        with pytest.raises(RuntimeError, match="Too few intact, vibe-neutral"):
            train(lambda *_: pytest.fail("repeated a paid call"))
        return

    result = train(request)
    root = tmp_path / "music"
    assert [r["split"] for r in calls] == [
        "teachers", "development", "confirmation", "development", "confirmation"
    ]
    assert [len(r["seen"]) for r in calls] == [0, 2, 6, 10, 12]
    plan = read_json(root / "panels.json")
    assert read_json(root / "confirmation-selection.json")["panels_sha256"] == digest(plan["confirmation"])
    for split in ("development", "confirmation"):
        assert len(plan[split]) == 4
        extra = read_json(root / f"extra-panels/{split}-004.json")
        assert [r["id"] for r in extra] == [f"{split}-005", f"{split}-006"]
        assert extra[0]["seed"] == plan[split][-1]["seed"] + 3
    for trial in read_json(root / "strength-search.json"):
        assert [p["case"]["id"] for p in trial["pairs"]] == ["development-001", "development-005"]
    assert [p["case"]["id"] for p in result["samples"]] == ["confirmation-001", "confirmation-005"]
    before = list(host.renders)
    assert train(lambda *_: pytest.fail("repeated a paid call")) == result
    assert host.renders == before
