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
    ProposalLimit,
    ProviderRefused,
    _call,
    _request_scope,
    digest,
    file_digest,
    read_json,
    write_json,
)
from particle_sliders_vibe.music_judge import (
    LEGACY_AUDIO_RUBRIC,
    MAX_JSON_PROPOSALS,
    MUSIC_ONLY_RUBRIC,
    MusicJudge,
)
from particle_sliders_vibe.music_workflow import (
    LEGACY_BRIEF,
    PREVIEW_METHOD,
    MusicVibeRun,
    final_checkpoint,
    intact,
    listening_review,
    pin,
    preview_alpha,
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


@pytest.mark.parametrize("kind", ["write", "listen"])
@pytest.mark.parametrize("restart", [False, True])
def test_malformed_completions_retry_the_same_input_and_replay_only_the_valid_answer(
    tmp_path, kind, restart
):
    requests, replacements = [], []

    def send(route, payload, key):
        requests.append((key, payload))
        if len(requests) <= 3:
            return dict(invalid_writer('{"truncated":'), model="fixture")
        assert len(requests) == 4
        answer = ({"scenes": scene_objects()} if kind == "write"
                  else {"scores": {"effect": 3}, "heard": "strong"})
        return dict(invalid_writer(json.dumps(answer)), model="fixture")

    def replacing(role, attempt, previous):
        assert role == kind and previous == requests[-1][0]
        if restart and attempt == 3 and len(replacements) == 2:
            replacements.append("interrupted")
            raise InterruptedError
        replacements.append(attempt)

    def run():
        task = writer_run(tmp_path, send, before_replacement=replacing)
        if kind == "write":
            return task.write_cases("teachers", 0, 4, [])
        judge = MusicJudge(tmp_path, "melody", "judge", task.call, send)
        return judge.measure([b"sample"], "fixture", {"effect": (4, "test")}, "fixture")

    if restart:
        with pytest.raises(InterruptedError):
            run()
        assert len(requests) == len(list((tmp_path / "calls").iterdir())) == 3
    result = run()
    if kind == "write":
        assert result == [dict(scene, seed=7 + 3 * i) for i, scene in enumerate(scene_objects())]
    else:
        assert result["scores"] == {"effect": .75}
    assert run() == result
    assert len(requests) == len({key for key, _ in requests}) == 4
    assert len({digest(body) for _, body in requests}) == 1
    records = {read_json(p)["request_id"]: read_json(p) for p in (tmp_path / "calls").iterdir()}
    assert len(records) == 4
    for i, (key, _) in enumerate(requests):
        record = records[key]
        assert record["inputs"].get("proposal_attempt", 0) == i
        assert record["status"] == ("done" if i == 3 else "failed")
        assert bool(record.get("invalid_proposal")) == (i != 3)


def save_legacy_writer_batch(run):
    """Reproduce the three failed receipts left by the original worker."""
    def stop_at_old_limit(kind, attempt, previous_id):
        if attempt == 3:
            raise InterruptedError
        if run.before_replacement:
            run.before_replacement(kind, attempt, previous_id)

    run.call = partial(run.call, before_replacement=stop_at_old_limit)
    with pytest.raises(InterruptedError):
        run.write_cases("teachers", 0, 4, [])


def assert_new_proposal_required(root):
    # An offline verifier cannot buy a replacement or use a partial scene.
    def offline(kind, attempt, previous_id):
        assert (kind, attempt) == ("write", 3)
        raise InterruptedError

    recovered = writer_run(root, lambda *_: pytest.fail("paid proposal"),
                           recover_writer=True, before_replacement=offline)
    with pytest.raises(InterruptedError):
        recovered.write_cases("teachers", 0, 4, [])
    assert not (root / "writer-repairs").exists()
    assert len(list((root / "calls").iterdir())) == 3


@pytest.mark.parametrize("kind", ["write", "listen"])
def test_malformed_completion_budget_survives_restarts(tmp_path, kind):
    keys = []

    def malformed(route, payload, key):
        keys.append(key)
        return dict(invalid_writer("private broken JSON"), model="fixture")

    for _ in range(2):
        task = writer_run(tmp_path, malformed)
        with pytest.raises(ProposalLimit, match="invalid JSON") as error:
            if kind == "write":
                task.write_cases("teachers", 0, 4, [])
            else:
                judge = MusicJudge(tmp_path, "melody", "judge", task.call, malformed)
                judge.measure([b"clip"], "fixture", {"effect": (4, "test")}, "fixture")
        assert "private" not in str(error.value)
        assert len(keys) == len(set(keys)) == MAX_JSON_PROPOSALS
        assert len(list((tmp_path / "calls").iterdir())) == MAX_JSON_PROPOSALS


def test_native_music_retries_use_backoff_and_stop_on_provider_errors(tmp_path, monkeypatch):
    from particle_sliders_vibe import ProviderRejected, music_judge, music_workflow

    waits, keys = [], []
    monkeypatch.setenv("NANOGPT_API_KEY", "fixture")
    monkeypatch.setattr(music_workflow.time, "sleep", waits.append)

    def answer(request, timeout):
        keys.append(request.get_header("Idempotency-key"))
        if len(keys) == 4:
            return io.BytesIO(b'{"error":{"code":"invalid_api_key"}}')
        return io.BytesIO(json.dumps(invalid_writer("unreadable")).encode())

    monkeypatch.setattr(music_judge, "urlopen", answer)
    task = writer_run(tmp_path, music_judge.nano_request)
    with pytest.raises(ProviderRejected):
        task.write_cases("teachers", 0, 4, [])
    with pytest.raises(ProviderRefused):
        task.write_cases("teachers", 0, 4, [])
    assert waits == [5, 10, 20]
    assert None not in keys and len(keys) == len(set(keys)) == 4


@pytest.mark.parametrize("failure", ["pending", "refusal", "tampered"])
def test_saved_writer_failures_cannot_authorize_another_send(tmp_path, failure):
    # Even a locally recoverable first reply cannot bypass a later refusal
    # or a transport attempt whose outcome is unknown.
    answer = invalid_writer(json.dumps({"scenes": scene_objects()})[:-2] + " collaboration}")
    save_legacy_writer_batch(writer_run(tmp_path, lambda *_: answer))
    keys = []

    def send(route, payload, key):
        keys.append(key)
        if failure == "pending":
            raise TimeoutError
        return invalid_writer("private", "content_filter")

    if failure == "tampered":
        path = next(p for p in (tmp_path / "calls").iterdir()
                    if read_json(p)["inputs"].get("proposal_attempt") == 2)
        write_json(path, dict(read_json(path), request_id="0" * 64))
        expected = ValueError
    else:
        with pytest.raises(TimeoutError if failure == "pending" else ProviderRefused):
            writer_run(tmp_path, send).write_cases("teachers", 0, 4, [])
        expected = RuntimeError if failure == "pending" else ProviderRefused
    with pytest.raises(expected):
        writer_run(tmp_path, send, recover_writer=True).write_cases("teachers", 0, 4, [])
    assert len(keys) == (0 if failure == "tampered" else 1)
    assert not (tmp_path / "writer-repairs").exists()


def test_recovery_reuses_exhausted_writer_in_receipt_order_with_no_new_charge(tmp_path):
    originals = scene_objects()
    keys, replacements = [], []

    def proposal(route, payload, key):
        rows = [dict(s, neutral=f"take {len(keys)}") for s in originals]
        keys.append(key)
        return invalid_writer(json.dumps({"scenes": rows})[:-2] + " collaboration}")

    run = writer_run(tmp_path, proposal, before_replacement=lambda *args: replacements.append(args))
    save_legacy_writer_batch(run)
    assert len(set(keys)) == 3
    assert replacements == [("write", 1, keys[0]), ("write", 2, keys[1])]
    originals_on_disk = {p.name: file_digest(p) for p in (tmp_path / "calls").iterdir()}

    def no_charge(*args):
        pytest.fail("an exhausted batch cannot spend again")

    for recover in (True, False):
        restored = writer_run(tmp_path, no_charge, recover_writer=recover, before_replacement=no_charge)
        rows = restored.write_cases("teachers", 0, 4, [])
        assert rows == [dict(row, neutral="take 0", seed=7 + 3 * i) for i, row in enumerate(originals)]
    proof, = (tmp_path / "writer-repairs").glob("*.json")
    recovered = read_json(proof)
    assert originals_on_disk[recovered["source"]] == recovered["receipt_sha256"]
    assert {p.name: file_digest(p) for p in (tmp_path / "calls").iterdir()} == originals_on_disk
    write_json(proof, dict(recovered, scenes_sha256="0" * 64))
    with pytest.raises(ValueError, match="recovery changed"):
        restored.write_cases("teachers", 0, 4, [])


def test_recover_exact_writer_suffix_preserves_complete_objects(tmp_path):
    scenes = scene_objects()
    # The same string within a scene is content and must remain intact.
    scenes[1]["neutral"] = "A complete description 带动"
    text = json.dumps({"scenes": scenes}, ensure_ascii=False)
    proposals = iter([text[:-2] + "带动]}", text[:-2] + "箍", text[:-2] + "带动}"])
    run = writer_run(tmp_path, lambda *_: invalid_writer(next(proposals)))
    save_legacy_writer_batch(run)
    originals = {p.name: file_digest(p) for p in (tmp_path / "calls").iterdir()}
    assert len(originals) == 3

    def never(*args):
        pytest.fail("unexpected paid work")

    for _ in range(2):
        run = writer_run(tmp_path, never, recover_writer=True, before_replacement=never)
        assert run.write_cases("teachers", 0, 4, []) == [
            dict(x, seed=7 + 3 * i) for i, x in enumerate(scenes)
        ]
    log, = (tmp_path / "writer-repairs").glob("*.json")
    record = read_json(log)
    assert record["method"] == "complete-teacher-objects-v2"
    assert originals[record["source"]] == record["receipt_sha256"]
    assert record["scenes_sha256"] == digest(scenes)
    assert {p.name: file_digest(p) for p in (tmp_path / "calls").iterdir()} == originals


@pytest.mark.parametrize("suffix", [
    "箍", "带动", "带动}", "带动]", "带动带动]}", "带动 extra]}", "unknown]}", "带动]}{}",
])
def test_reject_incomplete_or_unknown_writer_suffix(tmp_path, suffix):
    text = json.dumps({"scenes": scene_objects()})[:-2] + suffix
    run = writer_run(tmp_path, lambda *_: invalid_writer(text))
    save_legacy_writer_batch(run)
    assert_new_proposal_required(tmp_path)


def test_new_writer_suffix_does_not_change_previously_recovered_objects(tmp_path):
    original = scene_objects()
    older = [dict(row, neutral="old choice") for row in original]
    proposals = iter([
        json.dumps({"scenes": original})[:-2] + "带动]}",
        json.dumps({"scenes": older})[:-2] + " collaboration}",
        "invalid",
    ])
    run = writer_run(tmp_path, lambda *_: invalid_writer(next(proposals)))
    save_legacy_writer_batch(run)
    saved = {read_json(p)["inputs"].get("proposal_attempt", 0): p for p in (tmp_path / "calls").iterdir()}
    binding = read_json(saved[0])["inputs"]
    proof = {"method": "complete-teacher-objects-v1", "source": saved[1].name,
             "receipt_sha256": file_digest(saved[1]), "scenes_sha256": digest(older)}
    log = tmp_path / "writer-repairs" / (digest(binding) + ".json")
    write_json(log, proof)
    recovered = writer_run(tmp_path, lambda *_: pytest.fail("paid fourth proposal"), recover_writer=True)
    cases = recovered.write_cases("teachers", 0, 4, [])
    assert cases == [dict(row, seed=7 + 3 * i) for i, row in enumerate(older)]
    assert read_json(log) == proof
    for changed in (dict(proof, source="not-a-receipt"), dict(proof, method=[]), None, [], "bad proof"):
        write_json(log, changed)
        with pytest.raises(ValueError, match="recovery changed"):
            recovered.write_cases("teachers", 0, 4, [])
        assert read_json(log) == changed


@pytest.mark.parametrize("method", ["complete-teacher-objects-v1", "complete-teacher-objects-v2"])
def test_recovery_recomputes_choice_instead_of_trusting_proof_source(tmp_path, method):
    scenes = scene_objects()
    later = [dict(row, neutral="later choice") for row in scenes]
    attempts = iter([scenes, later, later])

    def reply(*args):
        return invalid_writer(json.dumps({"scenes": next(attempts)})[:-2] + " collaboration}")

    save_legacy_writer_batch(writer_run(tmp_path, reply))
    calls = {read_json(p)["inputs"].get("proposal_attempt", 0): p for p in (tmp_path / "calls").iterdir()}
    log = tmp_path / "writer-repairs" / (digest(read_json(calls[0])["inputs"]) + ".json")
    # The receipt and scene hashes match a real response. Neither version
    # could legitimately have selected it ahead of the first complete one.
    proof = {"method": method, "source": calls[1].name,
             "receipt_sha256": file_digest(calls[1]), "scenes_sha256": digest(later)}
    write_json(log, proof)
    run = writer_run(tmp_path, lambda *_: pytest.fail("paid fourth proposal"), recover_writer=True)
    with pytest.raises(ValueError, match="recovery changed"):
        run.write_cases("teachers", 0, 4, [])
    assert read_json(log) == proof


@pytest.mark.parametrize("fault", [
    "truncated", "incomplete", "extra", "duplicate", "field", "two tokens", "unknown token",
    "ambiguous", "wrong id", "inside", "length", "reused lyrics",
])
@pytest.mark.parametrize("trailer", [" collaboration}", "带动]}"])
def test_complete_teacher_objects_are_required_for_local_recovery(tmp_path, fault, trailer):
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
    reply = invalid_writer(prefix + suffix.get(fault, trailer), "length" if fault == "length" else "stop")
    if fault == "ambiguous":
        reply["choices"] *= 2
    run = writer_run(tmp_path, lambda *_: reply)
    save_legacy_writer_batch(run)
    assert_new_proposal_required(tmp_path)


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


@pytest.mark.parametrize("trailer", [" collaboration}", "带动]}"])
def test_recover_writer_cannot_salvage_an_earlier_reply_after_refusal(tmp_path, trailer):
    keys = []

    def request(route, payload, key):
        keys.append(key)
        if len(keys) == 1:
            return invalid_writer(json.dumps({"scenes": scene_objects()})[:-2] + trailer)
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
    with pytest.raises(ValueError, match="returned model"):
        measure()
    with pytest.raises(ProposalLimit):
        measure()
    assert len(keys) == len(set(keys)) == 2
    assert not (tmp_path / "writer-repairs").exists()


def test_music_fit_chooses_strength_then_saves_unjudged_pairs(tmp_path):
    host = Host(fixtures(tmp_path))
    directory = tmp_path / "run"

    events = []

    def request_before_previews(*args):
        assert events[-1][0] != "confirm", "The preview stage must not contact the provider"
        return typed_request(*args)

    class PreviewRun(MusicVibeRun):
        def read_clip(self, case, ref):
            assert not case["id"].startswith("confirmation-")
            return super().read_clip(case, ref)

    def run(request=request_before_previews):
        return PreviewRun(
            directory,
            host,
            "higher melody",
            progress=lambda *event: events.append(event),
            seed=17,
            steps=4,
            teachers=2,
            panel_size=2,
            seconds=3,
            request=request,
        ).fit_and_qualify(4)

    outcome = run()
    assert outcome["strength"] == 0.5
    assert "confirmation_gain" not in outcome and outcome["development_gain"] > 0
    samples = read_json(directory / "confirmation.json")
    assert samples == dict(raw=outcome["raw"], strength=0.5, scored=False, pairs=outcome["samples"])
    assert len(samples["pairs"]) == 2
    assert all(set(pair) == {"case", "off", "on"} for pair in outcome["samples"])
    assert [pair["case"] for pair in outcome["samples"]] == read_json(directory / "panels.json")["confirmation"]
    assert [(s["case"], s["strength"]) for s in host.renders if s["case"].startswith("confirmation-")] == [
        ("confirmation-001", 0), ("confirmation-001", .5),
        ("confirmation-002", 0), ("confirmation-002", .5), ("confirmation-001", .5)]
    assert all("listen" not in text.lower() and "gain" not in text.lower()
               for stage, text in events if stage == "confirm")
    assert "These songs are previews" in (directory / "leaderboard.md").read_text()
    assert (
        read_json(directory / "teachers.json")["selected"][0]["winner"]["caption"]
        == "clear winner"
    )
    assert outcome["replay"]["sha256"] == outcome["samples"][0]["on"]["sha256"]
    assert (directory / "leaderboard.md").exists()
    from particle_sliders.calibration import read_calibration
    served = read_calibration(read_json(directory / "calibration.json"))
    assert served.alpha == outcome["strength"] and served.confirmation == "not-run"
    assert served.detail["gain"] == outcome["development_gain"]
    assert "confirmation_gain" not in served.detail and "listening_review" not in served.detail
    renders = list(host.renders)

    def offline(*_args):
        pytest.fail("A measured run must reuse its writer and decisions")

    assert run(offline) == outcome
    assert host.renders == renders
    (directory / outcome["samples"][0]["on"]["path"]).write_bytes(b"edited")
    with pytest.raises(ValueError, match="differs from its receipt"):
        run(offline)


def test_interrupted_preview_resumes_without_a_provider(tmp_path):
    root = tmp_path / "previews"
    host = Host(fixtures(tmp_path))
    options = dict(seed=17, steps=4, teachers=2, panel_size=2, seconds=3)

    def interrupt(stage, message):
        if stage == "confirm" and "2 of 2" in message:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        MusicVibeRun(root, host, "melody", request=typed_request,
                     progress=interrupt, **options).fit_and_qualify(4)
    assert (root / "confirmation-selection.json").is_file()
    assert not (root / "confirmation.json").exists()
    host.renders.clear()
    resumed = MusicVibeRun(root, host, "melody", request=lambda *_: pytest.fail("Repeated a paid call"), **options)
    result = resumed.fit_and_qualify(4)
    assert len(result["samples"]) == 2 and "confirmation_gain" not in result
    assert [(r["case"], r["strength"], r["replay"]) for r in host.renders] == [
        ("confirmation-002", 0, False), ("confirmation-002", .5, False), ("confirmation-001", .5, True),
    ]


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
    assert read_json(directory / "confirmation.json")["scored"] is False
    detail = read_json(directory / "calibration.json")["alpha_detail"]
    assert detail["audio_rubric"] == MUSIC_ONLY_RUBRIC and detail["confirmation"] == "not-run"
    assert "listening_review" not in detail
    assert all(p[side]["scores"]["words_changed"] == 1
               for t in read_json(directory / "strength-search.json") for p in t["pairs"]
               for side in ("off_reading", "on_reading"))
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
    old_spec.pop("final_samples")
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
    assert len(read_json(directory / "panels.json")["confirmation"]) == 4
    assert len(outcome["samples"]) == 2 and "confirmation_gain" not in outcome


@pytest.mark.parametrize("model", ["ace-music-v1-flash", "minimax-music3", "yue2-3b", "yue2-ftw-4.6b"])
def test_native_music_cli_takes_one_vibe_and_the_local_checkpoint(tmp_path, monkeypatch, model, capsys):
    from particle_sliders_vibe import music_cli

    calls = []

    def train(model, options, out, **kwargs):
        calls.append((model, options, out, kwargs["vibe"], kwargs["max_attempts"]))
        return {"strength": 0.25, "development_gain": 0.4}

    monkeypatch.setattr(music_cli, "train", train)
    location = "cache_dir" if model.startswith("yue2-") else "model_dir"
    args = ["--" + location.replace("_", "-"), str(tmp_path), "--vibe", "big drums", "--out", str(tmp_path)]
    music_cli.product_main(model, args)
    music_cli.main(["train", "--model", model, *args, "--review-after", "40"])
    music_cli.product_main(model, [*args, "--max-attempts", "40"])
    assert calls == [(model, {location: str(tmp_path)}, tmp_path, "big drums", point)
                     for point in (48, 40, 40)]
    for line in capsys.readouterr().out.splitlines():
        assert json.loads(line) == {"outcome": str(tmp_path / "outcome.json"), "strength": .25, "development_gain": .4}


@pytest.mark.parametrize("rubric", [LEGACY_AUDIO_RUBRIC, MUSIC_ONLY_RUBRIC])
def test_legacy_scored_panel_can_resume_without_another_listening_request(tmp_path, rubric):
    host = Host(fixtures(tmp_path))
    root = tmp_path / "legacy"
    options = dict(seed=17, steps=4, teachers=2, panel_size=2, seconds=3, audio_rubric=rubric)
    run = MusicVibeRun(root, host, "melody", request=typed_request, **options)
    run.spec.pop("final_samples")
    write_json(root / "spec.json", run.spec)

    def stop_after_legacy_review(raw, strength, bank):
        pairs = []
        for case in bank[:2]:
            off = run.render(case, case["neutral"], raw=raw)
            on = run.render(case, case["neutral"], strength, raw)
            pairs.append(dict(case=case, off=off, on=on,
                              off_reading=run.read_clip(case, off)[1], on_reading=run.read_clip(case, on)[1]))
        gain = pairs[0]["on_reading"]["scores"]["effect"] - pairs[0]["off_reading"]["scores"]["effect"]
        write_json(root / "confirmation.json", dict(raw=raw, strength=strength, pairs=pairs,
                                                    intact=True, mean_gain=gain))
        raise InterruptedError

    run.fresh_samples = stop_after_legacy_review
    with pytest.raises(InterruptedError):
        run.fit_and_qualify(4)
    original = {p: file_digest(p) for p in root.rglob("*") if p.is_file()}
    prior = host.identity
    host.identity = dict(prior, loader="preview")
    resume = MusicVibeRun(root, host, "melody", request=lambda *_: pytest.fail("Repeated a paid call"), **options)
    with pytest.raises(ValueError, match="different evidence"):
        resume.fit_and_qualify(4)
    host.previous_identities = (prior,)
    other = MUSIC_ONLY_RUBRIC if rubric == LEGACY_AUDIO_RUBRIC else LEGACY_AUDIO_RUBRIC
    with pytest.raises(ValueError, match="different evidence"):
        MusicVibeRun(root, host, "melody", request=lambda *_: pytest.fail("Changed rubric"),
                     **dict(options, audio_rubric=other)).fit_and_qualify(4)
    result = resume.fit_and_qualify(4)
    assert result["confirmation_gain"] > 0
    assert read_json(root / "calibration.json")["alpha_detail"]["confirmation"] == "passed"
    assert read_json(root / "loader-transition.json") == dict(original=digest(prior), current=digest(host.identity))
    assert all(file_digest(path) == sha for path, sha in original.items())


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


@pytest.mark.parametrize("improved", [True, False])
@pytest.mark.parametrize("use_v2", [True, False])
def test_playback_uses_the_calibrated_serving_copy_once(tmp_path, improved, use_v2, request):
    from particle_sliders.calibration import load_calibration
    from particle_sliders_vibe import weight_export

    proof = request.getfixturevalue("v2_proof") if use_v2 else None

    class Native(Host):
        identity = {"id": "yue2-ftw-4.6b", "native_export": "calibrated-audio-v1"}

        def fit(self, root, rows, steps, seed, progress):
            # A tiny safetensors header is sufficient for the byte-preserving stamp.
            (root / "fit").mkdir(exist_ok=True)
            raw = root / "fit" / "test.safetensors"
            record = {"model": self.identity["id"], "completed_steps": steps}
            header = json.dumps({"__metadata__": {"audio_slider": json.dumps(record)}}).encode()
            raw.write_bytes(struct.pack("<Q", len(header)) + header + b"weights")
            if proof:
                write_json(root / "fit/config.json", dict(export_policy=proof["policy"]))
                write_json(root / "fit" / f"{steps:05d}" / "receipt.json",
                           dict(step=steps, raw=pin(root, raw), export_v2=weight_export.bind(raw, proof)))
            return [dict(pin(root, raw), step=steps)]

        def render(self, settings, path, artifact):
            if settings.get("published"):
                assert settings["strength"] == 1 and settings["replay"]
                settings = dict(settings, strength=load_calibration(artifact).dose(settings["strength"]))
            history = super().render(settings, path, artifact)
            if artifact and not improved:
                path.write_bytes(self.clips["off"])
            return history

    host = Native(fixtures(tmp_path))
    run = MusicVibeRun(tmp_path / "music", host, "drum break", seed=1, steps=4,
                       teachers=2, seconds=3, panel_size=2, request=typed_request)
    result = run.fit_and_qualify(4)
    assert result["raw"]["step"] == 4
    adapter = run.root / result["adapter"]["path"]
    assert adapter.read_bytes().endswith(b"weights")
    if proof:
        from particle_sliders.export_v2 import verify_receipt

        assert verify_receipt(adapter) == result["export_v2"] == dict(proof, sha256=file_digest(adapter))
        assert result["export_v2"]["sha256"] != result["raw"]["sha256"]
    else:
        assert "export_v2" not in result
    assert load_calibration(adapter).alpha == (0.5 if improved else 0.25)
    assert load_calibration(adapter).confirmation == "not-run"
    if not improved:
        assert result["development_gain"] == 0
    assert result["replay"]["sha256"] == result["samples"][0]["on"]["sha256"]
    assert run.fit_and_qualify(4) == result
    adapter.write_bytes(b"altered")
    with pytest.raises(ValueError, match="differs"):
        run.fit_and_qualify(4)


def test_preview_calibration_requires_the_best_measured_setting_and_no_final_scores():
    from particle_sliders.calibration import calibrate

    fields = calibrate(.5, method=PREVIEW_METHOD, gain=-.1, intact=True,
                       sweep=[[.25, None], [.5, -.1], [.75, -.1], [1., -.2]])
    assert preview_alpha(fields) == .5
    with pytest.raises(ValueError):
        preview_alpha(dict(fields, alpha=.75))
    for changes in (dict(confirmation="passed"), dict(confirmation_gain=0), dict(listening_review=[]),
                    dict(gain=True), dict(intact=False), dict(gain=.1), dict(sweep=[[.5, -.1]]),
                    dict(audio_rubric="other")):
        with pytest.raises(ValueError):
            preview_alpha(dict(fields, alpha_detail=dict(fields["alpha_detail"], **changes)))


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
def test_refill_development_only_and_replay_unscored_previews_without_spending(tmp_path, allow_extensions):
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
        "teachers", "development", "confirmation", "development"
    ]
    assert [len(r["seen"]) for r in calls] == [0, 2, 6, 8]
    plan = read_json(root / "panels.json")
    assert read_json(root / "confirmation-selection.json")["panels_sha256"] == digest(plan["confirmation"])
    assert len(plan["development"]) == 4
    assert len(plan["confirmation"]) == 2
    extra = read_json(root / "extra-panels/development-004.json")
    assert [r["id"] for r in extra] == ["development-005", "development-006"]
    assert extra[0]["seed"] == plan["development"][-1]["seed"] + 3
    assert not list((root / "extra-panels").glob("confirmation-*.json"))
    assert read_json(root / "confirmation.json")["scored"] is False
    for trial in read_json(root / "strength-search.json"):
        assert [p["case"]["id"] for p in trial["pairs"]] == ["development-001", "development-005"]
    assert [p["case"]["id"] for p in result["samples"]] == ["confirmation-001", "confirmation-002"]
    before = list(host.renders)
    assert train(lambda *_: pytest.fail("repeated a paid call")) == result
    assert host.renders == before
