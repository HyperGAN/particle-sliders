import base64
import io
import json
import struct
import subprocess
import wave
from itertools import pairwise
from pathlib import Path
from shutil import which
from typing import ClassVar

import pytest
from particle_sliders_vibe import digest, read_json, write_json
from particle_sliders_vibe.music_workflow import LEGACY_BRIEF, MusicVibeRun, pin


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
        calls.append((model, options, out, kwargs["vibe"]))
        return {"strength": 0.25, "confirmation_gain": 0.4}

    monkeypatch.setattr(music_cli, "train", train)
    location = "cache_dir" if model.startswith("yue2-") else "model_dir"
    args = ["--" + location.replace("_", "-"), str(tmp_path), "--vibe", "big drums", "--out", str(tmp_path)]
    music_cli.product_main(model, args)
    music_cli.main(["train", "--model", model, *args])
    assert calls == [(model, {location: str(tmp_path)}, tmp_path, "big drums")] * 2


def test_playback_uses_the_calibrated_serving_copy_once(tmp_path):
    from particle_sliders.calibration import load_calibration

    class Native(Host):
        identity = {"id": "yue2-ftw-4.6b", "native_export": "calibrated-audio-v1"}

        def fit(self, root, rows, steps, seed, progress):
            # A tiny safetensors header is sufficient for the byte-preserving stamp.
            (root / "fit").mkdir(exist_ok=True)
            raw = root / "fit" / "test.safetensors"
            record = {"model": self.identity["id"], "completed_steps": 1}
            header = json.dumps({"__metadata__": {"audio_slider": json.dumps(record)}}).encode()
            raw.write_bytes(struct.pack("<Q", len(header)) + header + b"weights")
            return [dict(pin(root, raw), step=1)]

        def render(self, settings, path, artifact):
            if settings.get("published"):
                assert settings["strength"] == 1 and settings["replay"]
                settings = dict(settings, strength=load_calibration(artifact).dose(settings["strength"]))
            return super().render(settings, path, artifact)

    host = Native(fixtures(tmp_path))
    run = MusicVibeRun(tmp_path / "music", host, "drum break", seed=1, steps=4,
                       teachers=2, seconds=3, panel_size=2, request=typed_request)
    result = run.fit_and_qualify(4)
    assert result["raw"]["step"] == 1
    adapter = run.root / result["adapter"]["path"]
    assert adapter.read_bytes().endswith(b"weights")
    assert load_calibration(adapter).alpha == 0.5
    assert result["replay"]["sha256"] == result["samples"][0]["on"]["sha256"]
    assert run.fit_and_qualify(4) == result
    adapter.write_bytes(b"altered")
    with pytest.raises(ValueError, match="differs"):
        run.fit_and_qualify(4)
