"""A native-style sampler and an offline judge exercise collection through capture."""

from io import BytesIO
from types import SimpleNamespace
from typing import ClassVar

import pytest
from particle_sliders_vibe import digest, image_run, read_json, write_json
from PIL import Image

torch = pytest.importorskip("torch")
from particle_sliders_vibe import image_workflow
from particle_sliders_vibe.image_targets import capture

PHRASE = "light through a stained-glass window"


class Sampler:
    profile: ClassVar = {"steps": 1}

    def __init__(self):
        self.runtime = SimpleNamespace(
            identity={"model": "test"}, predict=lambda x, t, c: x + c
        )
        self.draws = []
        self.traces = []

    def render(self, prompt, seed, strength):
        assert strength == 0
        self.draws.append((prompt, seed))
        return self.picture(prompt, seed)

    @staticmethod
    def picture(prompt, seed):
        return Image.new("RGB", (256, 256), (int(prompt), seed, 0))

    @staticmethod
    def encode(prompt):
        return torch.tensor([float(prompt)])

    @staticmethod
    def features(*_):
        return torch.zeros(1)

    def observe(self, prompt, seed, visit):
        self.traces.append((prompt, seed))
        state = torch.tensor([float(seed)])
        t = torch.ones(1)
        condition = self.encode(prompt)
        visit(0, state, t, condition, self.runtime.predict(state, t, condition))
        return self.picture(prompt, seed)


class Provider:
    writer: ClassVar = {"provider": "local", "model": "offline"}
    config: ClassVar = {"judge": "fixture"}

    def __init__(self):
        self.checked = []
        self.pause = False
        self.closed = False

    def decide(self, role, images, state, questions):
        assert not self.closed, "a completed reading was requested again"
        pixels = [Image.open(BytesIO(raw)).getpixel((0, 0)) for raw in images]
        code = pixels[-1][0]
        if "useful" in questions:
            assert role == "judge" and len(images) == 2 and PHRASE in state
            assert pixels[0] == (code // 10 * 10, pixels[1][1], 0)
            self.checked.append(code)
            if self.pause and len(self.checked) == 2:
                return None
            return {"useful": float(code in (11, 22))}
        if "effect" in questions:
            return {
                "effect": {
                    11: 0.30,
                    12: 0.98,
                    13: 0.99,
                    21: 0.90,
                    22: 0.70,
                    31: 0.50,
                    33: 0.99,
                }.get(code, 0.05)
            }
        if "matched" in questions:
            return {"matched": 0.1 if code in (12, 33) else 1.0}
        return {key: float(code == 13) for key in questions}


@pytest.fixture
def collection(monkeypatch, tmp_path):
    # A below-floor new scene, an admitted scene with a better sibling, and a
    # weaker admission. Tempting higher scores fail structure or matching.
    teaching = [
        {
            "id": f"s{i}",
            "framing": "wide",
            "neutral": str(i),
            "seed": i + 100,
            "treatments": [
                {"positive": str(i + j), "explicit": str(i + j + 100)}
                for j in (1, 2, 3)
            ],
        }
        for i in (10, 20, 30)
    ]
    monkeypatch.setattr(
        image_run, "author_grid", lambda *_a, **_k: {"teaching": teaching}
    )
    monkeypatch.setattr(image_workflow, "MIN_TEACHERS", 2)
    monkeypatch.setenv("SLIDERS_VIBE_TEACHER_BATCH_SIZE", "8")
    host, provider = Sampler(), Provider()

    def start(review=None, *, early=False):
        return image_run.ImageRun(
            tmp_path,
            host,
            PHRASE,
            provider,
            review_teachers=review,
            finish_review_early=early,
        )

    return start, host, provider


def test_review_carries_the_right_scene_and_explicit_cue_into_both_traces(
    collection, tmp_path
):
    start, host, provider = collection
    run = start(True)
    teachers = image_workflow.collect(run)
    assert len(host.draws) == 12
    assert sorted(provider.checked) == [11, 21, 22, 31]
    assert [a["initial_choice"] for a in teachers["attempts"]] == [None, "21", "31"]
    assert [a["chosen"] for a in teachers["attempts"]] == ["11", "22", None]
    assert teachers["teacher_review"]["replaced"] == 2
    assert teachers["teacher_review"]["checked"] == 4
    assert set(teachers["kept"]) == {"s10", "s20"}
    assert teachers["kept"]["s10"]["case"] == 0.25
    gallery = (tmp_path / "teachers.html").read_text()
    assert gallery.count("Pair score ") == 4
    assert "Pair score 0" in gallery and "Pair score 1" in gallery
    assert (
        gallery.count("Selected after review")
        == gallery.count("Replaced after review")
        == 2
    )
    for i, code in ((10, 11), (20, 22)):
        selected = teachers["kept"][f"s{i}"]
        shard = capture(run, selected)
        frozen = torch.load(shard["shard"]["path"], weights_only=True)
        assert frozen["treated"].item() == code
        assert len(frozen["rows"]) == 2
        for row in frozen["rows"]:
            assert row["target"].item() == i + 100 + code + 35
            assert row["neutral"].item() == i + 100 + i
    assert host.traces == [("10", 110), ("11", 110), ("20", 120), ("22", 120)]
    provider.closed = True
    assert image_workflow.collect(start()) == teachers
    assert len(host.draws) == 12


def test_outage_resumes_on_same_images_without_repeating_successful_answers(
    collection, tmp_path
):
    start, host, provider = collection
    provider.pause = True
    with pytest.raises(RuntimeError, match="unmeasured"):
        image_workflow.collect(start(True))
    assert not (tmp_path / "teachers.json").exists()
    assert len(host.draws) == 12
    assert provider.checked == [22, 21]
    resumed = image_workflow.collect(start())
    assert provider.checked[:3] == [22, 21, 21]
    assert len(provider.checked) == 5
    assert len(host.draws) == 12
    assert resumed["teacher_review"]["replaced"] == 2
    with pytest.raises(ValueError, match="policy"):
        start(False)


def test_old_run_stays_identical_and_never_pays_for_review(collection):
    start, _, provider = collection
    run = start()
    legacy = image_workflow.collect(run)
    assert set(legacy["kept"]) == {"s20", "s30"}
    assert "teacher_review" not in legacy and "teacher_review" not in run.identity
    assert not provider.checked and not (run.root / "teacher-review.json").exists()
    assert digest(image_workflow.collect(start(False))) == digest(legacy)
    with pytest.raises(ValueError, match="policy"):
        start(True)
    with pytest.raises(ValueError, match="boolean"):
        start(1)


@pytest.mark.parametrize("target", ["result", "journal", "image", "candidate"])
def test_stale_review_fails_before_any_new_call(collection, tmp_path, target):
    start, _, provider = collection
    teachers = image_workflow.collect(start(True))
    provider.closed = True
    if target == "result":
        teachers["kept"]["s20"]["explicit"] = "unrelated"
        write_json(tmp_path / "teachers.json", teachers)
    elif target == "journal":
        (tmp_path / "teacher-review.json").unlink()
    elif target == "image":
        image = teachers["attempts"][2]["best_pair"]["positive_image"]
        (tmp_path / image["path"]).write_bytes(b"changed")
    else:
        path = tmp_path / "candidates/s20-0.json"
        data = read_json(path)
        data["options"][1]["explicit"] = "unrelated"
        write_json(path, data)
    with pytest.raises(ValueError):
        image_workflow.collect(start())


def test_early_finish_keeps_an_unanswered_original_and_replays_without_charges(
    collection, tmp_path
):
    start, host, provider = collection
    with pytest.raises(ValueError, match="paused"):
        start(True, early=True)
    assert not host.draws
    provider.pause = True
    with pytest.raises(RuntimeError, match="--finish-review-early"):
        image_workflow.collect(start(True))
    provider.closed = True
    saved = image_workflow.collect(start(early=True))
    assert saved["teacher_review"]["finished_early"]
    assert saved["teacher_review"]["checked"] == 1
    assert saved["teacher_review"]["replaced"] == 0
    assert saved["kept"]["s20"]["positive"] == "21"
    assert image_workflow.collect(start()) == saved
    assert "finished early" in (tmp_path / "teachers.html").read_text()
    assert len(host.draws) == 12


@pytest.mark.parametrize("tamper", ["progress", "complete", "partial", None])
def test_rederive_eligibility_before_first_review(
    collection, tmp_path, monkeypatch, tamper
):
    start, host, provider = collection
    decide = provider.decide

    def incomplete(role, images, state, questions):
        with Image.open(BytesIO(images[-1])) as im:
            if "effect" in questions and im.getpixel((0, 0))[0] == 23:
                return None
        return decide(role, images, state, questions)

    provider.decide = incomplete
    with monkeypatch.context() as patch:

        def interrupt(*_args, **_kwargs):
            raise InterruptedError

        patch.setattr(image_workflow, "apply_review", interrupt)
        with pytest.raises(InterruptedError):
            image_workflow.collect(start(True))
    progress = tmp_path / "teacher-progress.json"
    data = read_json(progress)
    assert not provider.checked
    assert not (tmp_path / "judgments/s20-0.json").exists()
    assert not (tmp_path / "teacher-review.json").exists()
    if tamper is None:
        teachers = image_workflow.collect(start())
        assert teachers["kept"]["s20"]["positive"] == "22"
        assert len(host.draws) == 12
        return
    if tamper == "complete":
        path = tmp_path / "judgments/s10-0.json"
        saved = read_json(path)
        saved["options"][1]["reading"]["status"] = "pass"
        write_json(path, saved)
    else:
        evidence = data["attempts"][1]["review_options"]
        if tamper == "partial":
            evidence["partial"]["options"][1]["reading"]["quality"] = 0.2
        else:
            evidence["eligible"] = [{"index": 2, "case": 0.8, "effect": 1.0}]
        write_json(progress, data)
    provider.closed = True
    with pytest.raises(ValueError, match="after measurement"):
        image_workflow.collect(start())
    assert not (tmp_path / "teacher-review.json").exists()


@pytest.mark.parametrize("pending", [True, False])
def test_provider_interruption_does_not_require_retry_or_release_a_pending_charge(
    collection, tmp_path, monkeypatch, pending
):
    from urllib.error import HTTPError

    from particle_sliders_vibe import openai_judge

    start, _, fixture = collection
    provider = openai_judge.OpenAIDecisionProvider(
        tmp_path / "openai-readings", api_key="test-only", budget_usd=1
    )
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        if pending:
            raise OSError("ambiguous transport")
        raise HTTPError("https://example.invalid", 429, "busy", {}, None)

    monkeypatch.setattr(openai_judge, "urlopen", fail)
    measure = fixture.decide

    def decide(role, images, state, questions):
        if "useful" in questions:
            return provider.decide(role, images, state, questions)
        return measure(role, images, state, questions)

    fixture.decide = decide
    with pytest.raises(RuntimeError, match="--finish-review-early"):
        image_workflow.collect(start(True))
    charges = provider.ledger.read()
    assert charges["accounting"]["judge_calls_reserved"] == int(pending)
    with pytest.raises(RuntimeError, match="--finish-review-early"):
        image_workflow.collect(start())
    result = image_workflow.collect(start(early=True))
    assert (
        result["teacher_review"]["checked"] == result["teacher_review"]["replaced"] == 0
    )
    assert result["teacher_review"]["finished_early"]
    assert provider.ledger.read() == charges
    assert calls == [1]
