import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

pytest.importorskip("torch")
from particle_sliders_vibe import digest, read_json, write_json
from particle_sliders_vibe import image_workflow as flow


def test_continues_after_two_rounds_and_skips_a_broken_first_choice(tmp_path, monkeypatch):
    qualified = {str(i): {"seed": i} for i in range(15)}
    write_json(tmp_path / "teacher-progress.json", {"round": 2, "kept": qualified, "attempts": []})
    scene = {"id": "15", "neutral": "street", "framing": "portrait"}
    calls = []

    def candidates(s, attempt):
        calls.append((s["id"], attempt))
        return {
            "scene": s["id"],
            "seed": 42 + 104729 * attempt,
            "attempt": attempt,
            "neutral": {"sha256": "off"},
            "options": [],
        }

    def option(image, score):
        return dict(
            positive=image,
            explicit=image + " outfit",
            image={"sha256": image},
            reading=dict(
                case=score,
                status="fail" if image == "broken" else "pass",
                structure={"status": "fail" if image == "broken" else "pass"},
            ),
        )

    options = [option("broken", 0.9), option("usable", 0.8), option("weak", 0.1)]
    for item in options:
        item["image"]["path"] = str(tmp_path / (item["positive"] + ".png"))
    monkeypatch.setattr(
        flow,
        "read_candidates",
        lambda *args: {"options": options, "baseline": {"structure": {"status": "pass"}}},
    )

    def render_candidates(s, attempt):
        data = candidates(s, attempt)
        data["neutral"]["path"] = str(tmp_path / "starting.png")
        data["options"] = options
        return data

    run = SimpleNamespace(
        root=tmp_path,
        vibe="pirate",
        provider=None,
        grid={"teaching": [*({"id": k} for k in qualified), scene]},
        candidates=render_candidates,
    )
    result = flow.collect(run)
    assert calls == [("15", 2)]
    assert len(result["kept"]) == 16 and result["kept"]["15"]["positive"] == "usable"
    assert result["attempts"][0]["structure"]["broken"] == "fail"
    assert result["attempts"][0]["structure"]["weak"] == "pass"
    gallery = (tmp_path / "teachers.html").read_text()
    for label in (
        "Starting image",
        "Candidate 1 · Broken image",
        "Candidate 2 · Selected",
        "Candidate 3 · Skipped",
    ):
        assert label in gallery
    assert digest(flow.collect(run)) == digest(result)
    assert len(calls) == 1


@pytest.mark.parametrize("scene_seed", [None, 0])
def test_exhausted_collection_authors_fresh_scene_and_relaxes_only_the_effect(tmp_path, monkeypatch, scene_seed):
    monkeypatch.setenv("SLIDERS_VIBE_TEACHER_BATCH_SIZE", "1")
    old = {str(i): {"seed": i} for i in range(15)}
    write_json(tmp_path / "teacher-progress.json", {"round": 4, "kept": old, "attempts": []})
    fresh = {"id": "extra-000001", "neutral": "new composition", "framing": "wide"}
    calls = []

    def author(root, vibe, writer, provider, *, groups, previous, seed):
        assert seed == (80000 if scene_seed is None else scene_seed + 9999)
        assert groups == {"teaching": [fresh["id"]]}
        assert previous == [{"id": "old", "neutral": "old composition"}]
        return {"teaching": [fresh]}

    def candidates(scene, attempt):
        assert scene == fresh
        calls.append(attempt)
        return dict(scene=scene["id"], seed=42, attempt=attempt, neutral={"sha256": "off"}, options=[])

    def option(name, score, status):
        return dict(positive=name, explicit=name + " cue", image={"sha256": name},
                    reading=dict(status=status, case=score, structure={"status": status}))

    monkeypatch.setattr(flow, "author_grid", author)
    monkeypatch.setattr(flow, "teacher_gallery", lambda *_: None)
    monkeypatch.setattr(flow, "read_candidates", lambda *_: {
        "options": [option("broken", .99, "fail"), option("usable", .31, "pass")],
        "baseline": {"structure": {"status": "pass"}}
    })
    run = SimpleNamespace(root=tmp_path, vibe="moonlight", provider=None, identity={"writer": {}},
                          grid={"teaching": [{"id": "old", "neutral": "old composition"}]},
                          candidates=candidates)
    if scene_seed is not None:
        run.identity["scene_seed"] = scene_seed
    result = flow.collect(run)
    assert calls == [0]
    assert result["admission"]["minimum_score"] == 30
    assert result["kept"][fresh["id"]]["positive"] == "usable"
    assert all(result["kept"][k] == row for k, row in old.items())


def test_auth_error_is_recoverable_and_refusal_is_unmeasured(tmp_path, monkeypatch):
    from particle_sliders_vibe import image_judge as judge
    from particle_sliders_vibe.image_integrity import check

    reader = judge.Reader(tmp_path, "foggy")
    monkeypatch.setenv("NANOGPT_API_KEY", "test")
    question = {"effect": {"type": "noul"}}

    def error(status):
        def response(*args, **kwargs):
            raise HTTPError("https://example.invalid/test", status, "", {}, None)

        return response

    monkeypatch.setattr(judge, "urlopen", error(401))
    with pytest.raises(HTTPError):
        reader.decide([], "model", "state", question)
    monkeypatch.setattr(judge, "urlopen", error(422))
    assert check(reader, b"image")["status"] == "unmeasured"
    assert not list(reader.root.glob("*.json"))
    ok = {"answers": {"effect": {"noul": 0.65}}}
    monkeypatch.setattr(judge, "urlopen", lambda *a, **kw: BytesIO(json.dumps(ok).encode()))
    assert reader.decide([], "model", "state", question) == {"effect": 0.65}
    monkeypatch.setattr(judge, "urlopen", error(401))
    assert reader.decide([], "model", "state", question) == {"effect": 0.65}


def test_provider_scene_score_uses_individual_images_and_explicit_roles(tmp_path):
    from particle_sliders_vibe.image_judge import Reader
    from particle_sliders_vibe.image_run import pin
    from PIL import Image

    images = []
    for name, color in (("off", "gray"), ("on", "orange")):
        path = tmp_path / f"{name}.png"
        Image.new("RGB", (256, 256), color).save(path)
        images.append(pin(path))
    off, on = images
    from particle_sliders_vibe.image_judge import raw_image

    edited = raw_image(on)
    calls = []

    class Provider:
        def decide(self, role, images, state, questions):
            calls.append((role, tuple(questions), len(images)))
            if "effect" in questions:
                assert len(images) == 1
                return {"effect": float(images[0] == edited)}
            if "matched" in questions:
                return {"matched": 1.0}
            return {q: 0.0 for q in questions}

    reader = Reader(tmp_path, "orange lighting", Provider())
    result = reader.measure(off, on, reader.single(off))
    assert result["case"] == 1.0 and result["status"] == "pass"
    assert ("quality", ("broken_drawing",), 1) in calls
    assert calls.count(("judge", ("effect",), 1)) == 2


def test_zero_gain_and_inconclusive_trials_never_select_a_strength(tmp_path, monkeypatch):
    raw = {"sha256": "raw"}
    run = SimpleNamespace(root=tmp_path)
    monkeypatch.setattr(flow, "named_images", lambda run, cases, a, raw: a)

    def scores(off, on, baselines):
        return {"score": 0 if on < 1 else None, "status": "pass" if on < 1 else "unmeasured"}

    reader = SimpleNamespace(panel=scores)
    with pytest.raises(ValueError, match="No intact strength improved"):
        flow.search(run, reader, raw, {}, {}, {})
    run.root = tmp_path / "new"
    reader.panel = lambda off, on, baseline: {"score": 1 - abs(on - 0.125), "status": "pass"}
    assert flow.search(run, reader, raw, {}, {}, {})[0] == 0.125
    run.root = tmp_path / "limited"
    reader.panel = lambda off, on, baseline: {"score": on / 5., "status": "pass"}
    chosen, trials = flow.search(run, reader, raw, {}, {}, {}, max_alpha=2.0)
    assert chosen == 2.0 and max(alpha for alpha, _ in trials) == 2.0


def test_effect_only_qualification_keeps_integrity_separate(tmp_path):
    reader = flow.Reader(tmp_path, "gold light", effect_only=True)
    baseline = {"effect": .25, "broken": None, "structure": {"status": "pass"}}
    reader.single = lambda _: {"effect": .2, "broken": None, "structure": {"status": "pass"}}
    measured = reader.measure({}, {}, baseline)
    assert measured["status"] == "pass" and measured["case"] == pytest.approx(-.05)
    reader.single = lambda _: {"effect": .9, "broken": None, "structure": {"status": "fail"}}
    broken = reader.measure({}, {}, baseline)
    assert broken["status"] == "fail" and broken["case"] is None


def test_scene_fields_mix_positive_and_explicit_even_when_they_cancel(tmp_path):
    import torch
    from particle_sliders_vibe.image_run import pin
    from particle_sliders_vibe.image_targets import capture
    from PIL import Image

    values = {"neutral": 0.0, "positive": 1.0, "explicit": -13 / 7}
    reference = Image.new("RGB", (16, 16))

    class Host:
        runtime = SimpleNamespace(predict=lambda sample, time, condition: condition.expand_as(sample))
        profile = {"steps": 1}

        def encode(self, prompt):
            return torch.tensor(values[prompt])

        def features(self, *args):
            return torch.tensor(1.0)

        def observe(self, prompt, seed, visitor):
            sample = torch.zeros(1, 1, 2, 2)
            visitor(0, sample, torch.tensor(0.0), None, self.encode(prompt).expand_as(sample))
            return reference

    path = tmp_path / "scene.png"
    reference.save(path)
    run = SimpleNamespace(host=Host(), root=tmp_path, identity={"test": 1})
    result = capture(
        run,
        dict(
            neutral="neutral",
            positive="positive",
            explicit="explicit",
            neutral_image=pin(path),
            positive_image=pin(path),
            seed=7,
        ),
    )
    targets = torch.load(result["shard"]["path"], weights_only=True)["rows"]
    assert len(targets) == 2
    for row in targets:
        assert row["target"].abs().max() < 1e-6


def render_request(ref):
    return read_json(Path(ref["path"]).with_suffix(".json"))["request"]


@pytest.fixture
def qualification(tmp_path, monkeypatch):
    from PIL import Image
    from particle_sliders_vibe import image_run

    rendered = []
    judged = []
    baselines = []
    grid = {split: [dict(id=f"{label}-{split}", neutral=f"{label} {split}", seed=i)
                    for i, label in enumerate(("z", "a"), 1)]
            for split in ("search", "ranking", "confirmation")}
    monkeypatch.setattr(image_run, "author_grid", lambda *_, **kw: grid)

    def render(prompt, seed, strength):
        rendered.append((prompt, seed, strength))
        return Image.new("RGB", (16, 16), (seed % 256, round(strength * 10), 12))

    host = SimpleNamespace(runtime=SimpleNamespace(identity={"model": "fixture", "rev": "v2"}),
                           profile={"product": "fixture", "steps": 2}, render=render)
    run = image_run.ImageRun(tmp_path, host, "fog")
    path = tmp_path / "RAW.safetensors"
    for suffix in (".safetensors", ".engine.json", ".scoped.json"):
        path.with_suffix(suffix).write_bytes(b"qualified contents")
    raw = image_run.pin(path)
    reader = flow.Reader(run.root, run.vibe)

    def single(ref):
        request = render_request(ref)
        baselines.append((request["prompt"], request["seed"]))
        return dict(structure={"status": "pass"}, effect=0., broken=0.)

    def measure(off, on, baseline):
        request = render_request(on)
        judged.append((request["prompt"], request["seed"], request["strength"]))
        score = 1. - abs(request["strength"] - .25)
        return dict(off=off, on=on, original=baseline["effect"], off_broken=baseline["broken"],
                    status="pass", case=score, structure={"status": "pass"})

    reader.single = single
    reader.measure = measure
    return run, raw, reader, rendered, judged, baselines


def test_image_search_and_delivery_retain_verified_weights(tmp_path, qualification, v2_proof):
    from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
    from particle_sliders_vibe import digest, weight_export, write_json

    run, raw, reader, rendered, _, _ = qualification
    manifest = {"export_policy": EXPORT_V2}
    write_json(run.root / "fit/manifest.json", manifest)
    proof = weight_export.bind(raw["path"], v2_proof)
    write_json(run.root / "fit/finished.json", dict(raw=raw, manifest=digest(manifest), export_v2=proof))
    result = flow.evaluate(run, raw, {"kept": {}}, reader, False)
    assert result["export_v2"] == proof == verify_receipt(result["slider"]["path"])
    assert result["slider"]["sha256"] == raw["sha256"] == proof["sha256"]
    rendered.clear()
    write_json(weight_export.sidecar(raw["path"]), dict(proof, sha256="0" * 64))
    with pytest.raises(ValueError):
        flow.evaluate(run, raw, {"kept": {}}, reader, False)
    assert not rendered


def test_failed_heldout_stops_before_any_slider_is_published(tmp_path, qualification):
    run, raw, reader, _, judged, _ = qualification
    measure = reader.measure

    def fail(off, on, baseline):
        result = measure(off, on, baseline)
        if "ranking" in render_request(on)["prompt"]:
            return dict(result, status="fail")
        return result

    reader.measure = fail
    with pytest.raises(ValueError, match="ranking qualification"):
        flow.evaluate(run, raw, {"kept": {}}, reader, False)
    assert read_json(tmp_path / "ranking.json")["status"] == "fail"
    previous = judged.copy()
    reader.measure = measure
    with pytest.raises(ValueError, match="ranking qualification"):
        flow.evaluate(run, raw, {"kept": {}}, reader, False)
    assert judged == previous
    assert (tmp_path / "ranking.json").is_file()
    assert not (tmp_path / "slider").exists()


@pytest.mark.parametrize(("status", "score", "verdict"), [
    ("pass", .3, "passed"), ("pass", 0., "weak"), ("pass", -.2, "weak"),
    ("fail", .1, "failed"), ("fail", None, "failed"), ("unmeasured", None, "unmeasured"),
])
def test_advisory_image_review_keeps_measured_export_and_records_verdict(
    tmp_path, qualification, status, score, verdict,
):
    run, raw, reader, _, judged, _ = qualification
    measure = reader.measure

    def grade(off, on, baseline):
        row = measure(off, on, baseline)
        if "ranking" in render_request(on)["prompt"]:
            return dict(row, status=status, case=score)
        return row

    reader.measure = grade
    args = (run, raw, {"kept": {}}, reader, True)
    result = flow.evaluate(*args, advisory_final=True)
    assert result["slider"]["sha256"] == raw["sha256"]
    assert result["alpha"] == .25
    assert result["final_review"] == {
        "search": {"score": 1., "status": "passed"},
        "ranking": {"score": score, "status": verdict},
        "confirmation": {"score": 1., "status": "passed"},
    }
    assert read_json(tmp_path / "result-measured.json")["final_review"] == result["final_review"]
    detail = read_json(tmp_path / "slider" / "use.json")["calibration"]["alpha_detail"]
    assert detail["final_review"] == result["final_review"]
    assert detail["confirmation"] == ("passed" if verdict == "passed" else "mixed")
    if verdict != "unmeasured":
        previous = judged.copy()
        assert flow.evaluate(*args, advisory_final=True)["final_review"] == result["final_review"]
        assert judged == previous
    saved = read_json(tmp_path / "ranking.json")
    saved["rows"]["z-ranking"]["case"] = .56
    write_json(tmp_path / "ranking.json", saved)
    with pytest.raises(ValueError, match="qualification reservation"):
        flow.evaluate(*args, advisory_final=True)


@pytest.mark.parametrize("effect", [None, 1.])
def test_advisory_held_out_controls_can_be_unmeasured_only_after_search(qualification, effect):
    run, raw, reader, _, _, _ = qualification
    single = reader.single

    def missing(ref):
        baseline = single(ref)
        return baseline if "search" in render_request(ref)["prompt"] else dict(baseline, effect=effect)

    reader.single = missing
    result = flow.evaluate(run, raw, {"kept": {}}, reader, True, advisory_final=True)
    for split in flow.HELD_OUT:
        assert result["final_review"][split] == {"status": "unmeasured", "score": None}
        assert not result[split]["rows"]
    assert all("search" in key for key in result["samples"]["on"])
    detail = read_json(run.root / "slider" / "use.json")["calibration"]["alpha_detail"]
    assert detail["confirmation"] == "not-run"


@pytest.mark.parametrize("score", [0., -.4])
def test_advisory_image_search_must_still_select_an_intact_measured_setting(qualification, score):
    run, raw, reader, _, _, _ = qualification
    measure = reader.measure

    def mismatch(off, on, baseline):
        row = measure(off, on, baseline)
        return dict(row, status="fail", case=None)

    reader.measure = mismatch
    args = (run, raw, {"kept": {}}, reader, True)
    with pytest.raises(ValueError, match="No intact strength"):
        flow.evaluate(*args, advisory_final=True)
    assert not (run.root / "slider").exists()
    for trial in (run.root / "search").glob("*.json"):
        trial.unlink()
    reader.measure = lambda *args: dict(measure(*args), case=score)
    result = flow.evaluate(*args, advisory_final=True)
    assert result["alpha"] == 1 / 32
    assert result["final_review"]["search"] == {"status": "weak", "score": score}
    assert result["slider"]["sha256"] == raw["sha256"]
    detail = read_json(run.root / "slider" / "use.json")["calibration"]["alpha_detail"]
    assert detail["confirmation"] == "failed"
    with pytest.raises(ValueError, match="No intact strength"):
        flow.evaluate(*args)
    Path(raw["path"]).write_bytes(b"different")
    with pytest.raises(ValueError, match="RAW adapter differs"):
        flow.evaluate(*args, advisory_final=True)


@pytest.mark.parametrize(("status", "score"), [
    ("unknown", .5), ("pass", True), ("pass", None), ("pass", 1.1), ("fail", -1.1),
    ("pass", float("nan")), ("unmeasured", .1),
])
def test_image_review_rejects_inconsistent_readings(status, score):
    with pytest.raises(ValueError, match="review"):
        flow.image_grade(status, score)


def test_calibrates_and_replays_native_timed_strengths(tmp_path, qualification):
    from PIL import Image
    from particle_sliders_vibe.image_run import ImageRun

    old, raw, reader, _, _, _ = qualification
    host = SimpleNamespace(runtime=old.host.runtime,
                           profile=dict(old.host.profile, compare_schedules=True, max_alpha=2.),
                           step_widths=lambda: (3., 1.))

    def render(prompt, seed, strength, *, gains=None):
        value = round(strength * (gains[0] if gains else 1.) * 25)
        return Image.new("RGB", (16, 16), (seed % 256, value, 12))

    host.render = render
    run = ImageRun(tmp_path / "scheduled", host, "soft fog")
    measure = reader.measure

    def score(off, on, baseline):
        result = measure(off, on, baseline)
        request = render_request(on)
        gain = request["step_gains"][0]
        return dict(result, case=(1. if gain > 1. else .5) - abs(request["strength"] - .25) / 10)

    reader.measure = score
    result = flow.evaluate(run, raw, {"kept": {}}, reader, True)
    assert result["alpha"] == .25
    assert result["schedule"] == "early"
    assert result["step_gains"] == pytest.approx([7 / 6, .5])
    reservation = read_json(run.root / "qualification-selection.json")["data"]
    assert set(reservation["search"]["profiles"]) == {"constant", "early", "late"}
    assert all(render_request(row["on"])["step_gains"] == result["step_gains"]
               for split in flow.HELD_OUT for row in result[split]["rows"].values())
    assert read_json(run.root / "slider" / "use.json")["step_strengths"] == pytest.approx([.25 * 7 / 6, .125])
    from particle_sliders.calibration import read_calibration
    served = read_calibration(read_json(run.root / "slider" / "use.json")["calibration"])
    assert served.alpha == .25 and served.confirmation == "passed"
    assert served.detail["schedule"] == "early" and [.25, served.detail["gain"]] in served.detail["sweep"]


def test_long_multiline_prompts_have_distinct_bounded_export_names(tmp_path):
    phrase = ("濡れた石とランタン\n" * 180) + "spring"
    filename = flow.output_name(phrase)
    assert filename != flow.output_name(phrase + " summer")
    assert len(filename.encode()) <= 220
    (tmp_path / filename).write_bytes(b"weights")


def test_interrupted_export_copy_preserves_previous_qualified_files(tmp_path, monkeypatch, qualification):
    run, raw, reader, rendered, judged, baselines = qualification

    flow.evaluate(run, raw, {"kept": {}}, reader, False)
    dest = tmp_path / "slider"
    previous = {p.name: p.read_bytes() for p in dest.iterdir()}
    prior_activity = (rendered.copy(), judged.copy(), baselines.copy())

    def interrupt(source, target):
        target.write_bytes(b"partial")
        raise OSError("interrupted copy")

    monkeypatch.setattr(flow.shutil, "copyfile", interrupt)
    with pytest.raises(OSError, match="interrupted copy"):
        flow.evaluate(run, raw, {"kept": {}}, reader, False)
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == previous
    assert (rendered, judged, baselines) == prior_activity


@pytest.mark.parametrize("legacy", [False, True])
def test_partial_heldout_freezes_alpha_cases_and_measured_rows(tmp_path, monkeypatch, qualification, legacy):
    run, raw, reader, rendered, judged, baselines = qualification
    measure = reader.measure

    def unavailable(off, on, baseline):
        request = render_request(on)
        split = request["prompt"].split()[-1]
        if split in flow.HELD_OUT:
            assert (tmp_path / "qualification-selection.json").is_file()
            assert (tmp_path / "qualification" / (split + "-cases.json")).is_file()
        result = measure(off, on, baseline)
        if request["prompt"] == "a confirmation":
            return dict(result, status="unmeasured", case=None)
        return result

    reader.measure = unavailable
    with pytest.raises(ValueError, match="confirmation qualification"):
        flow.evaluate(run, raw, {"kept": {}}, reader, False)
    selection = tmp_path / "qualification-selection.json"
    assert read_json(selection)["data"]["alpha"] == .25
    if legacy:
        selection.unlink()
        for split in flow.HELD_OUT:
            path = tmp_path / (split + ".json")
            result = read_json(path)
            del result["binding"], result["rows_sha256"]
            write_json(path, result)
            (tmp_path / "qualification" / (split + "-cases.json")).unlink()

    def refuse(*args, **kwargs):
        pytest.fail("retried a completed search")

    monkeypatch.setattr(flow, "search", refuse)
    reader.measure = measure
    rendered.clear()
    baselines.clear()
    judged.clear()
    result = flow.evaluate(run, raw, {"kept": {}}, reader, False)
    assert result["alpha"] == .25
    assert list(result["confirmation"]["rows"]) == ["z-confirmation", "a-confirmation"]
    assert rendered == baselines == []
    assert judged == [("a confirmation", 2, .25)]


def test_interrupted_heldout_drains_completed_cases_before_resuming(tmp_path, qualification):
    run, raw, reader, _, judged, _ = qualification
    measure = reader.measure

    def interrupt(off, on, baseline):
        if render_request(on)["prompt"] == "z ranking":
            raise InterruptedError("judge connection interrupted")
        return measure(off, on, baseline)

    reader.measure = interrupt
    with pytest.raises(InterruptedError, match="judge connection interrupted"):
        flow.evaluate(run, raw, {"kept": {}}, reader, False)
    saved = read_json(tmp_path / "ranking.json")
    assert saved["status"] == "unmeasured"
    assert list(saved["rows"]) == ["a-ranking"]
    reader.measure = measure
    judged.clear()
    flow.evaluate(run, raw, {"kept": {}}, reader, False)
    assert {row[0] for row in judged} == {"z ranking", "a confirmation", "z confirmation"}


def test_completed_structural_ambiguity_does_not_repeat_provider_calls(tmp_path, qualification):
    run, raw, reader, _, judged, baselines = qualification
    measure, single = reader.measure, reader.single
    ambiguity = {"status": "unmeasured", "checks": {"split_or_duplication": .6}}

    def ambiguous_off(ref):
        result = single(ref)
        if render_request(ref)["prompt"] == "z ranking" and render_request(ref)["seed"] == 1:
            return dict(result, structure=ambiguity)
        return result

    def ambiguous_on(off, on, baseline):
        result = measure(off, on, baseline)
        if render_request(on)["prompt"] == "z ranking":
            return dict(result, status="unmeasured", case=None, structure=ambiguity)
        return result

    reader.single, reader.measure = ambiguous_off, ambiguous_on
    with pytest.raises(ValueError, match="ranking qualification"):
        flow.evaluate(run, raw, {"kept": {}}, reader, False)
    result = read_json(tmp_path / "ranking.json")
    assert result["pending"] == []
    assert result["inconclusive"] == ["z-ranking"]
    assert ("z ranking", 1 + flow.PANEL_SEED_STRIDE) in baselines
    assert ("z ranking", 1 + flow.PANEL_SEED_STRIDE, .25) in judged
    judged.clear()
    baselines.clear()
    with pytest.raises(ValueError, match="ranking qualification"):
        flow.evaluate(run, raw, {"kept": {}}, reader, False)
    assert baselines == judged == []


def test_interrupted_baseline_retries_only_its_reserved_image(tmp_path, qualification):
    run, raw, reader, rendered, _, baselines = qualification
    single = reader.single
    pending_seed = 2 + flow.PANEL_SEED_STRIDE

    def interrupted(ref):
        baseline = single(ref)
        request = render_request(ref)
        if request["prompt"] == "a confirmation":
            status = "fail" if request["seed"] == 2 else "unmeasured"
            return dict(baseline, structure={"status": status})
        return baseline

    reader.single = interrupted
    with pytest.raises(RuntimeError, match="Unmeasured confirmation baseline"):
        flow.evaluate(run, raw, {"kept": {}}, reader, False)
    assert not (tmp_path / "qualification" / "confirmation-cases.json").exists()
    assert baselines[-3:] == [("z confirmation", 1), ("a confirmation", 2),
                              ("a confirmation", pending_seed)]
    reader.single = single
    baselines.clear()
    rendered.clear()
    flow.evaluate(run, raw, {"kept": {}}, reader, False)
    assert baselines == [("a confirmation", pending_seed)]
    assert ("a confirmation", pending_seed, .25) in rendered
    assert all(strength != 0. for _, _, strength in rendered)


def test_partial_panel_rejects_substituted_saved_off(tmp_path, qualification):
    run, raw, reader, _, _, _ = qualification
    flow.evaluate(run, raw, {"kept": {}}, reader, False)
    path = tmp_path / "qualification" / "ranking-cases.json"
    saved = read_json(path)
    saved["data"]["cases"]["z-ranking"]["seed"] += flow.PANEL_SEED_STRIDE
    saved["sha256"] = digest(saved["data"])
    write_json(path, saved)
    with pytest.raises(ValueError, match="saved native image differs"):
        flow.evaluate(run, raw, {"kept": {}}, reader, False)


def test_image_grid_freezes_writer_and_rejects_cross_split_reuse(tmp_path, monkeypatch):
    from particle_sliders_vibe import scene_grid
    from particle_sliders_vibe.image_run import ImageRun

    calls = []

    class Writer:
        writer = dict(provider="local", model="test")
        config = dict(judge={"model": "example"})

        def chat(self, body):
            inputs = json.loads(body["messages"][1]["content"])
            calls.append((inputs["split"], inputs["scenes"]))
            rows = []
            for anchor in inputs["scenes"]:
                key = anchor["id"]
                neutral = f"An illustration of {key}."
                if inputs["split"] == "ranking" and sum(s == "ranking" for s, _ in calls) == 1:
                    neutral = "An illustration of archive."  # identical to a search case
                row = dict(id=key, neutral=neutral)
                if inputs["split"] == "teaching":
                    row["treatments"] = [
                        dict(positive=f"{key}, fog {i}", explicit=f"{key}, dense fog {i}") for i in range(3)
                    ]
                rows.append(row)
            return {"choices": [{"message": {"content": json.dumps({"scenes": rows})}}]}

    monkeypatch.setattr(scene_grid.time, "sleep", lambda _: None)
    host = SimpleNamespace(runtime=SimpleNamespace(identity={"model": "test"}), profile={"steps": 2})
    provider = Writer()
    run = ImageRun(tmp_path, host, "fog", provider)
    assert len(run.grid["teaching"]) == 24 and len(run.grid["confirmation"]) == 16
    assert [s for s, _ in calls].count("ranking") == 4
    count = len(calls)
    assert ImageRun(tmp_path, host, "fog", provider).identity == run.identity
    assert len(calls) == count
    assert "scene_seed" not in run.identity
    assert ImageRun(tmp_path, host, "fog", provider, scene_seed=70001).identity == run.identity
    seeded = ImageRun(tmp_path / "seeded", host, "fog", provider, scene_seed=0)
    assert seeded.identity["scene_seed"] == 0
    for split in run.grid:
        assert [r["seed"] - 70001 for r in run.grid[split]] == [r["seed"] for r in seeded.grid[split]]
    count = len(calls)
    assert ImageRun(seeded.root, host, "fog", provider, scene_seed=0).identity == seeded.identity
    assert ImageRun(seeded.root, host, "fog", provider).identity == seeded.identity
    with pytest.raises(ValueError, match="another scene seed"):
        ImageRun(seeded.root, host, "fog", provider, scene_seed=1)
    for invalid in (True, 1.5, -1, 2**53):
        with pytest.raises(ValueError, match="scene_seed must"):
            ImageRun(seeded.root, host, "fog", provider, scene_seed=invalid)
    assert len(calls) == count
    provider.config = dict(judge={"model": "changed"})
    with pytest.raises(ValueError, match="provider"):
        ImageRun(tmp_path, host, "fog", provider)


@pytest.mark.parametrize("recover", [True, False])
def test_writer_retries_past_caption_with_feedback_and_stable_receipt(tmp_path, monkeypatch, recover):
    from particle_sliders_vibe import scene_grid

    monkeypatch.setattr(scene_grid.time, "sleep", lambda _: None)
    previous = [dict(neutral="Harbor", treatments=[dict(positive="Tall ship", explicit="Foggy harbor")])]
    previous.extend(dict(neutral=f"Market {i}") for i in range(12))
    writer = dict(model="test", instructions="Write scenes")
    requests = []

    def chat(body):
        inputs = json.loads(body["messages"][1]["content"])
        requests.append(inputs)
        neutral = "Orchard" if recover and len(requests) == 3 else "  FOGGY   harbor  "
        content = json.dumps(dict(scenes=[dict(id="new", neutral=neutral)]))
        return dict(choices=[dict(message=dict(content=content))])

    def author():
        return scene_grid.author_grid(
            tmp_path, "fog", writer, SimpleNamespace(chat=chat), groups={"ranking": ["new"]}, previous=previous
        )

    if recover:
        assert author()["ranking"][0]["neutral"] == "Orchard"
        receipt = tmp_path / "prompt-rewrites" / (digest(dict(inputs=requests[0], writer=writer)) + ".json")
        assert read_json(receipt)["scenes"] == author()["ranking"]
    else:
        with pytest.raises(ValueError, match="^Duplicate image prompt$"):
            author()
        assert not (tmp_path / "prompt-rewrites").exists()
    assert len(requests) == len({digest(r) for r in requests}) == 3
    assert "retry" not in requests[0] and len(requests[0]["previous_neutrals"]) == 12
    for request in requests[1:]:
        assert dict(id="new", caption="FOGGY   harbor") in request["retry"]["duplicates"]


def test_training_screen_checks_reduced_strength_before_stopping(tmp_path, monkeypatch):
    from particle_sliders_vibe import image_integrity, image_judge, image_training

    calls = []
    run = SimpleNamespace(root=tmp_path, grid={"watched": [{"neutral": "harbor", "seed": 7}]})

    def image(_prompt, _seed, raw=None, strength=0):
        calls.append(strength)
        return dict(strength=strength)

    run.image = image
    monkeypatch.setattr(image_judge, "raw_image", lambda ref: ref["strength"])
    monkeypatch.setattr(
        image_integrity, "check", lambda reader, value: {"status": "fail" if value == 1 else "pass"}
    )
    image_training.check_checkpoint(run, None, 112, "fit")
    assert calls == [0.0, 1.0, 0.25]
    image_training.check_checkpoint(run, None, 112, "fit")
    assert calls == [0.0, 1.0, 0.25]


def test_refused_scene_resumes_with_same_seed_after_provider_recovers(tmp_path, monkeypatch):
    kept = {str(n): {} for n in range(15)}
    write_json(tmp_path / "teacher-progress.json", dict(kept=kept, round=0, attempts=[]))
    scene = dict(id="missing", neutral="market", framing="wide")
    ref = {"path": str(tmp_path / "frame.png"), "sha256": "frame"}
    option = dict(positive="misty market", explicit="fog at the market", image=ref)
    rounds = []

    def candidates(scene, attempt):
        rounds.append(attempt)
        return dict(scene=scene["id"], neutral=ref, options=[option], attempt=attempt, seed=7 + attempt)

    run = SimpleNamespace(
        root=tmp_path, provider=None, vibe="fog", grid={"teaching": [scene]}, candidates=candidates
    )

    def judge(*args):
        status = "unmeasured" if len(rounds) == 1 else "pass"
        return dict(
            baseline={"structure": {"status": "pass"}},
            options=[dict(option, reading={"case": 0.6, "status": status, "structure": {"status": status}})],
            unmeasured=status == "unmeasured",
        )

    monkeypatch.setattr(flow, "read_candidates", judge)
    with pytest.raises(RuntimeError, match="resume to retry"):
        flow.collect(run)
    result = flow.collect(run)
    assert rounds == [0, 0]
    assert len(result["kept"]) == 16 and len(result["attempts"]) == 1


def test_qualification_panels_search_four_seeds_and_retry_an_unmeasured_scene():
    run = SimpleNamespace(grid={"confirmation": [{"id": "arch", "neutral": "archway", "seed": 7}]})
    seeds = []
    def image(prompt, seed):
        seeds.append(seed)
        return seed
    run.image = image
    expected = [7 + i * 104729 for i in range(4)]
    def baseline(status):
        return dict(structure={"status": status}, effect=0, broken=0)
    reader = SimpleNamespace(single=lambda seed: baseline("unmeasured"))
    with pytest.raises(RuntimeError, match="Unmeasured confirmation"):
        flow.panel_cases(run, reader, "confirmation")
    assert seeds == expected[:1]
    reader.single = lambda seed: baseline("pass" if seed == expected[-1] else "fail")
    cases, off, readings = flow.panel_cases(run, reader, "confirmation")
    assert seeds[1:] == expected
    assert cases == {"arch": {"prompt": "archway", "seed": expected[-1]}}
    assert off == {"arch": expected[-1]} and readings == {"arch": baseline("pass")}


@pytest.mark.parametrize("outcome", ["fail", "unmeasured", "legacy-unmeasured"])
def test_screen_retries_only_an_inconclusive_stop(tmp_path, monkeypatch, outcome):
    from particle_sliders_vibe import read_json, image_integrity, image_judge, image_training

    calls = []
    def image(prompt, seed, raw=None, strength=0):
        calls.append(strength)
        return {"strength": strength}
    run = SimpleNamespace(root=tmp_path, grid={"watched": [{"neutral": "harbor", "seed": 7}]}, image=image)
    monkeypatch.setattr(image_judge, "raw_image", lambda ref: ref["strength"])
    def decision(reader, strength):
        if strength == 0:
            return {"status": "pass"}
        return {"status": "unmeasured" if outcome != "fail" and strength == .25 else "fail"}
    monkeypatch.setattr(image_integrity, "check", decision)
    with pytest.raises(ValueError):
        image_training.check_checkpoint(run, None, 112, "fit")
    path = tmp_path / "fit" / "screens" / "112.json"
    screen = read_json(path)
    assert screen["status"] == ("failed" if outcome == "fail" else "unmeasured")
    if outcome == "legacy-unmeasured":
        write_json(path, {**screen, "status": "failed"})
    calls.clear()
    retried = []
    def recovered(reader, strength):
        retried.append(strength)
        return {"status": "pass"}
    monkeypatch.setattr(image_integrity, "check", recovered)
    if outcome == "fail":
        with pytest.raises(ValueError, match="No intact native render"):
            image_training.check_checkpoint(run, None, 112, "fit")
        assert calls == [] and read_json(path) == screen
    else:
        image_training.check_checkpoint(run, None, 112, "fit")
        assert read_json(path)["status"] == "pass"
        assert retried == [.25]


def test_partial_screen_retries_on_original_matched_seed(tmp_path, monkeypatch):
    from particle_sliders_vibe import read_json, image_integrity, image_judge, image_training

    scene = {"neutral": "harbor", "seed": 7}
    later = 7 + 104729
    run = SimpleNamespace(root=tmp_path, grid={"watched": [scene]},
                          image=lambda prompt, seed, raw=None, strength=0: dict(seed=seed, strength=strength))
    monkeypatch.setattr(image_judge, "raw_image", lambda ref: (ref["seed"], ref["strength"]))
    outcomes = {(7, 0): "unmeasured", (later, 0): "pass", (later, 1.): "fail",
                (later, .25): "unmeasured", (later, 1/32): "fail"}
    monkeypatch.setattr(image_integrity, "check", lambda _, image: {"status": outcomes[image]})
    with pytest.raises(ValueError, match="Unmeasured native render"):
        image_training.check_checkpoint(run, None, 112, "fit")
    path = tmp_path / "fit/screens/112.json"
    pending = read_json(path)
    retried = []
    def recovered(_, image):
        retried.append(image)
        return {"status": "pass"}
    monkeypatch.setattr(image_integrity, "check", recovered)
    image_training.check_checkpoint(run, None, 112, "fit")
    assert retried == [(later, .25)]
    saved = read_json(path)
    assert saved["status"] == "pass"
    assert saved["examples"][:3] == pending["examples"][:3]
    assert saved["examples"][4:] == pending["examples"][4:]
