"""The teacher qualification policy can be tested without model dependencies."""

from types import SimpleNamespace
import pytest

# With the optional model extra installed this suite exercises the real collection logic.
pytest.importorskip("particle_sliders.routed_mixer")
from particle_sliders_vibe import text_workflow as flow
from particle_sliders_vibe.text_model import token_gain


def test_teaching_and_strength_measure_the_full_reply(tmp_path):
    from unittest.mock import Mock

    short = dict(text="Start with an accessible venue.", tokens=[1, 2], finish_reason="stop")
    detail = dict(text="A practical example. " * 120 + "Final checklist.",
                  tokens=[1] * 250 + [2], finish_reason="stop")
    host = SimpleNamespace(
        encode=Mock(),
        reply=Mock(side_effect=lambda prompt, *, cue="", strengths=None, **_:
                   detail if cue or strengths else short),
    )
    judge = flow.TextJudge(tmp_path, "verbosity")
    score = Mock(side_effect=lambda _, __, state, ___: {
        "effect": 1.0 if "Final checklist." in state else 0.0, "broken": 0.0,
    })
    judge.reader = SimpleNamespace(decide=score)
    prompt = "How can neighbors start a repair café?"
    cue = "Give a detailed plan with useful examples."
    scene = flow.qualify_scene(host, judge, prompt, [{"positive": cue, "explicit": cue}], lambda _: None)
    assert scene["qualified"]
    assert flow.qualified_pair(scene)["positive"] == detail
    prompts, controls = flow.baseline_panel(host, judge, [prompt], [])
    comparison = flow.compare(host, judge, prompts, controls, 1.0, "constant")
    assert comparison["intact"] and comparison["gain"] == 1.0
    assert comparison["pairs"][0]["on"] == detail

    score.reset_mock()
    host.reply.side_effect = None
    host.reply.return_value = dict(detail, finish_reason="length")
    with pytest.raises(ValueError, match="reached the token limit"):
        flow.compare(host, judge, prompts, controls, 1.0, "constant")
    score.assert_not_called()


def test_truncated_teaching_candidates_cannot_be_scored_or_selected():
    from unittest.mock import Mock

    capped = dict(text="Partial", tokens=[1] * 4096, finish_reason="length")
    plain = dict(text="Plain", tokens=[2], finish_reason="stop")
    good = dict(text="Strong", tokens=[3], finish_reason="stop")
    fallback = dict(text="Useful", tokens=[4], finish_reason="stop")
    host = SimpleNamespace(skip_capped_candidates=True, encode=Mock(), reply=Mock(
        side_effect=[plain, capped, good, fallback, capped]
    ))
    judge = SimpleNamespace(measure=Mock(side_effect=lambda p, r: {
        "effect": {"Plain": 0, "Strong": .95, "Useful": .8}[r["text"]], "broken": 0,
    }))
    options = [
        {"positive": "overrun", "explicit": "overrun"},
        {"positive": "best", "explicit": "longer"},
        {"positive": "next", "explicit": "next"},
    ]
    scene = flow.qualify_scene(host, judge, "A prompt", options, lambda _: None)
    first, second, _ = scene["candidates"]
    assert first["reply"] == second["explicit_reply"] == capped
    assert first["score"] is second["explicit_score"] is None
    assert "token limit" in first["reason"] and "token limit" in second["reason"]
    assert scene["qualified"] and scene["selected_candidate"] == 2
    assert flow.qualified_pair(scene)["positive"] == fallback
    assert judge.measure.call_count == 3 and not flow.has_unmeasured_reply(scene, host)
    second["score"] = None
    assert flow.has_unmeasured_reply(scene, host)  # A missing reading on a complete reply is retryable.


def test_truncated_plain_reply_skips_the_context_without_relaxing_admission():
    from unittest.mock import Mock

    capped = dict(text="Partial", tokens=[1], finish_reason="length")
    host = SimpleNamespace(skip_capped_candidates=True, encode=Mock(), reply=Mock(return_value=capped))
    judge = SimpleNamespace(measure=Mock())
    row = flow.qualify_scene(host, judge, "A prompt", [{"positive": "cue"}], lambda _: None)
    assert not row["qualified"] and row["neutral"] == capped and not row["candidates"]
    assert not flow.measured_context(row) and not flow.has_unmeasured_reply(row, host)
    judge.measure.assert_not_called()


def test_baseline_replaces_a_truncated_control_with_a_complete_reserve(tmp_path):
    from unittest.mock import Mock

    capped = dict(text="Partial", tokens=[1], finish_reason="length")
    complete = dict(text="Answer", tokens=[2], finish_reason="stop")
    score = dict(effect=0, broken=0)
    host = SimpleNamespace(skip_capped_candidates=True, reply=Mock(side_effect=[capped, complete]))
    judge = SimpleNamespace(measure=Mock(return_value=score))
    for _ in range(2):
        assert flow.baseline_panel(host, judge, ["first"], ["spare"], evidence=tmp_path) == (
            ["spare"], [(complete, score)]
        )
    judge.measure.assert_called_once_with("spare", complete)
    assert host.reply.call_count == 2
    saved = flow.read_json(tmp_path / "0.json")
    assert saved["reply"] == capped and saved["score"] is None
    flow.write_json(tmp_path / "0.json", dict(saved, score=score))
    with pytest.raises(ValueError, match="token limit"):
        flow.panel_reply(host, judge, "first", tmp_path / "0.json")


def test_capped_treatment_rejects_only_its_strength_and_replays_without_scoring(tmp_path):
    from unittest.mock import Mock

    capped = dict(text="", tokens=[1] * 4096, finish_reason="length")
    complete = dict(text="Answer", tokens=[2], finish_reason="stop")
    score = dict(effect=.75, broken=0)
    controls = [(complete, dict(effect=0, broken=0))] * 3
    prompts = ["first", "second", "third"]
    host = SimpleNamespace(skip_capped_candidates=True, reply=Mock(side_effect=[complete, capped]))
    judge = SimpleNamespace(measure=Mock(return_value=score))
    for _ in range(2):
        row = flow.compare(host, judge, prompts, controls, 4.5, "constant", evidence=tmp_path)
        assert not row["intact"] and row["gain"] is None
        assert [p["on_score"] for p in row["pairs"]] == [score, None]
        assert row["pairs"][1]["on"] == capped
        assert row["pairs"][1]["gain"] is None
    judge.measure.assert_called_once_with("first", complete)
    assert host.reply.call_count == 2
    assert not (tmp_path / "2.json").exists()
    with pytest.raises(ValueError, match="reached the token limit"):
        flow.compare(host, judge, prompts, controls, 4.5, "constant", evidence=tmp_path, sealed=True)
    saved = flow.read_json(tmp_path / "1.json")
    flow.write_json(tmp_path / "1.json", dict(saved, score=score))
    with pytest.raises(ValueError, match="reached the token limit"):
        flow.compare(host, judge, prompts, controls, 4.5, "constant", evidence=tmp_path)


def test_strength_search_continues_after_capped_probe_and_seals_a_complete_winner(tmp_path):
    from unittest.mock import Mock

    complete = dict(text="Answer", tokens=[2], finish_reason="stop")
    capped = dict(text="Partial", tokens=[1], finish_reason="length")
    raw = tmp_path / "trained.safetensors"
    raw.write_bytes(b"raw")
    host = SimpleNamespace(
        skip_capped_candidates=True, mixer=Mock(), load_adapter=Mock(return_value={"updates": 2}),
        reply=Mock(side_effect=lambda prompt, *, strengths, profiles:
                   capped if strengths["training"] >= 1 else complete),
    )
    judge = SimpleNamespace(measure=Mock(return_value=dict(effect=.75, broken=0)))
    controls = [(complete, dict(effect=.25, broken=0))] * 2
    def search():
        _, winner = flow.tune_text_strength(
            host, judge, tmp_path, raw, 2, controls, lambda *_: None, prompts=["one", "two"],
            evidence=tmp_path / "evidence", fit_sha256="fixture",
        )
        assert winner["alpha"] < 1 and winner["gain"] == .5
        assert len(winner["pairs"]) == 2 and winner["intact"]
        return winner

    before = search()
    probes = flow.read_json(tmp_path / "strengths.json")
    assert probes[0]["alpha"] == 1 and probes[0]["gain"] is None
    assert all(call.args[1] == complete for call in judge.measure.call_args_list)
    host.reply.reset_mock()
    judge.measure.reset_mock()
    assert before == search()
    host.reply.assert_not_called()
    judge.measure.assert_not_called()


def test_capped_candidates_require_an_explicit_opt_in(tmp_path):
    from unittest.mock import Mock

    judge = flow.TextJudge(tmp_path, "warm")
    judge.reader = Mock()
    host = SimpleNamespace(reply=Mock(return_value=dict(text="Partial", tokens=[9], finish_reason="length")))
    with pytest.raises(ValueError, match="token limit"):
        flow.measured_reply(host, judge, "prompt", saved_reply=host.reply())
    with pytest.raises(ValueError, match="token limit"):
        flow.baseline_panel(host, judge, ["first"], ["spare"])
    judge.reader.decide.assert_not_called()


def test_full_training_observes_where_both_answers_end():
    from contextlib import nullcontext
    import torch

    host = SimpleNamespace(
        max_tokens=4096,
        mixer=SimpleNamespace(scales=lambda _: nullcontext()),
        encode=lambda _prompt, cue="": torch.tensor([[9 if cue else 8]]),
        response=lambda ids: ids[:, -1:].float(),
    )
    short = [20] * 10 + [2]
    long = [30] * 250 + [2]
    pair = dict(prompt="Question", cue="Add examples", neutral={"tokens": short}, positive={"tokens": long})
    rows = flow.freeze_rows(host, [pair])
    histories = [row.row.latent[0].tolist() for row in rows]
    assert short[:-1] in histories and long[:-1] in histories
    assert len(rows) <= 6
    assert all(torch.equal(row.row.neutral[:, 1:], row.row.positive[:, 1:]) for row in rows)


def test_opening_histories_observe_teacher_choices_on_both_branches():
    from contextlib import nullcontext
    import torch

    host = SimpleNamespace(
        max_tokens=4096,
        observe_teacher_openings=True,
        mixer=SimpleNamespace(scales=lambda _: nullcontext()),
        encode=lambda _prompt, cue="": torch.tensor([[9 if cue else 8]]),
        response=lambda ids: ids[:, -1:].float(),
    )
    plain = [3, 4, 5, 6, 7, 8]
    cued = [3, 10, 11, 12, 13, 14, 15, 16, 17, 18]
    pair = dict(prompt="Question", cue="Tell a story",
                neutral=dict(tokens=plain + [2], finish_reason="stop"),
                positive=dict(tokens=cued + [2], finish_reason="stop"))
    expected = [cued[:i] for i in range(9)] + [plain[:4], cued, plain]
    rows = flow.freeze_rows(host, [pair])
    assert [r.row.latent[0].tolist() for r in rows] == expected
    for prepared, suffix in zip(rows, expected, strict=True):
        assert prepared.row.neutral.tolist() == [[8] + suffix]
        assert prepared.row.positive.tolist() == [[9] + suffix]
    host.observe_teacher_openings = False
    assert [r.row.latent[0].tolist() for r in flow.freeze_rows(host, [pair])] == [
        [], plain[:4], plain, cued[:5], cued,
    ]


def test_openings_deduplicate_short_replies_and_preserve_legacy_histories():
    from particle_sliders_vibe.text_model import _histories

    pair = dict(neutral=dict(tokens=[3, 2], finish_reason="stop"),
                positive=dict(tokens=[3, 2], finish_reason="stop"))
    assert _histories(pair, full=True, openings=True) == ((), (3,))
    for side in ("neutral", "positive"):
        pair[side]["finish_reason"] = "length"
        with pytest.raises(ValueError, match="complete"):
            _histories(pair, full=True, openings=True)
        assert _histories(pair, full=False, openings=True) == ((), (3, 2))
        pair[side]["finish_reason"] = "stop"


def collection_host(model="tiny-aya", **options):
    return SimpleNamespace(identity={"model": model, "revision": "pinned"},
                           encode=lambda *_: None, **options)


def test_weight_export_groups_complete_prefixes_across_histories():
    import torch
    from particle_sliders_vibe.text_model import _teacher_group

    def group(ids, history=None):
        row = SimpleNamespace(neutral=torch.tensor([ids]), latent=None if history is None else torch.tensor([history]))
        return _teacher_group(0, SimpleNamespace(row=row))

    assert group([1, 2]) == group([1, 2], []) == group([1, 2, 7, 9], [7, 9])
    assert group([1, 2]) != group([1, 3])
    with pytest.raises(ValueError, match="prefix"):
        group([1, 2], [1, 2])


def test_text_fit_flushes_optimizer_metrics_before_each_progress_update(tmp_path, monkeypatch):
    import json

    import torch
    from safetensors import safe_open
    from particle_sliders_vibe import text_model
    from particle_sliders.backends import PreparedResponse, ResponseRow
    from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
    from particle_sliders_vibe import weight_export

    tower = torch.nn.Module()
    layer = torch.nn.Module()
    layer.self_attn = torch.nn.Module()
    for name in text_model.PROJECTIONS:
        setattr(layer.self_attn, name, torch.nn.Linear(4, 4, bias=False))
    tower.layers = torch.nn.ModuleList([layer])
    tower.gradient_checkpointing_enable = lambda **kw: None
    tower.gradient_checkpointing_disable = lambda: None
    host = text_model.TextModel(tower, None, tower, {"model": "tiny-aya"})
    host.response = lambda x: sum(proj(x) for proj in layer.self_attn.children())
    host.next_token_logits = lambda x: x
    monkeypatch.setattr(text_model, "check_resources", lambda: None)
    rows = []
    for value in torch.eye(4).split(1):
        row = ResponseRow(value, value + .25, None, value[:, :0])
        rows.append(PreparedResponse(row, host.response(value + .25), host.response(value)))

    updates = []

    def progress(step, total):
        history = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
        assert [row["step"] for row in history] == list(range(step + 1))
        latest = history[-1]
        assert all(isinstance(latest[k], float) for k in ("g_loss", "d_loss", "d_pen"))
        assert latest["seconds"] * latest["steps_per_second"] == pytest.approx(1)
        updates.append(step)

    checkpoints = []
    snapshots = []

    def capture(step):
        checkpoints.append(step)
        snapshots.append(host.response(rows[0].row.neutral).detach().clone())

    raw = tmp_path / "trained.safetensors"
    config = text_model.fit(host, rows, raw, steps=8, horizon=8,
                            progress=progress, check_output=capture)
    assert config["export_policy"] == EXPORT_V2
    assert verify_receipt(raw)["sha256"] == flow.file_digest(raw)
    assert all(not weight_export.sidecar(path).exists() for path in tmp_path.glob("raw-*.safetensors"))
    assert config["preset"] == "unified_v22"
    assert config["particlegan"] == "0.20.1"
    assert config["formulation"] == text_model.PROFILE == "particle-joint2-r16-v1"
    assert config["format"] == text_model.JOINT2_FORMAT
    assert config["geometry"] == text_model.geometry()
    with host.mixer.scales({"training": 1.}):
        trained = host.response(rows[0].row.neutral)
    assert not torch.equal(trained, rows[0].neutral)
    host.mixer.close()
    assert torch.equal(host.response(rows[0].row.neutral), rows[0].neutral)
    assert host.load_adapter("reload", raw)["geometry"] == config["geometry"]
    with host.mixer.scales({"reload": 1.}):
        torch.testing.assert_close(host.response(rows[0].row.neutral), snapshots[-1])
    assert config["ema_decay"] is None and config["weights"] == "raw"
    with safe_open(raw, framework="pt") as file:
        assert json.loads(flow.canonical(config)) == json.loads(file.metadata()["text_vibe"])
    assert updates == list(range(1, 9))
    assert checkpoints == [2, 4, 6, 8]
    history = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in history if "kl_to_teacher" in r] == [0, 1, 2, 4, 6, 8]
    assert "g_loss" not in history[0]


def test_teacher_probe_matches_forward_kl_and_uses_the_frozen_baseline():
    import math
    import torch
    from particle_sliders_vibe.text_model import TeacherProbe

    # p_teacher = [1/4, 3/4], p_off = [1/2, 1/2]; the ON response matches the teacher.
    target = torch.tensor([[0., math.log(3)]])
    rows = [SimpleNamespace(target=target, neutral=torch.zeros_like(target),
                            row=SimpleNamespace(neutral=torch.tensor([i]))) for i in range(20)]
    seen = []
    def respond(ids):
        assert not torch.is_grad_enabled()
        seen.append(ids.item())
        return target
    host = SimpleNamespace(device="cpu", next_token_logits=lambda h: h, response=respond)
    probe = TeacherProbe(host, rows)
    off = probe.measure(baseline=True)
    assert seen == []
    assert off["teacher_hidden_mse"] == pytest.approx(math.log(3) ** 2 / 2)
    assert off["teacher_logit_mse"] == off["teacher_hidden_mse"]
    assert off["kl_to_teacher"] == pytest.approx(.25 * math.log(.5) + .75 * math.log(1.5))
    assert off["teacher_top1_pct"] == 0
    on = probe.measure()
    assert seen == [0, 2, 5, 8, 10, 13, 16, 19]
    assert on == {"teacher_probe_rows": 8, "teacher_hidden_mse": 0., "teacher_logit_mse": 0.,
                  "kl_to_teacher": 0., "teacher_top1_pct": 100.}


@pytest.mark.parametrize("model", ["tiny-aya", "inkling-2-mini", "glimmer"])
def test_teacher_logits_include_native_output_scaling(model):
    import torch
    from particle_sliders_vibe.text_model import TextModel

    head = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    head.weight.data.copy_(torch.eye(2))
    native = SimpleNamespace(lm_head=head, logit_scale=.5, logit_softcap=lambda x: 3 * (x / 3).tanh(),
                             config=SimpleNamespace(text_config=SimpleNamespace(output_multiplier=2.,
                                                                                final_logit_softcapping=4.)))
    host = SimpleNamespace(model=native, identity={"model": model})
    hidden = torch.tensor([[.5, 8.]])
    expected = {"tiny-aya": hidden / 2, "inkling-2-mini": native.logit_softcap(hidden),
                "glimmer": (4 * (hidden.bfloat16() / 2).tanh()).float()}
    torch.testing.assert_close(TextModel.next_token_logits(host, hidden), expected[model])


def test_qualification_retries_missing_slots_and_requires_intact_replies(
    tmp_path, monkeypatch
):
    calls = []

    def reply(prompt, *, cue=""):
        calls.append((prompt, cue))
        return {"text": cue or "ordinary", "tokens": [1, 2]}

    def measure(prompt, reply):
        broken = (
            "a pottery workshop" in prompt
            and prompt.startswith("Write")
            and reply["text"] != "ordinary"
        )
        return {"effect": float(reply["text"] != "ordinary"), "broken": float(broken)}

    monkeypatch.setattr(flow, "TOPICS", flow.TOPICS[:16])
    pairs = flow.qualify(
        collection_host(reply=reply),
        SimpleNamespace(measure=measure),
        tmp_path,
        "warm",
        lambda *_: None,
    )
    assert len(pairs) == 16
    assert len([p for p, c in calls if not c]) == 17
    assert any(
        p["prompt"].startswith("Tell") and "pottery" in p["prompt"] for p in pairs
    )



def test_empty_text_batch_lowers_effect_cutoff_and_reuses_measured_replies(tmp_path, monkeypatch):
    monkeypatch.setenv("SLIDERS_VIBE_TEACHER_BATCH_SIZE", "8")
    monkeypatch.setattr(flow, "TOPICS", flow.TOPICS[:16])
    counted = []

    def reply(prompt, *, cue=""):
        counted.append((prompt, cue))
        return {"text": cue or "plain"}

    def measure(prompt, reply):
        return {"effect": .61 if reply["text"] != "plain" else .05, "broken": 0}

    pairs = flow.qualify(collection_host(reply=reply),
                         SimpleNamespace(measure=measure), tmp_path, "warmth", lambda *_: None)
    result = flow.read_json(tmp_path / "teachers.json")
    assert result["admission"]["changes"] == [{"after": 8, "previous": 65, "current": 60}]
    assert len(pairs) == 16
    assert len([p for p, cue in counted if not cue]) == 16


def test_resume_fixed_search_keeps_pairs_and_measured_replies_then_writes_fresh_contexts(tmp_path, monkeypatch):
    monkeypatch.setenv("SLIDERS_VIBE_TEACHER_BATCH_SIZE", "8")
    monkeypatch.setattr(flow, "TOPICS", flow.TOPICS[:16])
    historical = tmp_path / "previous"
    output = tmp_path / "continued"
    (historical / "prompt-rewrites").mkdir(parents=True)
    output.mkdir()
    flow.write_json(historical / "prompt-rewrites" / "writer.json", {"phrase": "warm"})
    reply = {"text": "styled", "tokens": [1]}
    plain = {"text": "plain", "tokens": [2]}
    attempts = [dict(
        round=4, slot=i, prompt=f"Past prompt {i}", neutral=plain,
        neutral_score={"effect": .05, "broken": 0},
        qualified=i < 4, selected_candidate=0 if i < 4 else None,
        candidates=[dict(cue="style", explicit="style", reply=reply, gain=.65 if i < 4 else .56,
                         score={"effect": .70 if i < 4 else .61, "broken": 0})],
    ) for i in range(12)]
    prior_pairs = [dict(prompt=r["prompt"], neutral=plain, positive=reply, sampling_cue="style", cue="style")
                   for r in attempts[:4]]
    flow.write_json(historical / "teachers.json", dict(attempts=attempts, qualified=prior_pairs))
    original = (historical / "teachers.json").read_bytes()
    drafted = []
    generated = []

    def author(root, vibe, task, slots, progress, provider):
        drafted.append((task, list(slots)))
        return {str(i): {"neutral": f"Fresh prompt {i}", "treatments": [{"positive": "style", "explicit": "style"}]}
                for i in slots}

    def generate(prompt, *, cue=""):
        generated.append(prompt)
        return reply if cue else plain

    monkeypatch.setattr(flow, "authored_round", author)
    host = collection_host("inkling-2-mini", reply=generate)
    saved = flow.load_teacher_search(historical, "warm", flow.teacher_search_binding(host, "warm", None))
    pairs = flow.qualify(host,
                         SimpleNamespace(measure=lambda p, r: {"effect": .65 if r == reply else .05, "broken": 0}),
                         output, "warm", lambda *_: None, saved_search=saved)
    assert (historical / "teachers.json").read_bytes() == original
    assert len(pairs) == 16 and pairs[:4] == prior_pairs
    assert len(drafted) == 1 and "round 5" in drafted[0][0] and drafted[0][1] == [12, 13, 14, 15]
    assert all(prompt.startswith("Fresh prompt") for prompt in generated)
    evidence = flow.read_json(output / "teachers.json")
    assert evidence["admission"]["changes"] == [{"after": 12, "previous": 65, "current": 60}]
    assert [r["round"] for r in evidence["attempts"]] == [4] * 12 + [5] * 4


def test_token_profiles_have_equal_dose_across_the_first_eight_tokens():
    for profile in ("constant", "early", "late"):
        assert sum(token_gain(profile, i) for i in range(8)) == 8.0
        assert token_gain(profile, 8) == 1.0
    assert token_gain("early", 0) > token_gain("late", 0)
    with pytest.raises(ValueError):
        token_gain("typo", 0)


@pytest.mark.parametrize("model", ["glimmer", "tiny-aya"])
def test_publish_replayed_calibrated_strength_without_confirmation(monkeypatch, tmp_path, model, v2_proof):
    import json
    from dataclasses import dataclass
    from safetensors import safe_open
    from safetensors.torch import save_file
    import torch

    @dataclass
    class Row:
        target: int

    class Host:
        def __init__(self):
            self.identity = {"model": model}
            self.profile = "constant"
            self.alpha = 1.0
            self.mixer = SimpleNamespace(close=lambda: None)

        def reply(self, prompt, *, strengths=None, profiles=None):
            assert prompt not in (*flow.CONFIRM, *flow.CONFIRM_RESERVE)
            if not strengths:
                gain = 0
            else:
                # Hosts serve strength relative to the loaded export's searched alpha.
                alpha = next(iter(strengths.values())) * self.alpha
                profile = next(iter(profiles.values())) if profiles else self.profile
                # Strong adapters break output at the conventional strength.
                gain = -1 if alpha >= 0.5 else max(0, 100 - round(100 * abs(alpha - 0.25)))
                if gain >= 0 and profile != "late":
                    gain //= 2
            return dict(text=str(gain), tokens=[gain])

        def load_adapter(self, key, path, *, calibrated=True):
            from particle_sliders.calibration import read_calibration

            with safe_open(path, framework="pt") as f:
                meta = json.loads(f.metadata()["text_vibe"])
            self.profile = meta.get("schedule", "constant")
            self.alpha = read_calibration(meta).alpha if calibrated else 1.0
            return meta

    judge = SimpleNamespace(
        measure=lambda p, r: dict(
            effect=max(0, int(r["text"])) / 100, broken=float(r["text"] == "-1")
        )
    )

    def qualified(host, judge, root, vibe, progress):
        pairs = [dict(prompt="training prompt")]
        flow.write_json(root / "teachers.json", dict(qualified=pairs))
        return pairs

    monkeypatch.setattr(flow, "qualify", qualified)
    monkeypatch.setattr(flow, "freeze_rows", lambda *args: [Row(1)])
    monkeypatch.setattr(flow, "TextJudge", lambda *args: judge)

    def fit(host, rows, path, *, steps, check_output, **options):
        meta = dict(updates=steps, weights="raw", export_policy=v2_proof["policy"])
        save_file(dict(a=torch.ones(1)), path, metadata={"text_vibe": json.dumps(meta)})
        flow.weight_export.bind(path, v2_proof)
        check_output(steps)
        return meta

    monkeypatch.setattr(flow, "fit", fit)
    root = tmp_path / "run"
    out, report = flow.train_vibe(Host(), "warmth", root, steps=1, progress=lambda *_: None)
    assert out.is_file()
    from particle_sliders.export_v2 import verify_receipt

    fitted = verify_receipt(root / "trained.safetensors")
    assert fitted == flow.read_json(root / "fit-complete.json")["export_v2"]
    assert fitted["sha256"] != report["export_v2"]["sha256"]
    assert verify_receipt(out) == dict(fitted, sha256=flow.file_digest(out)) == report["export_v2"]
    assert abs(report["alpha"] - 0.25) <= 1 / 32 and report["schedule"] == "late"
    assert "confirmation" not in report
    assert not (root / "confirmation.json").exists()
    assert report["ranking"]["gain"] >= 0.96
    assert report["replay_tokens"] == report["ranking"]["pairs"][0]["on"]["tokens"]
    assert flow.read_json(root / "fit-checks.json")[0]["score"]["broken"] == 1
    # The searched alpha travels in the export: strength 1.0 serves it.
    from particle_sliders.calibration import load_calibration
    served = load_calibration(out)
    assert served.calibrated and served.alpha == report["alpha"] == report["ranking"]["alpha"]
    detail = served.detail
    assert detail["method"] == "fit-sweep+ranking" and detail["gain"] == report["ranking"]["gain"]
    assert detail["intact"] is True and detail["confirmation"] == "not-run" and detail["schedule"] == "late"
    assert [report["alpha"], report["ranking"]["gain"]] in detail["sweep"]
    assert len(detail["sweep"]) == len([row for row in flow.read_json(root / "strengths.json")
                                        if row["schedule"] == "late"])


@pytest.mark.parametrize(
    "model,interruption",
    [
        ("inkling-2-mini", "before-strength"),
        ("glimmer", "before-replay"),
        ("tiny-aya", "publication"),
    ],
)
@pytest.mark.parametrize("gain", [1., 0., -.25])
def test_resumes_completed_fit_from_bound_evidence(monkeypatch, tmp_path, model, interruption, gain, v2_proof):
    import json
    from dataclasses import dataclass
    from safetensors import safe_open
    from safetensors.torch import save_file
    import torch

    @dataclass
    class Row:
        target: int

    calls = []
    pending = True
    root = tmp_path / "run"
    recovered = tmp_path / "recovered"

    class Host:
        def __init__(self):
            self.identity = {"model": model, "revision": "pinned"}
            self.mixer = SimpleNamespace(close=lambda: None)

        def reply(self, prompt, *, strengths=None, profiles=None):
            mode = next(iter(strengths), "off") if strengths else "off"
            calls.append(("render", mode, prompt))
            return dict(text=mode, tokens=[0 if mode == "off" else 1])

        def load_adapter(self, key, path, *, calibrated=True):
            with safe_open(path, framework="pt") as file:
                return json.loads(file.metadata()["text_vibe"])

    def measure(prompt, reply):
        calls.append(("judge", reply["text"], prompt))
        return dict(effect=max(0, -gain) + gain * reply["tokens"][0], broken=0)

    def qualified(host, judge, root, vibe, progress, **kwargs):
        pairs = [dict(prompt="candidate")]
        flow.write_json(root / "teachers.json", dict(qualified=pairs))
        return pairs

    def fit(host, rows, path, *, steps, **options):
        calls.append(("fit", steps, None))
        meta = dict(identity=host.identity, updates=steps, weights="raw", export_policy=v2_proof["policy"])
        save_file(dict(a=torch.ones(1)), path, metadata={"text_vibe": json.dumps(meta)})
        flow.weight_export.bind(path, v2_proof)
        return meta

    def load_plan(root, *args, **options):
        root.mkdir()
        return {}

    def progress(stage, *args):
        if interruption == "before-replay" and pending and stage == "replay":
            raise RuntimeError("interrupted before replay")
        if interruption == "before-strength" and pending and stage == "strength":
            raise RuntimeError("interrupted before calibration")

    write_json = flow.write_json

    def write(path, value):
        if interruption == "publication" and pending and path.name == "result.json":
            raise RuntimeError("interrupted after artifact promotion")
        write_json(path, value)

    monkeypatch.setattr(flow, "prepare_inkling_prompts", load_plan)
    monkeypatch.setattr(flow, "qualify", qualified)
    monkeypatch.setattr(flow, "freeze_rows", lambda *args: [Row(1)])
    monkeypatch.setattr(flow, "TextJudge", lambda *args: SimpleNamespace(measure=measure))
    monkeypatch.setattr(flow, "fit", fit)
    monkeypatch.setattr(flow, "write_json", write)

    opts = {"advisory_final": True} if gain <= 0 else {}
    with pytest.raises((RuntimeError, ValueError), match="interrupted|unmeasured"):
        flow.train_vibe(Host(), "warmth", root, steps=1, progress=progress, **opts)
    raw = root / "trained.safetensors"
    fit_receipt = flow.read_json(root / "fit-complete.json")
    assert fit_receipt["raw_sha256"] == flow.file_digest(raw)
    assert ("fit", 1, None) in calls
    assert (root / "slider.safetensors").exists() == (interruption == "publication")

    if interruption == "before-replay":
        # A failed verdict left by an older worker must not block the saved fit.
        flow.write_json(root / "confirmation.json", {"status": "failed"})
        old_calls = list(calls)
        preserved = {file.relative_to(root): file.read_bytes() for file in root.rglob("*") if file.is_file()}
        wrong_host = Host()
        wrong_host.identity["revision"] = "other-runtime"
        with pytest.raises(ValueError, match="different model"):
            flow.train_vibe(wrong_host, "warmth", recovered, progress=progress, fit_source=root)
        assert not recovered.exists() and calls == old_calls

        original = raw.read_bytes()
        raw.write_bytes(original + b"wrong candidate")
        with pytest.raises(ValueError, match="committed RAW"):
            flow.train_vibe(Host(), "warmth", recovered, progress=progress, fit_source=root)
        assert not recovered.exists() and calls == old_calls
        raw.write_bytes(original)
        frozen = root / "frozen-targets.pt"
        targets = frozen.read_bytes()
        frozen.write_bytes(targets + b"wrong inputs")
        with pytest.raises(ValueError, match="frozen teaching collection"):
            flow.train_vibe(Host(), "warmth", recovered, progress=progress, fit_source=root)
        assert not recovered.exists() and calls == old_calls
        frozen.write_bytes(targets)
        controls_file, = (root / "qualification").glob("*/ranking/off/selected.json")
        controls = controls_file.read_bytes()
        altered = flow.read_json(controls_file)
        altered[0]["score"]["effect"] = 1.
        flow.write_json(controls_file, altered)
        calls.clear()
        with pytest.raises(ValueError, match="original readings"):
            flow.train_vibe(Host(), "warmth", root, progress=progress, resume_fit=True)
        assert calls == []
        controls_file.write_bytes(controls)
    elif interruption == "publication":
        before = (root / "slider.safetensors").read_bytes()

    pending = False
    calls.clear()
    if interruption == "before-replay":
        out, report = flow.train_vibe(Host(), "warmth", recovered, progress=progress, fit_source=root, **opts)
        assert out.parent == recovered
        assert not (recovered / "confirmation.json").exists()
        assert {file.relative_to(root): file.read_bytes() for file in root.rglob("*") if file.is_file()} == preserved
        assert calls == [("render", "replay", flow.RANK[0])]
    else:
        out, report = flow.train_vibe(Host(), "warmth", root, progress=progress, resume_fit=True, **opts)
    assert report["ranking"]["gain"] == gain == report["alpha_detail"]["gain"]
    assert report["replay_tokens"] == report["ranking"]["pairs"][0]["on"]["tokens"]
    assert out.is_file() and report["raw_sha256"] == fit_receipt["raw_sha256"]
    assert all(call[0] != "fit" for call in calls)
    assert report == flow.read_json(out.with_name("result.json"))
    if interruption == "publication":
        assert calls == [] and out.read_bytes() == before
    if gain <= 0:
        with pytest.raises(ValueError, match="positive vibe gain"):
            flow.train_vibe(Host(), "warmth", root, progress=progress, resume_fit=True)


@pytest.mark.parametrize(("gain", "intact"), [(None, False), (.2, False), (None, True), (float("nan"), True)])
def test_advisory_text_strength_still_needs_measured_intact_replies(tmp_path, monkeypatch, gain, intact):
    raw = tmp_path / "trained.safetensors"
    raw.write_bytes(b"weights")
    host = SimpleNamespace(mixer=SimpleNamespace(close=lambda: None), load_adapter=lambda *a, **k: {"updates": 2})
    monkeypatch.setattr(flow, "compare", lambda *a, **k: dict(alpha=a[4], gain=gain, intact=intact))
    with pytest.raises(ValueError):
        flow.tune_text_strength(host, None, tmp_path, raw, 2, [], lambda *_: None, advisory_final=True)
    assert not (tmp_path / "confirmation-selection.json").exists()


def test_unusable_controls_are_replaced_before_measuring_steered_replies():
    host = SimpleNamespace(reply=lambda prompt, **kwargs: {"text": prompt, "tokens": [1]})
    judge = SimpleNamespace(measure=lambda p, r: None if p == "refused" else
                            dict(effect=0.1, broken=float(p == "broken")))
    prompts, controls = flow.baseline_panel(host, judge, ["good", "broken"], ["refused", "second"])
    assert prompts == ["good", "second"] and len(controls) == 2
    judge.measure = lambda *_: None
    row = flow.compare(host, judge, prompts, controls, 0.5, "constant")
    assert not row["intact"] and row["gain"] is None
    with pytest.raises(ValueError, match="0 of 2"):
        flow.baseline_panel(host, judge, prompts, ["retry"])


def test_reusing_frozen_targets_binds_the_vibe_model_and_hashes(tmp_path):
    from dataclasses import asdict
    from hashlib import sha256
    import torch

    src = tmp_path / "source"
    src.mkdir()
    identity = {"model": "glimmer", "revision": "pinned"}
    pairs = [{"prompt": f"training question {i}"} for i in range(16)]
    flow.write_json(src / "teachers.json", {"qualified": pairs})
    tensor = torch.ones(1, 3)
    row = flow.PreparedResponse(
        flow.ResponseRow(tensor, tensor, None, tensor), tensor, tensor
    )
    torch.save([asdict(row)] * len(pairs), src / "frozen-targets.pt")
    flow.write_json(
        src / "frozen-source.json",
        dict(
            format="text-vibe-frozen-v1",
            identity=identity,
            vibe="warm",
            teachers_sha256=sha256((src / "teachers.json").read_bytes()).hexdigest(),
            targets_sha256=sha256((src / "frozen-targets.pt").read_bytes()).hexdigest(),
        ),
    )
    destination = tmp_path / "fresh"
    destination.mkdir()
    kept, rows = flow.load_frozen(src, destination, identity, "warm")
    assert kept == pairs
    newer = dict(identity, placement="full")
    accepts_old = lambda old: old == identity
    kept, rows = flow.load_frozen(src, destination, newer, "warm", matches_frozen_identity=accepts_old)
    assert kept == pairs
    assert flow.read_json(destination / "frozen-source.json")["identity"] == identity
    saved = dict(model=identity, judge="pinned", max_tokens=24)
    current = dict(saved, model=newer)
    assert flow.matches_binding(saved, current, accepts_old)
    assert not flow.matches_binding(saved, current, None)
    assert not flow.matches_binding(saved, dict(current, max_tokens=12), accepts_old)
    assert not flow.matches_binding(saved, dict(current, judge="different"), accepts_old)
    assert torch.equal(rows[0].target, row.target)
    with pytest.raises(ValueError, match="different base model or vibe"):
        flow.load_frozen(src, destination, {"model": "tiny-aya"}, "warm")
    with pytest.raises(ValueError, match="different base model or vibe"):
        flow.load_frozen(src, destination, identity, "rhyme")
    (src / "frozen-targets.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash changed"):
        flow.load_frozen(src, destination, identity, "warm")


def test_product_defaults_match_the_qualified_training_budgets():
    from particle_sliders_vibe.text_model import TEXT_RECIPES, TextRecipe

    assert TEXT_RECIPES["inkling-2-mini"] == TextRecipe(448, 1024, 1, 0.00075, 0.009)
    assert TEXT_RECIPES["tiny-aya"] == TextRecipe(448, 1024, 1, 0.00075, 0.009)
    assert TEXT_RECIPES["glimmer"] == TextRecipe(32, 128, 7, 0.001, 0.018)


def test_constant_text_tunes_only_final_raw_and_reserves_before_confirmation(
    tmp_path, monkeypatch
):
    final = tmp_path / "trained.safetensors"
    final.write_bytes(b"final RAW")
    (tmp_path / "raw-336.safetensors").write_bytes(b"earlier RAW")
    loaded = []

    def load(key, path, *, calibrated=True):
        assert not calibrated
        loaded.append(path)
        return {"updates": 448}

    host = SimpleNamespace(mixer=SimpleNamespace(close=lambda: None), load_adapter=load)

    def compare(host, judge, prompts, off, alpha, profile):
        assert prompts == flow.RANK and profile == "constant"
        return dict(alpha=alpha, schedule=profile, gain=1 - (alpha - 2.375) ** 2 / 3, intact=True)

    monkeypatch.setattr(flow, "compare", compare)
    with pytest.raises(ValueError, match="update count"):
        flow.tune_constant_text(host, None, tmp_path, final, 224, [], lambda *_: None)
    loaded.clear()
    meta, winner = flow.tune_constant_text(host, None, tmp_path, final, 448, [], lambda *_: None)
    assert loaded == [final] and meta["updates"] == 448
    assert abs(winner["alpha"] - 2.375) <= 1 / 32
    digest = flow.sha256(final.read_bytes()).hexdigest()
    assert flow.read_json(tmp_path / "training-selection.json") == dict(
        selected=final.name, updates=448, raw_sha256=digest
    )
    selection = flow.read_json(tmp_path / "confirmation-selection.json")
    assert selection["raw_sha256"] == digest
    assert selection["prompts"] == list(flow.CONFIRM)
    assert selection["alpha"] == winner["alpha"]


def test_authored_instructions_render_then_freeze_the_winning_explicit_cue(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(flow, "TOPICS", flow.TOPICS[:16])
    plan = {
        str(i): {
            "neutral": f"neutral {i}",
            "treatments": [
                {"positive": f"render {j}", "explicit": f"strong {j}"} for j in range(3)
            ],
        }
        for i in range(16)
    }
    calls = []

    def reply(prompt, *, cue=""):
        assert prompt.startswith("neutral ")
        calls.append(cue)
        return {"text": cue or "plain", "tokens": [1, 2]}

    judge = SimpleNamespace(
        measure=lambda prompt, r: {
            "broken": 0,
            "effect": 1.0 if r["text"] in ("render 2", "strong 2") else 0,
        }
    )
    pairs = flow.qualify(
        collection_host("inkling-2-mini", reply=reply),
        judge,
        tmp_path,
        "warmth",
        lambda *_: None,
        plan,
    )
    assert calls == ["", "render 0", "render 1", "render 2", "strong 2"] * 16
    assert len(pairs) == 16 and all(p["cue"] == "strong 2" for p in pairs)
    assert all(p["sampling_cue"] == "render 2" for p in pairs)
    assert all(p["positive"]["text"] == "strong 2" for p in pairs)


def test_unmeasured_and_already_styled_baselines_skip_candidate_requests():
    def reply(prompt, *, cue=""):
        assert not cue
        return {"text": prompt}

    host = SimpleNamespace(encode=lambda *_: None, reply=reply)
    options = [dict(positive="advice", explicit="stronger")]
    for off in (None, {"effect": 0.75, "broken": 0}, {"effect": 0, "broken": 1}):
        judge = SimpleNamespace(measure=lambda *_: off)
        row = flow.qualify_scene(host, judge, "neutral", options, lambda _: None)
        assert not row["qualified"] and row["candidates"] == []


def test_rejects_unencodable_or_unmeasured_explicit_and_tries_next_candidate():
    replies = []

    def encode(prompt, cue):
        if cue == "oversize":
            raise ValueError("this text backend accepts up to 256 prompt tokens")

    def reply(prompt, *, cue):
        replies.append(cue)
        return {"text": cue or "plain"}

    host = SimpleNamespace(encode=encode, reply=reply)
    scores = dict(plain=0, best=1, second=0.9, third=0.8, usable=0.9)

    def measure(prompt, reply):
        effect = scores.get(reply["text"])
        return None if effect is None else {"effect": effect, "broken": 0}

    options = [
        dict(positive="best", explicit="oversize"),
        dict(positive="second", explicit="refused"),
        dict(positive="third", explicit="usable"),
    ]
    row = flow.qualify_scene(
        host, SimpleNamespace(measure=measure), "neutral", options, lambda _: None
    )
    assert row["qualified"] and row["selected_candidate"] == 2
    assert "256" in row["candidates"][0]["reason"]
    assert row["candidates"][1]["explicit_score"] is None
    assert replies == ["", "best", "second", "third", "refused", "usable"]


def test_reauthoring_missing_slots_releases_host_and_keeps_teachers_stage(
    tmp_path, monkeypatch
):
    from contextlib import contextmanager

    monkeypatch.setattr(flow, "TOPICS", flow.TOPICS[:16])
    state = {"paused": False}
    events = []

    @contextmanager
    def paused():
        state["paused"] = True
        try:
            yield
        finally:
            state["paused"] = False

    def reply(prompt, *, cue):
        assert not state["paused"]
        return {"text": cue or "plain", "tokens": [0]}

    def plan(slots, task):
        return {
            str(i): {
                "neutral": f"{task} {i}",
                "treatments": [{"positive": "positive", "explicit": "explicit"}],
            }
            for i in slots
        }

    def author(root, vibe, task, slots, progress, provider):
        assert state["paused"] and slots == [0]
        progress("writing_prompts", 0, 1, "Writing the missing context")
        return plan(slots, task)

    def score(prompt, reply):
        return {
            "effect": float(reply["text"] != "plain" or prompt == "first 0"),
            "broken": 0,
        }

    monkeypatch.setattr(flow, "authored_round", author)
    pairs = flow.qualify(
        collection_host("inkling-2-mini", reply=reply, pause_for_writer=paused),
        SimpleNamespace(measure=score),
        tmp_path,
        "warm",
        lambda *row: events.append(row),
        plan(range(16), "first"),
    )
    assert len(pairs) == 16
    assert ("teachers", 15, 16, "Writing the missing context") in events


def test_qualification_replaces_repeated_and_reserved_contexts_without_sampling(tmp_path, monkeypatch):
    monkeypatch.setattr(flow, "TOPICS", flow.TOPICS[:16])
    reserved = [
        flow.RANK[0],
        flow.CONFIRM[0],
        flow.RANK_RESERVE[0],
        flow.CONFIRM_RESERVE[0],
    ]
    prompts = [
        "Describe the library",
        "DESCRIBE   THE LIBRARY?",
        *reserved,
        *(f"Visit location {i}" for i in range(6, 16)),
    ]

    def scene(prompt):
        return {
            "neutral": prompt,
            "treatments": [{"positive": "cue", "explicit": "cue"}],
        }

    def rewrites(_root, _vibe, _task, slots, _progress, _provider):
        assert slots == [1, 2, 3, 4, 5]
        return {str(i): scene(f"Next task {i}") for i in slots}

    called = []

    def reply(prompt, *, cue):
        called.append(prompt)
        return {"text": cue or "plain", "tokens": [0]}

    monkeypatch.setattr(flow, "authored_round", rewrites)
    judge = SimpleNamespace(
        measure=lambda p, r: {"effect": float(r["text"] == "cue"), "broken": 0}
    )
    pairs = flow.qualify(
        collection_host("inkling-2-mini", reply=reply),
        judge,
        tmp_path,
        "warmth",
        lambda *_: None,
        {str(i): scene(p) for i, p in enumerate(prompts)},
    )
    assert len({flow.prompt_key(pair["prompt"]) for pair in pairs}) == 16
    assert set(called).isdisjoint([prompts[1], *reserved])


@pytest.mark.parametrize("last", ["  TEACHER    0? ", flow.CONFIRM_RESERVE[3]])
def test_frozen_refit_rejects_repeated_or_reserved_teacher(tmp_path, last):
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    target.mkdir()
    pairs = [{"prompt": f"teacher {i}"} for i in range(15)] + [{"prompt": last}]
    flow.write_json(source / "teachers.json", {"qualified": pairs})
    # An invalid collection should be rejected before deserializing the tensors.
    tensors = source / "frozen-targets.pt"
    tensors.write_bytes(b"unused")
    flow.write_json(
        source / "frozen-source.json",
        {
            "format": "text-vibe-frozen-v1",
            "identity": {},
            "vibe": "warmth",
            "teachers_sha256": flow.sha256(
                (source / "teachers.json").read_bytes()
            ).hexdigest(),
            "targets_sha256": flow.sha256(tensors.read_bytes()).hexdigest(),
        },
    )
    with pytest.raises(ValueError, match="repeated or reserved prompt"):
        flow.load_frozen(source, target, {}, "warmth")


def test_resume_preserves_completed_teacher_order_and_stops_at_target(tmp_path):
    source = tmp_path / "source"
    destination = tmp_path / "resumed"
    reply = {"text": "plain", "tokens": [1]}
    styled = {"text": "styled", "tokens": [2]}
    candidate = dict(cue="warm", explicit="warm", reply=styled,
                     score={"effect": .70, "broken": 0}, gain=.65)
    attempts = [
        dict(round=1, slot=i, prompt=f"Context {i}", neutral=reply,
             neutral_score={"effect": .05, "broken": 0},
             qualified=i < 16, selected_candidate=0 if i < 16 else None,
             candidates=[candidate])
        for i in range(17)
    ]
    # An earlier attempt cleared a relaxed cutoff after the other teachers.
    ordered = [dict(prompt=r["prompt"], neutral=reply, positive=styled,
                    sampling_cue="warm", cue="warm") for r in [*attempts[1:16], attempts[0]]]
    host = collection_host("inkling-2-mini")
    binding = flow.teacher_search_binding(host, "friendly", None)
    flow.write_json(source / "teachers.json", dict(vibe="friendly", attempts=attempts, qualified=ordered, binding=binding))
    saved = flow.load_teacher_search(source, "friendly", binding, require_binding=True)
    restored = flow.qualify(host, None, destination, "friendly", lambda *_: None, saved_search=saved)
    assert restored == ordered
    journal = flow.read_json(destination / "teachers.json")
    assert journal["qualified"] == ordered and journal["attempts"] == attempts


@pytest.mark.parametrize("model", ["glimmer", "tiny-aya", "inkling-2-mini"])
def test_resume_measures_the_saved_reply_without_regenerating_or_rejudging_other_rows(
    model, tmp_path, monkeypatch,
):
    monkeypatch.setattr(flow, "TEACHER_TARGET", 1)
    source = tmp_path / "source"
    source.mkdir()
    host = collection_host(model, reply=lambda p, cue: {"text": cue or "plain", "tokens": [len(cue)]})
    cue = {"positive": "style", "explicit": "stronger style"}
    unavailable = SimpleNamespace(measure=lambda p, r: {
        "plain": {"effect": .0, "broken": 0}, "style": {"effect": .7, "broken": 0},
    }.get(r["text"]))
    record = flow.qualify_scene(host, unavailable, "Original prompt", [cue], lambda *_: None)
    record.update(round=1, slot=0)
    assert record["candidates"][0]["explicit_score"] is None
    binding = flow.teacher_search_binding(host, "warm", None)
    write = source / "teachers.json"
    flow.write_json(write, dict(attempts=[record], qualified=[], vibe="warm", binding=binding))
    original = write.read_bytes()

    def restored_measure(prompt, reply):
        assert prompt == "Original prompt"
        assert reply == record["candidates"][0]["explicit_reply"]
        return {"effect": .9, "broken": 0}

    host.reply = lambda *a, **k: pytest.fail("The saved replies are already generated")
    judge = SimpleNamespace(measure=restored_measure)
    restored = flow.load_teacher_search(source, "warm", binding, require_binding=True)
    result = flow.qualify(host, judge, tmp_path / "continue", "warm", lambda *_: None, saved_search=restored)
    assert result[0]["cue"] == "stronger style"
    assert result[0]["positive"]["text"] == "stronger style"
    assert write.read_bytes() == original


@pytest.mark.parametrize("model", ["glimmer", "tiny-aya"])
def test_resume_uses_unvisited_slots_in_the_fixed_text_round(model, tmp_path, monkeypatch):
    monkeypatch.setattr(flow, "TEACHER_TARGET", 2)
    monkeypatch.setattr(flow, "TOPICS", flow.TOPICS[:2])
    called = []

    def reply(prompt, *, cue=""):
        called.append(prompt)
        return {"text": cue or "plain", "tokens": [len(cue)]}

    host = collection_host(model, reply=reply)
    judge = SimpleNamespace(measure=lambda p, r: {"effect": float(r["text"] != "plain"), "broken": 0})
    source = tmp_path / "first"

    def interrupt(stage, step, total, message):
        if step == 1:
            raise RuntimeError("interrupted after the first saved teacher")

    with pytest.raises(RuntimeError, match="interrupted"):
        flow.qualify(host, judge, source, "warm", interrupt)
    binding = flow.teacher_search_binding(host, "warm", None)
    saved = flow.load_teacher_search(source, "warm", binding, require_binding=True)
    called.clear()
    monkeypatch.setattr(flow, "authored_round", lambda *args: pytest.fail("Expected the fixed prompt round"))
    result = flow.qualify(host, judge, tmp_path / "continued", "warm", lambda *_: None, saved_search=saved)
    assert [r["prompt"] for r in result] == [flow.TASKS[0].format(topic) for topic in flow.TOPICS]
    assert set(called) == {result[1]["prompt"]}


@pytest.mark.parametrize("changed", ["model", "revision", "max_tokens", "judge", "vibe"])
def test_bound_text_search_validation_precedes_output_claim(changed, tmp_path):
    source = tmp_path / "saved"
    output = tmp_path / "continued"
    host = collection_host("glimmer", max_tokens=64)
    provider = SimpleNamespace(endpoint="nano", config={"judge": {"model": "rubric-a"}})
    binding = flow.teacher_search_binding(host, "warm", provider)
    flow.write_json(source / "teachers.json", dict(attempts=[{}], vibe="warm", binding=binding))
    vibe = "warm"
    if changed == "model":
        host.identity["model"] = "tiny-aya"
    elif changed == "revision":
        host.identity["revision"] = "other-snapshot"
    elif changed == "max_tokens":
        host.max_tokens = 65
    elif changed == "judge":
        provider.config["judge"]["model"] = "rubric-b"
    else:
        vibe = "different"

    with pytest.raises(ValueError, match="Saved text teacher search"):
        flow.train_vibe(host, vibe, output, teacher_source=source, provider=provider, progress=lambda *_: None)
    assert not output.exists()


@pytest.mark.parametrize("model", ["glimmer", "tiny-aya", "inkling-2-mini"])
def test_cli_routes_recovery_sources_without_starting_the_writer(model, tmp_path, monkeypatch):
    from contextlib import nullcontext
    from particle_sliders_vibe import text_cli, text_device, text_distill

    host = object()
    monkeypatch.setattr(text_device, "text_host", lambda *_: nullcontext(host))
    monkeypatch.setattr(flow, "prepare_inkling_prompts", lambda *args: pytest.fail("Unexpected new prompt plan"))
    received = []
    distilled = []

    def train(current, vibe, out, **kwargs):
        assert current is host and vibe == "warm" and out == tmp_path / "new"
        received.append(kwargs)
        return out / "slider.safetensors", {}

    monkeypatch.setattr(flow, "train_vibe", train)

    def distill(current, out, *, progress):
        assert current is host and out == tmp_path / "new"
        distilled.append(len(received))
        return out / "distillation" / "adapter_model.safetensors", None, {}

    monkeypatch.setattr(text_distill, "distill_text_vibe", distill)
    args = ["--snapshot", str(tmp_path / "model"), "--vibe", "warm", "--out", str(tmp_path / "new")]
    source = tmp_path / "previous"
    text_cli.main([*args, "--teacher-source", str(source)], model=model)
    text_cli.main([*args, "--frozen-source", str(source)], model=model)
    text_cli.main([*args, "--resume-fit"], model=model)
    text_cli.main([*args, "--fit-source", str(source)], model=model)
    assert received[0]["teacher_source"] == source and received[0]["frozen_source"] is None
    assert received[0]["require_teacher_binding"]
    assert received[1]["teacher_source"] is None and received[1]["frozen_source"] == source
    assert received[2]["resume_fit"] and received[2]["fit_source"] is None
    assert not received[3]["resume_fit"] and received[3]["fit_source"] == source
    assert distilled == [1, 2, 3, 4]
    with pytest.raises(SystemExit):
        text_cli.main([*args, "--teacher-source", str(source), "--frozen-source", str(source)], model=model)
    with pytest.raises(SystemExit):
        text_cli.main([*args, "--resume-fit", "--steps", "1"], model=model)
