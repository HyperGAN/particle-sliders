"""Completion backends use prefixes, exemplars and disjoint calibration panels."""
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("particle_sliders.routed_mixer")
from particle_sliders_vibe import text_workflow as flow
from particle_sliders_vibe.text_backend import ContinuationPrompts
from particle_sliders_vibe.text_writer import write_plan


@pytest.fixture
def prompts(monkeypatch):
    panels = ContinuationPrompts(
        tasks=("Q: What happens at {}?\nA:",),
        ranking=("Q: Where are the keys?\nA:",),
        rank_reserve=("Q: Where is the cat?\nA:",),
        confirmation=("Q: How do you swim?\nA:",),
        confirm_reserve=("Q: What is sunshine?\nA:",),
    )
    backend = SimpleNamespace(completion=panels, writer_target="A Base", writer_model_env="A_WRITER")
    monkeypatch.setattr(flow, "text_backend", lambda name: backend if name == "base" else None)
    monkeypatch.setattr(flow, "writes_text_prompts", lambda name: name == "base")
    return panels


def test_completion_writer_and_resume_are_separate_from_chat(tmp_path, prompts, monkeypatch):
    requests = []

    def ask(body):
        request = json.loads(body["messages"][1]["content"])
        requests.append((body["messages"][0]["content"], request))
        rows = [dict(id=row["id"], neutral=request["task"].format(row["topic"]),
                     treatments=[dict(positive=f"Q: {n}?\nA: Yarr!",
                                      explicit=f"Q: {n}?\nA: Yarr, me hearty!")
                                 for n in range(3)]) for row in request["scenes"]]
        return {"choices": [{"message": {"content": json.dumps({"scenes": rows})}}]}

    provider = SimpleNamespace(writer={"model": "writer"}, chat=ask)
    plan = flow.prepare_text_prompts("base", tmp_path, "pirate", lambda *_: None, provider, complete_replies=True)
    assert plan["0"]["neutral"] == "Q: What happens at a neighborhood library?\nA:"
    assert len(plan) == len(flow.TOPICS)
    assert all("autocomplete" in brief and task["task"] == prompts.tasks[0] for brief, task in requests)
    provider.chat = lambda *_: pytest.fail("a committed batch must be reused")
    assert flow.prepare_text_prompts("base", tmp_path, "pirate", lambda *_: None, provider, complete_replies=True) == plan
    with pytest.raises(ValueError, match="different vibe or version"):
        write_plan(tmp_path, "pirate", "task", [], target="A Base", complete_replies=True, progress=lambda *_: None)


@pytest.mark.parametrize("budget", (96, 256))
def test_completion_panel_is_reserved_and_judge_is_bound(tmp_path, prompts, budget):
    plan = flow.evaluation_plan("base", budget)
    for name in ("ranking", "rank_reserve", "confirmation", "confirm_reserve"):
        assert plan[name] == list(getattr(prompts, name))
        assert flow.prompt_key(plan[name][0]) in flow.reserved_prompt_keys(budget > 96, prompts)
    host = SimpleNamespace(identity={"model": "base"}, max_tokens=budget)
    binding = flow.teacher_search_binding(host, "pirate", None)
    judge = flow.text_judge("base", tmp_path, "pirate")
    assert binding["judge"]["questions"] == judge.questions
    assert "continuation" in judge.questions["effect"]["instructions"]
    assert "prefix" in judge.questions["broken"]["instructions"]
    assert judge.questions != flow.text_questions("pirate")
    assert flow.evaluation_plan("tiny-aya", budget)["ranking"] == list(flow.FULL_RANK if budget > 96 else flow.RANK)


def test_overlapping_panels_cannot_be_registered(prompts):
    with pytest.raises(ValueError, match="distinct"):
        ContinuationPrompts(**dict(vars(prompts), ranking=prompts.confirmation))


def test_normalized_duplicates_and_empty_prefixes_are_rejected(prompts):
    with pytest.raises(ValueError, match="distinct"):
        ContinuationPrompts(**dict(vars(prompts), ranking=(prompts.confirmation[0].lower() + " ",)))
    with pytest.raises(ValueError, match="nonempty"):
        ContinuationPrompts(**dict(vars(prompts), ranking=("   ",)))


def test_passage_cap_skips_only_the_truncated_continuation(tmp_path, prompts):
    from unittest.mock import Mock

    provider = SimpleNamespace(decide=Mock(return_value={"effect": 1.0, "broken": 0}))
    judge = flow.text_judge("base", tmp_path, "pirate", provider)
    incomplete = dict(text="The captain of", tokens=[1, 2], finish_reason="length")
    prompt = prompts.ranking[0]
    assert judge.measure(prompt, incomplete) is None
    provider.decide.assert_not_called()
    complete = dict(text="Ahoy, matey!", tokens=[3, 4], finish_reason="stop")
    assert judge.measure(prompt, complete)["effect"] == 1.0
    assert json.loads(provider.decide.call_args.args[2].split("\n", 1)[1]) == {
        "prompt": prompt, "answer": complete["text"],
    }
    with pytest.raises(ValueError, match="reached the token limit"):
        flow.text_judge("tiny-aya", tmp_path, "pirate", provider).measure(prompt, incomplete)


def test_frozen_refit_rejects_completion_holdouts(tmp_path, prompts):
    source, target = tmp_path / "source", tmp_path / "target"
    target.mkdir()
    identity = {"model": "base"}
    flow.write_json(source / "teachers.json", {
        "qualified": [{"prompt": prompts.confirm_reserve[0].upper()}], "binding": {"max_tokens": 256},
    })
    (source / "frozen-targets.pt").write_bytes(b"must not deserialize")
    flow.write_json(source / "frozen-source.json", {
        "format": "text-vibe-frozen-v1", "identity": identity, "vibe": "pirate",
        "teachers_sha256": flow.file_digest(source / "teachers.json"),
        "targets_sha256": flow.file_digest(source / "frozen-targets.pt"),
    })
    with pytest.raises(ValueError, match="reserved prompt"):
        flow.load_frozen(source, target, identity, "pirate")


def test_completion_binding_keeps_provider_identity(prompts):
    host = SimpleNamespace(identity={"model": "base"}, max_tokens=256)
    provider = SimpleNamespace(
        endpoint="https://example.invalid/judge",
        config={"judge": {"model": "reader"}},
        judge_id="reader-v2",
    )
    binding = flow.teacher_search_binding(host, "pirate", provider)
    assert binding["judge"]["judge_id"] == "reader-v2"
    assert binding["judge"]["questions"] == flow.text_questions("pirate", completion=True)
