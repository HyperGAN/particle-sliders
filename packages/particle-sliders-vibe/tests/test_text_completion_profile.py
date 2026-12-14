"""A custom autocomplete layout must survive preparation, retries and scoring."""
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("particle_sliders.routed_mixer")
from particle_sliders_vibe import text_workflow as flow, text_writer
from particle_sliders_vibe.text_backend import CompletionWriter, ContinuationPrompts


def test_profile_prepares_retries_and_reserves_its_own_panel(tmp_path, monkeypatch):
    generic = ContinuationPrompts(("Q: {}?",), ("Q: sky?",), (), ("Q: river?",), ())

    def prepare(row):
        if row["neutral"] == "invalid":
            raise ValueError("Need a title")
        return dict(row, neutral="Name: " + row["neutral"])

    writer = CompletionWriter("formatted-v1", "For $target: write the table.", prepare, 45)
    profile = replace(generic, topics=("aloe", "dahlia"), tasks=("Pick a title for {}",),
                      writer=writer, ranking=("Name: Rose",), confirmation=("Name: Iris",))
    backend = SimpleNamespace(completion=generic, writer_target="Base", writer_model_env="A_WRITER",
                              select_completion=lambda vibe: profile if vibe == "table" else generic)
    monkeypatch.setattr(flow, "text_backend", lambda name: backend)
    monkeypatch.setattr(flow, "writes_text_prompts", lambda name: True)
    monkeypatch.setattr(text_writer.time, "sleep", lambda _: None)
    calls = []

    def ask(body):
        system, data = body["messages"]
        request = json.loads(data["content"])
        calls.append(system["content"])
        assert request["task"] == profile.tasks[0]
        assert [row["topic"] for row in request["scenes"]] == list(profile.topics)
        rows = [dict(id=row["id"], neutral="invalid" if len(calls) == 1 else row["topic"],
                     treatments=[dict(positive="long " * 36 + str(i), explicit=f"explicit {i}")
                                 for i in range(3)]) for row in request["scenes"]]
        return {"choices": [{"message": {"content": json.dumps({"scenes": rows})}}]}

    provider = SimpleNamespace(writer={"model": "writer"}, chat=ask)
    args = "base", tmp_path, "table", lambda *_: None, provider
    plan = flow.prepare_text_prompts(*args)
    assert len(calls) == 2 and calls[0] == "For Base: write the table."
    assert "Need a title" in calls[1]
    assert plan["0"]["neutral"] == "Name: aloe"
    panel = flow.evaluation_plan("base", 256, "table")
    assert panel["ranking"] == ["Name: Rose"] and panel["confirmation"] == ["Name: Iris"]
    assert flow.evaluation_plan("base", 256, "other")["ranking"] == ["Q: sky?"]
    host = SimpleNamespace(identity={"model": "base"}, max_tokens=256)
    assert flow.teacher_search_binding(host, "table", None)["completion_writer"] == "formatted-v1"
    assert "completion_writer" not in flow.teacher_search_binding(host, "ordinary", None)
    provider.chat = lambda *_: pytest.fail("must reuse the committed plan")
    assert flow.prepare_text_prompts(*args) == plan
    folder = tmp_path / "prompt-rewrites"
    receipt = next(p for p in folder.glob("*.json") if p.name != "writer.json")
    data = flow.read_json(receipt)
    assert data["scenes"] == list(plan.values())
    assert data["authored_scenes"][0]["neutral"] == "aloe"
    data["authored_scenes"][0]["neutral"] = "another title"
    flow.write_json(receipt, data)
    with pytest.raises(ValueError, match="differ"):
        flow.prepare_text_prompts(*args)


def test_hidden_example_echo_is_never_sent_to_judge_or_admitted():
    host = SimpleNamespace(encode=lambda *_: None,
                           reply=lambda prompt, cue: dict(text=cue or "plain", tokens=[1]),
                           teacher_rejection=lambda prompt, cue, reply: "copied" if reply["text"] == cue else None)
    seen = []

    def score(prompt, reply):
        seen.append(reply["text"])
        return dict(effect=0.0 if reply["text"] == "plain" else 1.0, broken=0.0)

    row = flow.qualify_scene(host, SimpleNamespace(measure=score), "title",
                             [dict(positive="demo", explicit="stronger")], lambda _: None)
    assert not row["qualified"] and seen == ["plain"]
    assert row["candidates"][0]["reason"] == "copied"
    assert row["candidates"][0]["reply"]["text"] == "demo"
