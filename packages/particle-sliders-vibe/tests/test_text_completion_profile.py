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
    assert not flow.has_unmeasured_reply(row, host)


def test_caps_and_hidden_explicit_copies_are_final_but_judge_failures_are_retryable():
    seen = []

    def reject(prompt, cue, reply):
        seen.append((prompt, cue))
        return "copy" if cue == reply["text"] else None

    host = SimpleNamespace(skip_capped_candidates=True, teacher_rejection=reject)
    capped = dict(text="partial", tokens=[1], finish_reason="length")
    assert flow.measured_reply(host, None, "title", "demo", saved_reply=capped) == (
        capped, None, flow.REPLY_LIMIT_ERROR
    )
    assert not seen
    candidate = dict(cue="demo", reply=dict(text="good"), score=dict(effect=.9),
                     explicit="stronger", explicit_reply=dict(text="stronger"), explicit_score=None)
    row = dict(prompt="title", candidates=[dict(cue="demo", score=None, reply=capped), candidate])
    assert not flow.has_unmeasured_reply(row, host)
    assert seen == [("title", "stronger")]
    candidate["explicit_reply"] = dict(text="original")
    assert flow.has_unmeasured_reply(row, host)


def test_opt_in_long_reply_limit_is_backend_specific(monkeypatch):
    from particle_sliders_vibe import text_backend
    from particle_sliders_vibe.text_replies import training_reply_limit, TRAINING_REPLY_TOKENS

    plugin = SimpleNamespace(reply_tokens=16384)
    monkeypatch.setattr(text_backend, "text_backend", lambda name: plugin if name == "long" else None)
    assert training_reply_limit("ordinary") == TRAINING_REPLY_TOKENS
    assert training_reply_limit("long") == 16384
    plugin.reply_tokens = -1
    with pytest.raises(ValueError, match="budget"):
        training_reply_limit("long")


def test_long_example_batches_are_saved_separately_and_reused(tmp_path):
    anchors = [dict(id=str(i), topic=f"topic {i}") for i in range(3)]
    with pytest.raises(ValueError):
        CompletionWriter("empty", "For $target", lambda row: row, batch_size=0)
    with pytest.raises(ValueError):
        CompletionWriter("empty", "For $target", lambda row: row, example_chars=0)
    author = CompletionWriter("full-v1", "For $target", lambda row: row,
                              example_words=1200, batch_size=1, example_chars=8192)
    calls = []

    def ask(writer, inputs):
        (anchor,) = inputs["scenes"]
        calls.append(anchor["id"])
        pairs = [dict(positive=f"{n} " + "word " * 700, explicit=f"variant {n}") for n in range(3)]
        batch = {"scenes": [dict(id=anchor["id"], neutral=anchor["topic"], treatments=pairs)]}
        with pytest.raises(ValueError, match="Invalid positive"):
            text_writer.validate(batch, [anchor], example_words=1200)
        return "writer", batch

    def write():
        return text_writer.write_plan(tmp_path, "style", "task", anchors, progress=lambda *_: None,
                                      completion=True, completion_writer=author, ask=ask)

    assert write() == write()
    assert calls == ["0", "1", "2"]


def test_resume_completion_reuses_unvisited_examples_and_keeps_the_source(tmp_path, monkeypatch):
    writer = CompletionWriter("formatted-v2", "Make examples for $target", lambda r: dict(
        r, neutral="Title: " + r["neutral"]), batch_size=1)
    prompts = ContinuationPrompts(("Name {}",), ("Title: rank",), (), ("Title: test",), (),
                                  topics=("rose", "lily", "elm"), writer=writer)
    backend = SimpleNamespace(completion=prompts, writer_target="Base", writer_model_env="EXAMPLE_MODEL",
                              select_completion=None)
    monkeypatch.setattr(flow, "text_backend", lambda _: backend)
    monkeypatch.setattr(flow, "writes_text_prompts", lambda _: True)
    monkeypatch.setattr(flow, "TEACHER_TARGET", 3)
    calls = []

    def ask(body):
        inputs = json.loads(body["messages"][1]["content"])
        (anchor,) = inputs["scenes"]
        calls.append(anchor["id"])
        scene = dict(id=anchor["id"], neutral=anchor["topic"],
                     treatments=[dict(positive=f"cue {i}", explicit=f"strong {i}") for i in range(3)])
        return {"choices": [{"message": {"content": json.dumps({"scenes": [scene]})}}]}

    replies = []

    def reply(prompt, cue):
        replies.append(prompt)
        return {"text": cue or "plain", "tokens": [len(cue)]}

    def interrupt(stage, step, total, message):
        if stage == "teachers" and step == 1:
            raise RuntimeError("pause")

    provider = SimpleNamespace(writer={"model": "our-writer"}, chat=ask,
                               endpoint="local", config={"judge": {"model": "local"}})
    host = SimpleNamespace(identity={"model": "base"}, max_tokens=16384, reply=reply, encode=lambda *_: None)
    judge = SimpleNamespace(measure=lambda p, r: dict(effect=float(r["text"] != "plain"), broken=0))
    source, dest = tmp_path / "initial", tmp_path / "continued"
    plan = flow.prepare_text_prompts("base", source, "song", lambda *_: None, provider, complete_replies=True)
    with pytest.raises(RuntimeError, match="pause"):
        flow.qualify(host, judge, source, "song", interrupt, first_plan=plan, provider=provider)
    assert calls == ["0", "1", "2"] and set(replies) == {"Title: rose"}
    replies.clear()
    provider.chat = lambda _: pytest.fail("do not buy another writer round")
    original = {p.relative_to(source): p.read_bytes() for p in source.rglob("*.json")}
    monkeypatch.setattr(flow, "text_judge", lambda *_: judge)
    collected = []

    def freeze(host, pairs):
        collected.extend(pairs)
        raise RuntimeError("stop before fitting")

    monkeypatch.setattr(flow, "freeze_rows", freeze)
    with pytest.raises(RuntimeError, match="stop before fitting"):
        flow.train_vibe(host, "song", dest, progress=lambda *_: None, provider=provider,
                        steps=1, teacher_source=source, require_teacher_binding=True)
    assert set(replies) == {"Title: lily", "Title: elm"}
    assert [r["prompt"] for r in collected] == [row["neutral"] for row in plan.values()]
    assert [r["round"] for r in flow.read_json(dest / "teachers.json")["attempts"]] == [1, 1, 1]
    for path, content in original.items():
        assert (source / path).read_bytes() == content
        if path.name != "teachers.json":
            assert (dest / path).read_bytes() == content
    last = next(p for p in (source / "prompt-rewrites").glob("*.json")
                if p.name != "writer.json" and flow.read_json(p)["scenes"][0]["id"] == "2")
    data = flow.read_json(last)
    data["authored_scenes"][0]["neutral"] = "edited"
    flow.write_json(last, data)
    with pytest.raises(ValueError, match="differ"):
        flow.train_vibe(host, "song", tmp_path / "mismatch", progress=lambda *_: None,
                        provider=provider, steps=1, teacher_source=source, require_teacher_binding=True)
    last.unlink()
    assert flow.authored_round(tmp_path / "missing", "song", prompts.tasks[0], range(3),
                               lambda *_: None, provider, backend=backend, complete_replies=True,
                               reuse_from=source) is None
    assert not list((tmp_path / "missing" / "prompt-rewrites").glob("?" * 64 + ".json"))
