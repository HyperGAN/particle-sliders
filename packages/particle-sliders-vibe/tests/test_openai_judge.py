"""Hermetic unit tests for OpenAIDecisionProvider and psf-budget-ledger-v1 guard.

All tests mock HTTP transport and use temporary fake keys in tmp_path —
zero real network calls, zero access to real ~/.openai-key, zero API spend.
"""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from particle_sliders_vibe import image_judge, openai_judge
from particle_sliders_vibe.openai_judge import (
    BUDGET_LEDGER_SCHEMA,
    BudgetExceededError,
    BudgetLedger,
    OpenAIDecisionProvider,
    build_response_format,
    resolve_openai_api_key,
)

FAKE_PNG = b"\x89PNG\r\n\x1a\nfake-png-payload"
FAKE_SECRET = "sk-test-never-leak-this-secret-token-99999"


def _sample_questions():
    return {
        "effect": {
            "type": "score",
            "instructions": "Rate the concept intensity.",
            "criteria": ["None", "Weak", "Clear", "Strong"],
        },
        "broken": {
            "type": "noul",
            "instructions": "Is the image corrupted?",
        },
    }


def _openai_chat_response(answers_dict, *, prompt_tokens=120, completion_tokens=20, model="gpt-4.1-mini"):
    return {
        "id": "chatcmpl-test-1",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": json.dumps({"answers": answers_dict}),
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _mock_urlopen(monkeypatch, handler):
    calls = []

    def send(request, *, timeout):
        assert timeout > 0
        assert request.get_method() == "POST"
        payload = json.loads(request.data.decode("utf-8"))
        calls.append({"url": request.full_url, "headers": dict(request.header_items()), "payload": payload})
        body = handler(payload, request)
        return BytesIO(json.dumps(body).encode("utf-8"))

    monkeypatch.setattr(openai_judge, "urlopen", send)
    return calls


def test_key_resolution_precedence_and_non_leakage(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))

    # Missing key raises clean RuntimeError.
    with pytest.raises(RuntimeError, match="OpenAI API key is required"):
        resolve_openai_api_key()

    # ~/.openai-key file resolution (stripped).
    home_key = tmp_path / ".openai-key"
    home_key.write_text(f"  {FAKE_SECRET}-home  \n\n", encoding="utf-8")
    assert resolve_openai_api_key() == f"{FAKE_SECRET}-home"

    # Explicit key_path overrides ~/.openai-key.
    custom_key = tmp_path / "custom.key"
    custom_key.write_text(f"\n{FAKE_SECRET}-file\n", encoding="utf-8")
    assert resolve_openai_api_key(key_path=custom_key) == f"{FAKE_SECRET}-file"

    # OPENAI_API_KEY env var overrides key_path.
    monkeypatch.setenv("OPENAI_API_KEY", f" {FAKE_SECRET}-env ")
    assert resolve_openai_api_key(key_path=custom_key) == f"{FAKE_SECRET}-env"

    # Explicit api_key overrides env var and key_path.
    assert resolve_openai_api_key(f" {FAKE_SECRET}-arg ", key_path=custom_key) == f"{FAKE_SECRET}-arg"


def test_openai_decide_strict_schema_normalization_usage_and_secret_non_leakage(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    key_file = tmp_path / "fake.key"
    key_file.write_text(FAKE_SECRET + "\n", encoding="utf-8")

    questions = _sample_questions()
    calls = _mock_urlopen(
        monkeypatch,
        lambda payload, req: _openai_chat_response({"effect": 3, "broken": 0.15}, prompt_tokens=500, completion_tokens=25),
    )

    provider = OpenAIDecisionProvider(
        tmp_path / "receipts",
        model="gpt-4.1-mini",
        key_path=key_file,
    )
    result = provider.decide("judge", [FAKE_PNG], "Evaluate image_1.", questions)
    assert result == {"effect": 1.0, "broken": 0.15}
    assert len(calls) == 1

    # Verify strict response_format json_schema and image_url payload.
    sent = calls[0]["payload"]
    assert sent["model"] == "gpt-4.1-mini"
    assert sent["temperature"] == 0
    assert sent["response_format"] == build_response_format(questions)
    assert sent["response_format"]["type"] == "json_schema"
    assert sent["response_format"]["json_schema"]["strict"] is True
    user_parts = sent["messages"][1]["content"]
    assert any(part.get("type") == "image_url" and part["image_url"]["url"].startswith("data:image/png;base64,")
               for part in user_parts)

    # Verify receipt recorded usage, usd_spent, judge_id, and ZERO secret material.
    receipt_files = list((tmp_path / "receipts").glob("*.json"))
    assert len(receipt_files) == 1
    assert not list((tmp_path / "receipts").glob("*.pending"))
    raw_text = receipt_files[0].read_text(encoding="utf-8")
    assert FAKE_SECRET not in raw_text
    assert FAKE_SECRET not in repr(provider)
    assert FAKE_SECRET not in json.dumps(provider.config)

    receipt = json.loads(raw_text)
    assert receipt["provider"] == "openai"
    assert receipt["judge_id"] == "openai:gpt-4.1-mini"
    assert receipt["usage"]["prompt_tokens"] == 500
    assert receipt["usage"]["completion_tokens"] == 25
    assert receipt["usage"]["usd_spent"] == pytest.approx((500 * 0.40 + 25 * 1.60) / 1_000_000.0)

    # Second identical call hits cache with zero extra HTTP calls, even after key deletion!
    key_file.unlink()
    cached = provider.decide("judge", [FAKE_PNG], "Evaluate image_1.", questions)
    assert cached == result
    assert len(calls) == 1
    summary = provider.cost_summary()
    assert summary["judge_calls"] == 1
    assert summary["judge_cache_hits"] == 1
    assert summary["judge_id"] == "openai:gpt-4.1-mini"


def test_interrupted_transport_leaves_pending_and_never_double_bills(tmp_path, monkeypatch):
    key_file = tmp_path / "fake.key"
    key_file.write_text(FAKE_SECRET, encoding="utf-8")
    ledger_path = tmp_path / "budget-ledger.json"

    def fail_transport(payload, req):
        raise TimeoutError("connection dropped mid-flight")

    calls = _mock_urlopen(monkeypatch, fail_transport)
    provider = OpenAIDecisionProvider(
        tmp_path / "receipts",
        model="gpt-4.1-mini",
        key_path=key_file,
        budget_ledger=ledger_path,
        budget_usd=1.0,
    )
    first = provider.decide("judge", [FAKE_PNG], "Check image.", _sample_questions())
    assert first is None
    assert len(calls) == 1
    pending_files = list((tmp_path / "receipts").glob("*.pending"))
    assert len(pending_files) == 1
    assert not list((tmp_path / "receipts").glob("*.json"))

    # Reservation stays conservatively active in ledger so cap cannot be breached.
    ledger = json.loads(ledger_path.read_text())
    assert ledger["accounting"]["usd_reserved"] > 0
    assert ledger["reservations"][0]["status"] == "active"

    # Retrying without retry_pending NEVER fires a second HTTP call.
    second = provider.decide("judge", [FAKE_PNG], "Check image.", _sample_questions())
    assert second is None
    assert len(calls) == 1


@pytest.mark.parametrize("bad_answers", [
    {"effect": 4, "broken": 0.1},       # score out of bounds (> 3)
    {"effect": -1, "broken": 0.1},      # negative score
    {"effect": 1, "broken": 1.2},       # noul > 1.0
    {"effect": True, "broken": 0.1},    # boolean rejected
    {"effect": 1},                       # missing key
    {"effect": 1, "broken": 0.1, "extra": 0.0},  # extra key
])
def test_strict_answer_validation_rejects_malformed_responses(tmp_path, monkeypatch, bad_answers):
    key_file = tmp_path / "fake.key"
    key_file.write_text(FAKE_SECRET, encoding="utf-8")
    _mock_urlopen(monkeypatch, lambda p, r: _openai_chat_response(bad_answers))
    provider = OpenAIDecisionProvider(tmp_path / "receipts", key_path=key_file)
    assert provider.decide("judge", [FAKE_PNG], "Check.", _sample_questions()) is None
    receipt_file, = (tmp_path / "receipts").glob("*.json")
    assert json.loads(receipt_file.read_text())["status"] == "invalid_result"


def test_budget_ledger_pre_invocation_caps_and_reconciliation(tmp_path, monkeypatch):
    key_file = tmp_path / "fake.key"
    key_file.write_text(FAKE_SECRET, encoding="utf-8")
    ledger_path = tmp_path / "ledger.json"

    calls = _mock_urlopen(
        monkeypatch,
        lambda p, r: _openai_chat_response({"effect": 2, "broken": 0.0}, prompt_tokens=100, completion_tokens=10),
    )

    # Hard USD cap of $0.0001 is below conservative estimate -> refused BEFORE HTTP call!
    tight_provider = OpenAIDecisionProvider(
        tmp_path / "tight",
        model="gpt-4.1-mini",
        key_path=key_file,
        budget_ledger=ledger_path,
        budget_usd=0.0001,
    )
    with pytest.raises(BudgetExceededError, match="USD cap exceeded"):
        tight_provider.decide("judge", [FAKE_PNG], "Check.", _sample_questions())
    assert len(calls) == 0

    # Max judge calls cap of 1 allows first call and blocks second BEFORE HTTP!
    call_capped_path = tmp_path / "call-capped-ledger.json"
    ledger = BudgetLedger(call_capped_path, usd_limit=5.0, max_judge_calls=1, scope="test:calls")
    provider = OpenAIDecisionProvider(
        tmp_path / "capped",
        model="gpt-4.1-mini",
        key_path=key_file,
        budget_ledger=ledger,
    )
    ok = provider.decide("judge", [FAKE_PNG], "Scene A", _sample_questions())
    assert ok == {"effect": pytest.approx(2 / 3), "broken": 0.0}
    assert len(calls) == 1

    saved_ledger = ledger.read()
    assert saved_ledger["schema"] == BUDGET_LEDGER_SCHEMA
    assert set(saved_ledger.keys()) == {"schema", "scope", "caps", "accounting", "reservations"}
    assert saved_ledger["accounting"]["judge_calls_spent"] == 1
    assert saved_ledger["accounting"]["judge_calls_reserved"] == 0
    assert saved_ledger["accounting"]["usd_reserved"] == 0.0
    assert saved_ledger["accounting"]["usd_spent"] > 0.0
    assert saved_ledger["reservations"][0]["status"] == "reconciled"

    with pytest.raises(BudgetExceededError, match="call cap exceeded"):
        provider.decide("judge", [FAKE_PNG], "Scene B", _sample_questions())
    assert len(calls) == 1


def test_http_error_releases_budget_reservation(tmp_path, monkeypatch):
    key_file = tmp_path / "fake.key"
    key_file.write_text(FAKE_SECRET, encoding="utf-8")
    ledger_path = tmp_path / "ledger.json"

    def fail_http(payload, req):
        raise HTTPError(req.full_url, 429, "rate limit", {}, BytesIO())

    _mock_urlopen(monkeypatch, fail_http)
    provider = OpenAIDecisionProvider(
        tmp_path / "receipts",
        key_path=key_file,
        budget_ledger=ledger_path,
        budget_usd=2.0,
    )
    assert provider.decide("judge", [FAKE_PNG], "Check.", _sample_questions()) is None
    doc = json.loads(ledger_path.read_text())
    assert doc["accounting"]["usd_reserved"] == 0.0
    assert doc["accounting"]["usd_spent"] == 0.0
    assert doc["reservations"][0]["status"] == "released"


def test_cohort_isolation_across_models_and_vibe_reader_and_text_binding(tmp_path, monkeypatch):
    key_file = tmp_path / "fake.key"
    key_file.write_text(FAKE_SECRET, encoding="utf-8")
    calls = _mock_urlopen(
        monkeypatch,
        lambda p, r: _openai_chat_response(
            {"effect": 3 if p["model"] == "gpt-4.1-mini" else 1, "broken": 0.0},
            model=p["model"],
        ),
    )

    p_mini = OpenAIDecisionProvider(tmp_path / "shared-receipts", model="gpt-4.1-mini", key_path=key_file)
    p_4o = OpenAIDecisionProvider(tmp_path / "shared-receipts", model="gpt-4o", key_path=key_file)
    assert p_mini.judge_id == "openai:gpt-4.1-mini"
    assert p_4o.judge_id == "openai:gpt-4o"
    assert p_mini.config != p_4o.config

    # Same directory, same prompt/image -> distinct bindings, zero cache collision!
    assert p_mini.decide("judge", [FAKE_PNG], "Same state", _sample_questions())["effect"] == 1.0
    assert p_4o.decide("judge", [FAKE_PNG], "Same state", _sample_questions())["effect"] == pytest.approx(1 / 3)
    assert len(calls) == 2

    # Integrates directly with image_judge.Reader!
    reader = image_judge.Reader(tmp_path / "vibe-root", "foggy", provider=p_mini)
    assert reader.decide([FAKE_PNG], image_judge.JEV, "Same state", _sample_questions())["effect"] == 1.0
    assert len(calls) == 2  # Reused p_mini's durable receipt!

    # Integrates cleanly with text_workflow.teacher_search_binding() (if core/torch available)!
    from particle_sliders_vibe import text_workflow

    host = SimpleNamespace(identity={"model": "tiny-aya", "revision": "r1"}, max_tokens=256)
    binding_mini = text_workflow.teacher_search_binding(host, "warm", p_mini)
    binding_4o = text_workflow.teacher_search_binding(host, "warm", p_4o)
    binding_jev = text_workflow.teacher_search_binding(host, "warm", None)
    assert binding_mini["judge"]["judge_id"] == "openai:gpt-4.1-mini"
    assert binding_4o["judge"]["judge_id"] == "openai:gpt-4o"
    assert binding_mini != binding_4o != binding_jev


def test_concurrent_calls_deduplicate_via_flock(tmp_path, monkeypatch):
    key_file = tmp_path / "fake.key"
    key_file.write_text(FAKE_SECRET, encoding="utf-8")
    calls = _mock_urlopen(monkeypatch, lambda p, r: _openai_chat_response({"effect": 2, "broken": 0.0}))
    provider = OpenAIDecisionProvider(tmp_path / "receipts", key_path=key_file)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(lambda _: provider.decide("judge", [FAKE_PNG], "Concurrent", _sample_questions()), range(4))
        )
    assert len(calls) == 1
    assert all(r == results[0] for r in results)


def test_vibe_text_and_image_cli_wire_openai_judge_provider(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from particle_sliders_vibe import image_cli, text_cli, text_device, text_distill, text_workflow

    key_file = tmp_path / "fake.key"
    key_file.write_text(FAKE_SECRET, encoding="utf-8")
    ledger_file = tmp_path / "budget.json"

    # text_cli builds OpenAIDecisionProvider when --judge-provider openai is passed.
    captured = {}
    monkeypatch.setattr(text_device, "text_host", lambda *a, **kw: nullcontext(object()))
    monkeypatch.setattr(
        text_workflow,
        "train_vibe",
        lambda host, vibe, out, **kw: (captured.update(kw) or (out / "slider.safetensors", {})),
    )
    monkeypatch.setattr(
        text_distill,
        "distill_text_vibe",
        lambda host, out, **kw: (out / "distilled.safetensors", None, {}),
    )
    text_cli.main(
        [
            "--snapshot", str(tmp_path / "snap"),
            "--vibe", "warm",
            "--out", str(tmp_path / "text-run"),
            "--judge-provider", "openai",
            "--openai-model", "gpt-4.1-mini",
            "--openai-key-file", str(key_file),
            "--budget-ledger", str(ledger_file),
            "--budget-usd", "2.50",
        ],
        model="tiny-aya",
    )
    prov = captured["provider"]
    assert isinstance(prov, OpenAIDecisionProvider)
    assert prov.judge_id == "openai:gpt-4.1-mini"
    assert prov.key_path == key_file
    assert prov.ledger is not None
    assert prov.ledger.read()["caps"]["usd_limit"] == 2.5

    # image_cli builds OpenAIDecisionProvider when --judge-provider openai is passed.
    import particle_sliders_vibe.image_run as image_run
    import particle_sliders_vibe.image_workflow as image_workflow

    img_captured = {}

    class FakeImageRun:
        def __init__(self, root, host, vibe, provider=None, *, review_teachers=None,
                     finish_review_early=False):
            assert not finish_review_early
            self.root = root
            self.identity = {}
            img_captured["review_teachers"] = review_teachers
            img_captured["provider"] = provider

    monkeypatch.setattr(image_run, "ImageRun", FakeImageRun)
    monkeypatch.setattr(
        image_workflow,
        "finish",
        lambda run, measure=False: {"slider": {"path": str(run.root / "s.safetensors")}, "alpha": 1.0},
    )
    fake_host = SimpleNamespace(runtime=SimpleNamespace(mixer=SimpleNamespace(close=lambda: None)))
    image_cli.entry(
        [
            "--vibe", "neon rain",
            "--output", str(tmp_path / "img-run"),
            "--judge-provider", "openai",
            "--openai-model", "gpt-4o-mini",
            "--openai-key-file", str(key_file),
            "--budget-usd", "1.25",
        ],
        product="test-img",
        env_model="TEST_MODEL",
        default_model=str(tmp_path / "m"),
        host_factory=lambda _: fake_host,
    )
    img_prov = img_captured["provider"]
    assert img_captured["review_teachers"] is None
    assert isinstance(img_prov, OpenAIDecisionProvider)
    assert img_prov.judge_id == "openai:gpt-4o-mini"
    assert img_prov.ledger is not None
    assert img_prov.ledger.read()["caps"]["usd_limit"] == 1.25


def test_decisions_api_gpt6_luna_continuous_probabilities_choice_and_cohort_isolation(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    key_file = tmp_path / "fake.key"
    key_file.write_text(FAKE_SECRET + "\n", encoding="utf-8")

    questions = {
        "effect": {
            "type": "score",
            "instructions": "Rate the concept intensity.",
            "criteria": ["None", "Weak", "Clear", "Strong"],
        },
        "broken": {
            "type": "noul",
            "instructions": "Is the image corrupted?",
        },
        "preference": {
            "type": "choice",
            "instructions": "Which edit is better?",
            "choices": [
                {"value": "image_2", "description": "Image 2 better"},
                {"value": "tie", "description": "Tie"},
                {"value": "image_3", "description": "Image 3 better"},
            ],
        },
    }

    def decisions_handler(payload, req):
        assert req.full_url == openai_judge.DEFAULT_DECISIONS_ENDPOINT
        assert payload["model"] == "gpt-6-luna"
        assert isinstance(payload["input"], list)
        parts = payload["input"][0]["content"]
        assert any(p.get("type") == "input_image" and p["image_url"].startswith("data:image/png;base64,") for p in parts)
        q_by_name = {q["name"]: q for q in payload["questions"]}
        assert q_by_name["effect"]["type"] == "score"
        assert len(q_by_name["effect"]["levels"]) == 4
        assert q_by_name["broken"]["type"] == "predicate"
        assert q_by_name["preference"]["type"] == "choice"
        assert [c["value"] for c in q_by_name["preference"]["choices"]] == ["image_2", "tie", "image_3"]
        return {
            "model": "gpt-6-luna",
            "answers": [
                {
                    "type": "score",
                    "name": "effect",
                    "score": 2.8,
                    "probabilities": [
                        {"value": 0, "label": "level_0", "probability": 0.0},
                        {"value": 1, "label": "level_1", "probability": 0.0},
                        {"value": 2, "label": "level_2", "probability": 0.2},
                        {"value": 3, "label": "level_3", "probability": 0.8},
                    ],
                    "confidence": 0.8,
                },
                {"type": "predicate", "name": "broken", "probability": 0.07},
                {
                    "type": "choice",
                    "name": "preference",
                    "choice": "image_3",
                    "probabilities": [
                        {"value": "image_2", "probability": 0.1},
                        {"value": "tie", "probability": 0.2},
                        {"value": "image_3", "probability": 0.7},
                    ],
                    "confidence": 0.7,
                },
            ],
            "usage": {"input_tokens": 1200, "output_tokens": 0, "total_tokens": 1200},
        }

    calls = _mock_urlopen(monkeypatch, decisions_handler)
    ledger_path = tmp_path / "ledger.json"
    prov = OpenAIDecisionProvider(
        tmp_path / "shared-receipts",
        model="gpt-6-luna",
        key_path=key_file,
        budget_ledger=ledger_path,
        budget_usd=5.0,
    )
    assert prov.api_mode == "decisions"
    assert prov.endpoint == "https://api.openai.com/v1/decisions"
    assert prov.judge_id == "openai-decisions:gpt-6-luna"
    assert prov.pricing == (0.10, 0.0)

    res = prov.decide("judge", [FAKE_PNG, FAKE_PNG], "Compare image_1 and image_2.", questions)
    assert res is not None
    # Continuous probability-weighted expectation: (2*0.2 + 3*0.8)/3 = 2.8/3, NOT rounded integer!
    assert res["effect"] == pytest.approx(2.8 / 3.0)
    assert res["broken"] == pytest.approx(0.07)
    # Choice expectation: 0.0*0.1 + 0.5*0.2 + 1.0*0.7 = 0.80
    assert res["preference"] == pytest.approx(0.80)
    assert len(calls) == 1

    summary = prov.cost_summary()
    assert summary["prompt_tokens"] == 1200
    assert summary["completion_tokens"] == 0
    assert summary["usd_spent"] == pytest.approx(1200 * 0.10 / 1_000_000.0)
    assert summary["judge_id"] == "openai-decisions:gpt-6-luna"

    # Second identical call replays from durable SHA-256 receipt with zero HTTP calls
    res2 = prov.decide("judge", [FAKE_PNG, FAKE_PNG], "Compare image_1 and image_2.", questions)
    assert res2 == res
    assert len(calls) == 1

    # chat() pass-through explicitly rejects decisions mode
    with pytest.raises(ValueError, match="chat_completions"):
        prov.chat({"messages": [{"role": "user", "content": "hi"}]})

    # Cohort isolation vs chat/completions gpt-4.1-mini sharing the exact same receipts dir
    def chat_handler(payload, req):
        assert req.full_url == openai_judge.DEFAULT_OPENAI_ENDPOINT
        return _openai_chat_response({"effect": 1, "broken": 0.5, "preference": 1})

    chat_calls = _mock_urlopen(monkeypatch, chat_handler)
    chat_prov = OpenAIDecisionProvider(tmp_path / "shared-receipts", model="gpt-4.1-mini", key_path=key_file)
    assert chat_prov.api_mode == "chat_completions"
    assert chat_prov.judge_id == "openai:gpt-4.1-mini"
    chat_res = chat_prov.decide("judge", [FAKE_PNG, FAKE_PNG], "Compare image_1 and image_2.", questions)
    assert chat_res == {"effect": pytest.approx(1 / 3), "broken": 0.5, "preference": 0.5}
    assert len(chat_calls) == 1

    # Malformed Decisions response (probabilities don't sum to 1) -> invalid_result & None
    _mock_urlopen(
        monkeypatch,
        lambda p, r: {
            "model": "gpt-6-luna",
            "answers": [
                {
                    "type": "score",
                    "name": "effect",
                    "score": 2.0,
                    "probabilities": [{"value": 0, "probability": 0.1}, {"value": 1, "probability": 0.1}],
                },
                {"type": "predicate", "name": "broken", "probability": 0.0},
            ],
            "usage": {"input_tokens": 500, "output_tokens": 0},
        },
    )
    bad_res = prov.decide("judge", [FAKE_PNG], "Malformed check.", _sample_questions())
    assert bad_res is None
