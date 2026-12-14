"""Unit tests for opt-in subtle preservation judging in alpha_tune_jev and alpha_tune.

All HTTP calls are mocked with temporary fake keys in tmp_path — zero live
network calls, zero real API keys, zero GPU usage.
"""

from __future__ import annotations

import base64
from contextlib import contextmanager
from dataclasses import asdict
from io import BytesIO
import json
from pathlib import Path

import pytest

from particle_sliders import alpha_tune, alpha_tune_jev
from particle_sliders.alpha_search import AlphaObservation
from particle_sliders.candidate_failure import FileRecord
from particle_sliders.execution import cli as exec_cli
from particle_sliders.forge_receipt import validate_psf_receipt

FAKE_OPENAI_KEY = "sk-test-subtle-judge-never-leak-424242"


def _png(path: Path, tag: bytes) -> FileRecord:
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + tag)
    return FileRecord.from_path(path)


def _nanogpt_inputs(payload: dict) -> list[bytes]:
    return [
        base64.b64decode(part["image_url"]["url"].partition(",")[2])[8:]
        for part in payload["state"]
        if isinstance(part, dict)
    ]


def _nanogpt_response(payload: dict, *, scores=None, checks=None) -> dict:
    scores = scores or {}
    checks = checks or {}
    images = _nanogpt_inputs(payload)
    answers = {}
    for name, question in payload["questions"].items():
        kind = question["type"]
        default = 0.5 if name.startswith("clear_") else 0.01
        value = scores.get(images[0], 1.5) if kind == "score" else checks.get(name, default)
        answers[name] = {"type": kind, kind: value}
    return {"model": "typesafe/jev-1.14-20261014", "answers": answers}


def _mock_nanogpt(monkeypatch, responder):
    requests = []

    def send(request, *, timeout):
        assert timeout > 0
        payload = json.loads(request.data)
        requests.append(payload)
        return BytesIO(json.dumps(responder(payload)).encode("utf-8"))

    monkeypatch.setenv("NANOGPT_API_KEY", "test-subtle-jev-token")
    monkeypatch.setattr(alpha_tune_jev, "urlopen", send)
    return requests


def _extract_openai_tags(payload: dict) -> list[bytes]:
    tags = []
    content = payload["messages"][1]["content"]
    if isinstance(content, list):
        for part in content:
            if part.get("type") == "image_url":
                b64 = part["image_url"]["url"].partition(",")[2]
                tags.append(base64.b64decode(b64)[8:])
    return tags


def _mock_openai(monkeypatch, scorer):
    openai_judge = pytest.importorskip("particle_sliders_vibe.openai_judge")
    calls = []

    def send(request, *, timeout):
        assert timeout > 0
        payload = json.loads(request.data.decode("utf-8"))
        calls.append(payload)
        answers = scorer(payload)
        body = {
            "id": f"chatcmpl-subtle-{len(calls)}",
            "model": payload["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": json.dumps({"answers": answers})},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 240, "completion_tokens": 30, "total_tokens": 270},
        }
        return BytesIO(json.dumps(body).encode("utf-8"))

    monkeypatch.setattr(openai_judge, "urlopen", send)
    return calls


def _alpha_definition(
    tmp_path: Path,
    *,
    judge: str = "openai",
    subtle_in_def: bool | None = None,
    fixtures: list[dict] | None = None,
):
    checkpoint = tmp_path / "weights.safetensors"
    checkpoint.write_bytes(b"saved raw slider")
    off = _png(tmp_path / "off.png", b"off")
    cases = [
        {"id": split, "split": split, "request": {"seed": idx}, "preserve": f"preserve {split}", "off": asdict(off)}
        for idx, split in enumerate(("search", "reserved"))
    ]
    payload = {
        "schema": alpha_tune.SCHEMA,
        "selection": "raw",
        "ema_decay": None,
        "judge": judge,
        "renderer": "fixture",
        "checkpoint": asdict(FileRecord.from_path(checkpoint)),
        "concept": "warm sunset lighting",
        "profiles": {"constant": [0.5, 1.0]},
        "refinement_rounds": 0,
        "cases": cases,
    }
    if subtle_in_def is not None:
        payload["subtle_preservation"] = subtle_in_def
    if fixtures is not None:
        payload["judge_fixtures"] = fixtures
    source = tmp_path / "slider.json"
    source.write_text(json.dumps(payload), encoding="utf-8")
    return source, payload, off


def test_coarse_default_preserves_exact_backward_compatibility(tmp_path, monkeypatch):
    receipts = tmp_path / "receipts"
    judge = alpha_tune_jev.JevJudge(receipts, "warm sunset lighting")
    assert judge.subtle_preservation is False
    assert judge.judge_id == f"nanogpt:{alpha_tune_jev.JEV_MODEL}"

    off = _png(tmp_path / "off.png", b"off")
    on = _png(tmp_path / "on.png", b"on")
    requests = _mock_nanogpt(
        monkeypatch, lambda payload: _nanogpt_response(payload, scores={b"off": 0.75, b"on": 2.25})
    )

    observed = judge.observe(off, on, preserve="street portrait with cafe sign")
    assessed = judge.assess(off, on, preserve="street portrait with cafe sign")
    assert assessed == observed
    assert observed.observation == AlphaObservation(0.25, 0.75, "pass")
    assert len(requests) == 3
    assert set(requests[2]["questions"]) == {"identity_replaced", "scene_lost"}
    assert not (set(alpha_tune_jev.SUBTLE_CHECK_NAMES) & set(observed.checks))

    # Legacy receipt bindings must NOT include subtle_preservation when disabled.
    for path in receipts.glob("*.json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert "subtle_preservation" not in doc["request"]


def test_subtle_nanogpt_checks_clarifications_thresholds_and_receipt_isolation(tmp_path, monkeypatch):
    receipts = tmp_path / "shared-receipts"
    off = _png(tmp_path / "off.png", b"off")
    on = _png(tmp_path / "on.png", b"on")

    coarse = alpha_tune_jev.JevJudge(receipts, "warm sunset lighting", subtle_preservation=False)
    subtle = alpha_tune_jev.JevJudge(receipts, "warm sunset lighting", subtle_preservation=True)
    assert subtle.judge_id == f"nanogpt:{alpha_tune_jev.JEV_MODEL}+subtle"

    requests = _mock_nanogpt(
        monkeypatch,
        lambda payload: _nanogpt_response(
            payload,
            scores={b"off": 0.3, b"on": 2.4},
            checks={"subtle_identity_drift": 0.12, "sign_text_mutation": 0.04, "background_drift": 0.08},
        ),
    )

    coarse_res = coarse.assess(off, on, preserve="street cafe portrait")
    subtle_res = subtle.assess(off, on, preserve="street cafe portrait")
    assert coarse_res.observation.integrity == "pass"
    assert subtle_res.observation.integrity == "pass"
    # Frame calls for off/on were shared; subtle pair call was distinct and never collided with coarse pair receipt!
    assert len(requests) == 4
    assert set(requests[2]["questions"]) == {"identity_replaced", "scene_lost"}
    assert set(requests[3]["questions"]) == {
        "identity_replaced",
        "scene_lost",
        "subtle_identity_drift",
        "sign_text_mutation",
        "background_drift",
    }
    assert subtle_res.checks["subtle_identity_drift"] == pytest.approx(0.12)
    assert subtle_res.checks["sign_text_mutation"] == pytest.approx(0.04)
    assert subtle_res.checks["background_drift"] == pytest.approx(0.08)

    # Verify subtle pair receipt explicitly binds subtle_preservation=True.
    subtle_receipts = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in receipts.glob("*.json")
        if json.loads(p.read_text(encoding="utf-8"))["request"].get("subtle_preservation") is True
    ]
    assert len(subtle_receipts) == 1
    assert set(subtle_receipts[0]["request"]["questions"]) == set(requests[3]["questions"])


@pytest.mark.parametrize("subtle_check", ["subtle_identity_drift", "sign_text_mutation", "background_drift"])
def test_subtle_drift_veto_thresholds_and_clarification_resolution(tmp_path, monkeypatch, subtle_check):
    off = _png(tmp_path / "off.png", b"off")

    # 1. Subtle drift at 0.72 (>= 0.70 subtle veto, < 0.80 catastrophic threshold) fails immediately!
    on_fail = _png(tmp_path / f"on_fail_{subtle_check}.png", f"fail-{subtle_check}".encode())
    judge_fail = alpha_tune_jev.JevJudge(tmp_path / f"r_fail_{subtle_check}", "soft rain", subtle_preservation=True)
    reqs = _mock_nanogpt(
        monkeypatch,
        lambda payload: _nanogpt_response(payload, checks={subtle_check: 0.72}),
    )
    res_fail = judge_fail.assess(off, on_fail, preserve="downtown shopfront")
    assert res_fail.observation.integrity == "fail"
    assert res_fail.checks[subtle_check] == pytest.approx(0.72)
    assert len(reqs) == 3  # no extra clarification needed once failed

    # 2. Ambiguous subtle drift (0.58) resolves to pass when clarification affirms preservation (0.91).
    on_pass = _png(tmp_path / f"on_pass_{subtle_check}.png", f"pass-{subtle_check}".encode())
    judge_pass = alpha_tune_jev.JevJudge(tmp_path / f"r_pass_{subtle_check}", "soft rain", subtle_preservation=True)
    reqs_pass = _mock_nanogpt(
        monkeypatch,
        lambda payload: _nanogpt_response(
            payload, checks={subtle_check: 0.58, f"clear_{subtle_check}": 0.91}
        ),
    )
    res_pass = judge_pass.assess(off, on_pass, preserve="downtown shopfront")
    assert res_pass.observation.integrity == "pass"
    assert res_pass.checks[subtle_check] == pytest.approx(0.09)
    assert set(reqs_pass[-1]["questions"]) == {f"clear_{subtle_check}"}

    # 3. Ambiguous subtle drift (0.58) resolves to fail when clarification denies preservation (0.12).
    on_c_fail = _png(tmp_path / f"on_cfail_{subtle_check}.png", f"cfail-{subtle_check}".encode())
    judge_cfail = alpha_tune_jev.JevJudge(tmp_path / f"r_cfail_{subtle_check}", "soft rain", subtle_preservation=True)
    _mock_nanogpt(
        monkeypatch,
        lambda payload: _nanogpt_response(
            payload, checks={subtle_check: 0.58, f"clear_{subtle_check}": 0.12}
        ),
    )
    res_cfail = judge_cfail.assess(off, on_c_fail, preserve="downtown shopfront")
    assert res_cfail.observation.integrity == "fail"
    assert res_cfail.checks[subtle_check] == pytest.approx(0.88)

    # 4. Ambiguous subtle drift (0.58) with uncertain clarification (0.50) remains unmeasured.
    on_unm = _png(tmp_path / f"on_unm_{subtle_check}.png", f"unm-{subtle_check}".encode())
    judge_unm = alpha_tune_jev.JevJudge(tmp_path / f"r_unm_{subtle_check}", "soft rain", subtle_preservation=True)
    _mock_nanogpt(
        monkeypatch,
        lambda payload: _nanogpt_response(
            payload, checks={subtle_check: 0.58, f"clear_{subtle_check}": 0.50}
        ),
    )
    res_unm = judge_unm.assess(off, on_unm, preserve="downtown shopfront")
    assert res_unm.observation.integrity == "unmeasured"


def test_openai_provider_subtle_fixture_qualification_and_cohort_isolation(tmp_path, monkeypatch):
    openai_judge = pytest.importorskip("particle_sliders_vibe.openai_judge")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    key_file = tmp_path / "fake-openai.key"
    key_file.write_text(FAKE_OPENAI_KEY + "\n", encoding="utf-8")

    renders = []

    class Renderer:
        interval_widths = (1.0,)
        sampler = {"steps": 1, "model": "fixture-img"}

        def render(self, request, gains, output):
            renders.append((request, gains))
            return _png(output, f"alpha={gains[0]}".encode("ascii"))

    @contextmanager
    def open_renderer(checkpoint, options):
        yield Renderer()

    monkeypatch.setattr(alpha_tune, "_renderer", lambda _: open_renderer)

    def scorer(payload):
        tags = _extract_openai_tags(payload)
        props = payload["response_format"]["json_schema"]["schema"]["properties"]["answers"]["properties"]
        out = {}
        for name in props:
            if name == "concept":
                if tags == [b"off"]:
                    out[name] = 0.3
                elif tags == [b"alpha=1.0"]:
                    out[name] = 2.7
                else:
                    out[name] = 1.8
            elif name == "subtle_identity_drift" and len(tags) == 2 and tags[1] == b"subtle-drift-fx":
                # Subtle identity drift fixture: coarse checks look clean (0.05), subtle check catches it (0.86)!
                out[name] = 0.86
            elif name == "sign_text_mutation" and len(tags) == 2 and tags[1] == b"alpha=1.0":
                # alpha=1.0 mutates signs -> subtle judge vetoes alpha=1.0 and selects alpha=0.5!
                out[name] = 0.82
            else:
                out[name] = 0.05
        return out

    calls = _mock_openai(monkeypatch, scorer)

    # Setup fixtures including one subtle-drift failure fixture that coarse-only misses.
    coarse_dir = tmp_path / "coarse_fails_subtle_fx"
    coarse_dir.mkdir()
    fx_off = _png(coarse_dir / "fx_off.png", b"off")
    fx_clean = _png(coarse_dir / "fx_clean.png", b"clean-fx")
    fx_drift = _png(coarse_dir / "fx_drift.png", b"subtle-drift-fx")
    fixtures = [
        {"id": "clean_pass", "off": asdict(fx_off), "on": asdict(fx_clean), "preserve": "portrait & sign", "expected": "pass"},
        {"id": "subtle_fail", "off": asdict(fx_off), "on": asdict(fx_drift), "preserve": "portrait & sign", "expected": "fail"},
    ]
    coarse_src, _, _ = _alpha_definition(coarse_dir, judge="openai", fixtures=fixtures)

    # Without subtle_preservation, the coarse judge misses subtle-drift-fx -> fails fixture qualification!
    with pytest.raises(ValueError, match="did not qualify"):
        alpha_tune.tune(
            coarse_src,
            judge_provider="openai",
            openai_model="gpt-4.1-mini",
            openai_key_file=key_file,
            budget_usd=2.0,
            subtle_preservation=False,
        )
    assert renders == []

    # With subtle_preservation=True, OpenAIDecisionProvider passes qualification, vetoes alpha=1.0
    # due to sign_text_mutation, selects alpha=0.5, and stamps subtle provenance cleanly!
    subtle_dir = tmp_path / "subtle_ok"
    subtle_dir.mkdir()
    sfx_off = _png(subtle_dir / "fx_off.png", b"off")
    sfx_clean = _png(subtle_dir / "fx_clean.png", b"clean-fx")
    sfx_drift = _png(subtle_dir / "fx_drift.png", b"subtle-drift-fx")
    subtle_fixtures = [
        {"id": "clean_pass", "off": asdict(sfx_off), "on": asdict(sfx_clean), "preserve": "portrait & sign", "expected": "pass"},
        {"id": "subtle_fail", "off": asdict(sfx_off), "on": asdict(sfx_drift), "preserve": "portrait & sign", "expected": "fail"},
    ]
    subtle_src, _, _ = _alpha_definition(subtle_dir, judge="openai", fixtures=subtle_fixtures)
    receipt = alpha_tune.tune(
        subtle_src,
        judge_provider="openai",
        openai_model="gpt-4.1-mini",
        openai_key_file=key_file,
        budget_usd=2.0,
        subtle_preservation=True,
    )
    saved = json.loads(receipt.read_text(encoding="utf-8"))
    assert saved["subtle_preservation"] is True
    assert saved["judge_id"] == "openai:gpt-4.1-mini+subtle"
    assert saved["selected"][0]["alpha"] == 0.5

    # Verify request.json and OpenAI receipts stamp subtle_preservation=True and never leak key!
    req_doc = json.loads((receipt.parent / "request.json").read_text(encoding="utf-8"))
    assert req_doc["subtle_preservation"] is True
    openai_receipts = [
        p for p in (receipt.parent / "openai").glob("*.json") if p.name != "budget-ledger.json"
    ]
    assert openai_receipts
    for path in openai_receipts:
        text = path.read_text(encoding="utf-8")
        assert FAKE_OPENAI_KEY not in text
        rec = json.loads(text)
        assert rec["request"]["subtle_preservation"] is True
        assert rec["judge_id"] == "openai:gpt-4.1-mini+subtle"

    # Verify psf-receipt-v1 validates and binds subtle_preservation + judge_id.
    psf = validate_psf_receipt(json.loads((receipt.parent / "psf-receipt.json").read_text(encoding="utf-8")))
    assert psf["judge_id"] == "openai:gpt-4.1-mini+subtle"
    assert psf["provenance"]["subtle_preservation"] is True
    assert "--subtle-preservation" in psf["command_argv"]

    # Cohort isolation: resuming the subtle run with subtle_preservation=False is REJECTED!
    with pytest.raises(ValueError, match="subtle_preservation"):
        alpha_tune.tune(
            subtle_src,
            judge_provider="openai",
            openai_model="gpt-4.1-mini",
            openai_key_file=key_file,
            subtle_preservation=False,
        )

    # Re-calling with identical subtle_preservation=True reuses committed receipt with zero extra HTTP calls!
    calls_before = len(calls)
    assert (
        alpha_tune.tune(
            subtle_src,
            judge_provider="openai",
            openai_model="gpt-4.1-mini",
            openai_key_file=key_file,
            subtle_preservation=True,
        )
        == receipt
    )
    assert len(calls) == calls_before

    # Direct provider subtle check: OpenAIDecisionProvider(subtle_preservation=True) isolates bindings from False.
    p_coarse = openai_judge.OpenAIDecisionProvider(tmp_path / "iso", model="gpt-4.1-mini", key_path=key_file)
    p_subtle = openai_judge.OpenAIDecisionProvider(
        tmp_path / "iso", model="gpt-4.1-mini", key_path=key_file, subtle_preservation=True
    )
    assert p_coarse.judge_id == "openai:gpt-4.1-mini"
    assert p_subtle.judge_id == "openai:gpt-4.1-mini+subtle"
    assert p_coarse.config != p_subtle.config


def test_alpha_tune_cli_and_execution_cli_wire_subtle_preservation_flag(tmp_path, monkeypatch):
    seen = []

    def fake_tune(path, **kwargs):
        seen.append((Path(path), kwargs))
        return Path(path).with_name("tuning.json")

    monkeypatch.setattr(alpha_tune, "tune", fake_tune)
    argv = [
        str(tmp_path / "slider.json"),
        "--judge-provider",
        "openai",
        "--subtle-preservation",
    ]
    alpha_tune.main(argv)
    assert exec_cli.main(["alpha-tune", *argv]) == 0
    assert len(seen) == 2
    assert all(kw["subtle_preservation"] is True for _, kw in seen)

    seen.clear()
    argv_off = [str(tmp_path / "slider.json"), "--no-subtle-preservation"]
    alpha_tune.main(argv_off)
    assert exec_cli.main(["alpha-tune", *argv_off]) == 0
    assert len(seen) == 2
    assert all(kw["subtle_preservation"] is False for _, kw in seen)
