"""Tests for P0.5 OpenAI alpha-tune integration and P1.4 psf-receipt-v1 emission."""

import ast
from contextlib import contextmanager
from dataclasses import asdict
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

import pytest

from particle_sliders import alpha_tune, alpha_tune_jev, forge_receipt
from particle_sliders.candidate_failure import FileRecord
from particle_sliders.execution import cli as exec_cli
from particle_sliders.execution.local import execute_resolved_request
from particle_sliders.execution.request import resolve_request
from particle_sliders.forge_receipt import (
    REQUIRED_FIELDS,
    SCHEMA as PSF_SCHEMA,
    build_psf_receipt,
    compute_compat_key,
    receipt_from_execution,
    validate_psf_receipt,
    write_psf_receipt,
)

FAKE_SECRET = "sk-test-alpha-never-leak-77777"
CORE_ROOT = Path(__file__).resolve().parents[1]


def _png(path: Path, tag: bytes) -> FileRecord:
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + tag)
    return FileRecord.from_path(path)


def _mock_openai_transport(monkeypatch, scorer):
    openai_judge = pytest.importorskip("particle_sliders_vibe.openai_judge")
    calls = []

    def send(request, *, timeout):
        payload = json.loads(request.data.decode("utf-8"))
        calls.append(payload)
        answers = scorer(payload)
        body = {
            "id": f"chatcmpl-{len(calls)}",
            "model": payload["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": json.dumps({"answers": answers})},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220},
        }
        return BytesIO(json.dumps(body).encode("utf-8"))

    monkeypatch.setattr(openai_judge, "urlopen", send)
    return calls


def _extract_png_tags(payload):
    import base64

    tags = []
    content = payload["messages"][1]["content"]
    if isinstance(content, list):
        for part in content:
            if part.get("type") == "image_url":
                b64 = part["image_url"]["url"].partition(",")[2]
                tags.append(base64.b64decode(b64)[8:])
    return tags


def _alpha_definition(tmp_path, *, include_fixture=True, fixture_expected="pass", judge="openai"):
    checkpoint = tmp_path / "weights.safetensors"
    checkpoint.write_bytes(b"saved raw adapter")
    off = _png(tmp_path / "off.png", b"off")
    cases = [
        {"id": split, "split": split, "request": {"seed": idx}, "preserve": split, "off": asdict(off)}
        for idx, split in enumerate(("search", "reserved"))
    ]
    payload = {
        "schema": alpha_tune.SCHEMA,
        "selection": "raw",
        "ema_decay": None,
        "judge": judge,
        "renderer": "fixture",
        "checkpoint": asdict(FileRecord.from_path(checkpoint)),
        "concept": "ornate regal armor",
        "profiles": {"constant": [0.5, 1.0]},
        "refinement_rounds": 0,
        "cases": cases,
    }
    if include_fixture:
        fx_on = _png(tmp_path / "fx_on.png", b"fixture-on")
        payload["judge_fixtures"] = [
            {
                "id": "fx1",
                "off": asdict(off),
                "on": asdict(fx_on),
                "preserve": "original scene",
                "expected": fixture_expected,
            }
        ]
    source = tmp_path / "slider.json"
    source.write_text(json.dumps(payload))
    return source, payload


def test_jev_judge_with_openai_provider_and_budget_cap(tmp_path, monkeypatch):
    openai_judge = pytest.importorskip("particle_sliders_vibe.openai_judge")
    key_file = tmp_path / "fake.key"
    key_file.write_text(FAKE_SECRET, encoding="utf-8")
    ledger_path = tmp_path / "budget.json"

    def scorer(payload):
        tags = _extract_png_tags(payload)
        props = payload["response_format"]["json_schema"]["schema"]["properties"]["answers"]["properties"]
        out = {}
        for name in props:
            if name == "concept":
                out[name] = 0.75 if tags == [b"off"] else 2.25
            else:
                out[name] = 0.05
        return out

    calls = _mock_openai_transport(monkeypatch, scorer)
    provider = openai_judge.OpenAIDecisionProvider(
        tmp_path / "openai-receipts",
        model="gpt-4.1-mini",
        key_path=key_file,
        budget_ledger=ledger_path,
        budget_usd=1.0,
    )
    judge = alpha_tune_jev.JevJudge(tmp_path / "jev", "ornate regal armor", provider=provider)
    assert judge.judge_id == "openai:gpt-4.1-mini"
    assert judge.judge_provider == "openai"

    off = _png(tmp_path / "off.png", b"off")
    on = _png(tmp_path / "on.png", b"on")
    result = judge.observe(off, on, preserve="original garden")
    assert result.observation.integrity == "pass"
    assert result.observation.off == pytest.approx(0.25)
    assert result.observation.on == pytest.approx(0.75)
    assert len(calls) == 3

    # Verify budget ledger reconciled all 3 calls and zero NanoGPT files were written.
    ledger = json.loads(ledger_path.read_text())
    assert ledger["accounting"]["judge_calls_spent"] == 3
    assert ledger["accounting"]["usd_reserved"] == 0.0
    assert not list((tmp_path / "jev").glob("*.json"))


def test_alpha_tune_openai_fixture_qualification_gate_and_cohort_receipt(tmp_path, monkeypatch):
    openai_judge = pytest.importorskip("particle_sliders_vibe.openai_judge")
    key_file = tmp_path / "fake.key"
    key_file.write_text(FAKE_SECRET, encoding="utf-8")
    ledger_path = tmp_path / "budget.json"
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

    # 1. Fixture failure blocks sweep BEFORE renderer ever opens!
    def failing_scorer(payload):
        props = payload["response_format"]["json_schema"]["schema"]["properties"]["answers"]["properties"]
        return {name: (1.5 if name == "concept" else 0.95) for name in props}

    _mock_openai_transport(monkeypatch, failing_scorer)
    fail_dir = tmp_path / "fail_case"
    fail_dir.mkdir()
    fail_source, _ = _alpha_definition(fail_dir, fixture_expected="pass")
    with pytest.raises(ValueError, match="did not qualify"):
        alpha_tune.tune(
            fail_source,
            judge_provider="openai",
            openai_model="gpt-4.1-mini",
            openai_key_file=key_file,
            budget_ledger=ledger_path,
            budget_usd=2.0,
        )
    assert renders == []

    # 2. Passing fixture executes sweep, stamps judge_id, and emits valid psf-receipt-v1!
    def passing_scorer(payload):
        tags = _extract_png_tags(payload)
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
            else:
                out[name] = 0.05
        return out

    _mock_openai_transport(monkeypatch, passing_scorer)
    ok_dir = tmp_path / "ok_case"
    ok_dir.mkdir()
    ok_source, _ = _alpha_definition(ok_dir, fixture_expected="pass")
    receipt_path = alpha_tune.tune(
        ok_source,
        judge_provider="openai",
        openai_model="gpt-4.1-mini",
        openai_key_file=key_file,
        budget_ledger=ledger_path,
        budget_usd=2.0,
    )
    saved = json.loads(receipt_path.read_text())
    assert saved["judge"] == "openai"
    assert saved["judge_provider"] == "openai"
    assert saved["judge_model"] == "gpt-4.1-mini"
    assert saved["judge_id"] == "openai:gpt-4.1-mini"
    assert saved["selected"][0]["alpha"] == 1.0

    # Resuming with a different judge cohort is rejected!
    with pytest.raises(ValueError, match="judge cohort"):
        alpha_tune.tune(ok_source, judge_provider="nanogpt")
    with pytest.raises(ValueError, match="judge cohort"):
        alpha_tune.tune(ok_source, judge_provider="openai", openai_model="gpt-4o", openai_key_file=key_file)

    # Verify emitted psf-receipt.json validates strictly against psf-receipt-v1!
    psf_path = receipt_path.parent / "psf-receipt.json"
    assert psf_path.is_file()
    psf = validate_psf_receipt(json.loads(psf_path.read_text()))
    assert psf["schema"] == PSF_SCHEMA
    assert psf["judge_id"] == "openai:gpt-4.1-mini"
    assert psf["provenance"]["judge_id"] == "openai:gpt-4.1-mini"
    assert psf["cost"]["judge_calls"] > 0
    assert psf["cost"]["usd_spent"] > 0.0
    assert FAKE_SECRET not in psf_path.read_text()

    # 3. Budget cap enforced cleanly via alpha_tune CLI!
    tight_dir = tmp_path / "tight_case"
    tight_dir.mkdir()
    tight_source, _ = _alpha_definition(tight_dir, fixture_expected="pass")
    with pytest.raises(openai_judge.BudgetExceededError):
        alpha_tune.tune(
            tight_source,
            judge_provider="openai",
            openai_model="gpt-4.1-mini",
            openai_key_file=key_file,
            budget_ledger=tight_dir / "tiny-ledger.json",
            budget_usd=0.00001,
        )


def test_alpha_tune_cli_and_execution_cli_accept_judge_and_budget_flags(tmp_path, monkeypatch):
    seen = []

    def fake_tune(path, **kwargs):
        seen.append((Path(path), kwargs))
        return Path(path).with_name("tuning.json")

    monkeypatch.setattr(alpha_tune, "tune", fake_tune)
    argv = [
        str(tmp_path / "slider.json"),
        "--judge-provider", "openai",
        "--openai-model", "gpt-4.1-mini",
        "--openai-key-file", str(tmp_path / "k"),
        "--budget-ledger", str(tmp_path / "b.json"),
        "--budget-usd", "3.0",
    ]
    alpha_tune.main(argv)
    assert exec_cli.main(["alpha-tune", *argv]) == 0
    assert len(seen) == 2
    for _, kw in seen:
        assert kw["judge_provider"] == "openai"
        assert kw["openai_model"] == "gpt-4.1-mini"
        assert kw["openai_key_file"] == tmp_path / "k"
        assert kw["budget_ledger"] == tmp_path / "b.json"
        assert kw["budget_usd"] == 3.0


def test_forge_receipt_zero_circular_deps_and_schema_validation(tmp_path):
    # Fresh Python process verifies importing forge_receipt does NOT import torch/hypergan/forge.
    src_path = str(CORE_ROOT / "src")
    code = (
        "import sys; "
        "import particle_sliders.forge_receipt as fr; "
        "assert 'torch' not in sys.modules; "
        "assert 'hypergan' not in sys.modules; "
        "assert 'particle_sliders_forge' not in sys.modules; "
        "print(fr.SCHEMA)"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {src_path!r}); {code}"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "psf-receipt-v1"

    # Build, validate, write, and check compat_key judge_id isolation.
    k_openai = compute_compat_key(stage="calibrate", candidate_delta_sha256="c1", judge_id="openai:gpt-4.1-mini")
    k_jev = compute_compat_key(stage="calibrate", candidate_delta_sha256="c1", judge_id="nanogpt:typesafe/jev-1.14")
    assert k_openai != k_jev

    doc = build_psf_receipt(
        attempt_id="att_unit_1",
        track="slider_seat",
        stage="judge",
        evidence_use="discovery",
        study_id="st_unit",
        candidate_id="cand_unit",
        control_id="ctrl_unit",
        judge_id="openai:gpt-4.1-mini",
        artifacts={"adapter_raw": "a" * 64},
        outcome={"exec_status": "completed", "verdict": "PASS", "unmeasured_cases": 0},
        cost={"wall_seconds": 1.25, "usd_spent": 0.02, "judge_calls": 4, "judge_cache_hits": 1},
        command_argv=["slider-forge", "run"],
    )
    assert REQUIRED_FIELDS <= set(doc.keys())
    assert doc["judge_id"] == "openai:gpt-4.1-mini"
    assert doc["provenance"]["judge_id"] == "openai:gpt-4.1-mini"

    out_path = write_psf_receipt(tmp_path / "nested/receipt.json", doc)
    assert validate_psf_receipt(json.loads(out_path.read_text())) == doc
    assert doc["outcome"]["primary_metric"] is None

    # Checkpointed execution status normalizes to schema-valid "preempted" with raw_status preserved.
    ckpt_doc = receipt_from_execution(
        {"resolved": {"profile": {"name": "unit-native", "product": "unit-product"}, "semantic_sha256": "abc123"}},
        {"status": "checkpointed", "completed_steps": 5, "target_steps": 10},
    )
    assert ckpt_doc["outcome"]["exec_status"] == "preempted"
    assert ckpt_doc["outcome"]["diagnostics"]["raw_status"] == "checkpointed"
    assert ckpt_doc["outcome"]["verdict"] == "PASS"

    # Cross-package validation with particle_sliders_forge when present.
    try:
        from particle_sliders_forge.schemas import validate_document
    except ImportError:
        validate_document = None
    if validate_document is not None:
        assert validate_document(doc, expected_schema="psf-receipt-v1") == []
        assert validate_document(ckpt_doc, expected_schema="psf-receipt-v1") == []

    # Missing required field fails validation.
    broken = dict(doc)
    broken.pop("compat_key")
    with pytest.raises(ValueError, match="missing required fields"):
        validate_psf_receipt(broken)

    # Invalid exec_status fails validation.
    bad_status = json.loads(json.dumps(doc))
    bad_status["outcome"]["exec_status"] = "checkpointed"
    with pytest.raises(ValueError, match="exec_status"):
        validate_psf_receipt(bad_status)


def test_execution_local_emits_psf_receipt_v1(tmp_path):
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import argparse, json\n"
        "from pathlib import Path\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--config', required=True)\n"
        "p.add_argument('--output', required=True)\n"
        "p.add_argument('--checkpoint-every', type=int)\n"
        "a = p.parse_args()\n"
        "out = Path(a.output); out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'ckpt.bin').write_bytes(b'full')\n"
        "(out / 'raw.bin').write_bytes(b'raw')\n"
        "(out / 'result.json').write_text(json.dumps({\n"
        "    'status': 'completed', 'completed_steps': 2,\n"
        "    'checkpoint': 'ckpt.bin', 'adapter': 'raw.bin'\n"
        "}))\n"
    )
    profile = {
        "schema": "particle-slider-profile-v1",
        "name": "unit-native",
        "product": "unit-product",
        "config_kind": "native",
        "status": "fixture",
        "command": ["{python}", str(worker)],
        "runtime": {"python": sys.executable, "cwd": str(tmp_path)},
        "capabilities": {},
    }
    req = resolve_request({"steps": 2}, base=tmp_path, profile=profile, output=tmp_path / "out", no_reporting=True)
    res = execute_resolved_request(req)
    assert res["status"] == "completed"
    psf_path = tmp_path / "out" / "psf-receipt.json"
    assert psf_path.is_file()
    psf = validate_psf_receipt(json.loads(psf_path.read_text()))
    assert psf["stage"] == "train"
    assert psf["outcome"]["verdict"] == "PASS"
    assert "checkpoint_full" in psf["artifacts"]
    assert "adapter_raw" in psf["artifacts"]


def test_core_build_allowlist_includes_forge_receipt_and_all_internal_imports_resolve():
    sys.path.insert(0, str(CORE_ROOT))
    import _core_build

    assert "forge_receipt" in _core_build.CORE_MODULES
    src = CORE_ROOT / "src/particle_sliders"
    packaged = {f"{name}.py" for name in _core_build.CORE_MODULES if (src / f"{name}.py").is_file()}
    for sub in ("execution", "parameter_search"):
        for path in (src / sub).glob("*.py"):
            packaged.add(f"{sub}/{path.name}")

    # Verify all new/modified modules only import packaged particle_sliders modules.
    for rel in ("forge_receipt.py", "engine.py", "alpha_tune.py", "alpha_tune_jev.py",
                "execution/local.py", "parameter_search/runner.py", "parameter_search/space.py"):
        tree = ast.parse((src / rel).read_text(), rel)
        pkg_parts = rel[:-3].split("/")[:-1]
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level:
                base = pkg_parts[: len(pkg_parts) - node.level + 1]
                target = base + (node.module.split(".") if node.module else [])
                candidate_py = "/".join(target) + ".py"
                candidate_init = "/".join(target) + "/__init__.py"
                assert candidate_py in packaged or candidate_init in packaged or target == [], (
                    f"{rel}:{node.lineno} imports unpackaged module {target}"
                )
