"""Tests for schemas.py (all 18 v1 schemas) and boundary.py (ownership + AST/JSON scanner)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from particle_sliders_forge.boundary import (
    BOUNDARY_REGISTRY,
    BoundaryViolationError,
    FieldOwner,
    check_boundary_ast,
    check_steering_guard,
    ownership_receipt,
    technique_signature,
    validate_boundary_registry,
)
from particle_sliders_forge.schemas import (
    ARTIFACT_SCHEMAS,
    KNOWN_SCHEMAS,
    SchemaValidationError,
    canonical_json,
    format_sha256,
    load_json_strict,
    parse_sha256_ref,
    require_valid_document,
    sha256_canonical,
    validate_document,
)

from conftest import REPO_ROOT, make_minimal_receipt


def test_all_18_schemas_registered_and_valid() -> None:
    assert len(KNOWN_SCHEMAS) == 18
    assert len(ARTIFACT_SCHEMAS) == 7

    sha = format_sha256(sha256_canonical({"x": 1}))
    frec = {"path": "blob.bin", "bytes": 42, "sha256": parse_sha256_ref(sha)}

    artifact_samples = [
        {"schema": "psf-teacher-pool-v1", "artifact_id": "a1", "stage": "collect", "compat_key": sha, "file": frec, "request_scope_id": "req1", "admitted_count": 16},
        {"schema": "psf-teacher-cache-v1", "artifact_id": "a2", "stage": "freeze", "compat_key": sha, "file": frec, "teacher_count": 16, "response_domain": "continuous_field"},
        {"schema": "psf-checkpoint-full-v1", "artifact_id": "a3", "stage": "train", "compat_key": sha, "file": frec, "completed_updates": 448, "rng_streams": ["train", "noise"]},
        {"schema": "psf-adapter-raw-v1", "artifact_id": "a4", "stage": "train", "compat_key": sha, "file": frec, "ema_decay": None, "formulation_stamp": "particle-joint2-r16-v1"},
        {"schema": "psf-inference-profile-v1", "artifact_id": "a5", "stage": "calibrate", "compat_key": sha, "file": frec, "alpha": 1.25, "schedule_profile": "constant"},
        {"schema": "psf-render-bundle-v1", "artifact_id": "a6", "stage": "render", "compat_key": sha, "file": frec, "split_id": "reserved", "shared_off_sha256": sha},
        {"schema": "psf-judge-cache-v1", "artifact_id": "a7", "stage": "judge", "compat_key": sha, "file": frec, "judge_id": "openai:gpt-4.1-mini", "rubric_sha256": sha, "tier": "J1_micro_vlm"},
    ]
    for sample in artifact_samples:
        require_valid_document(sample)

    # AdapterRaw rejects non-None ema_decay
    bad_raw = dict(artifact_samples[3], ema_decay=0.995)
    assert validate_document(bad_raw)

    # Candidate schema
    cand = {
        "schema": "psf-candidate-v1",
        "candidate_id": "cand_bg_060",
        "track": "slider_seat",
        "seat": "targets",
        "base_stamp_id": "particle-joint2-r16-v1",
        "overrides": {"targets.bg_floor": 0.60},
        "code_ref": {"repo": "HyperGAN/particle-sliders", "commit": "37a83312", "path": "research/toys/A1/test_fg_matte_floor_capacity.py", "sha256": sha},
        "theory_ids": ["th_foreground_matte_capacity_tradeoff"],
        "capability_ids": ["cap_foreground_target_recovery"],
    }
    require_valid_document(cand, expected_schema="psf-candidate-v1")

    # Publication schema (live + dry_run)
    pub = {
        "schema": "psf-publication-v1",
        "dataset_repo": "HyperGAN/particle-sliders-forge-evidence",
        "space_repo": "HyperGAN/particle-sliders-leaderboard",
        "hf_revision": "a" * 40,
        "published_at": "2026-12-12T16:00:00Z",
        "core_sha": "5af31ea0",
        "files": {"data/leaderboard.json": {"sha256": parse_sha256_ref(sha), "bytes": 128}},
    }
    require_valid_document(pub, expected_schema="psf-publication-v1")
    pub_dry = dict(pub, hf_revision=None, dry_run=True)
    require_valid_document(pub_dry, expected_schema="psf-publication-v1")
    # Non-dry-run without 40-char revision fails closed
    assert validate_document(dict(pub, hf_revision=None, dry_run=False), expected_schema="psf-publication-v1")
    assert validate_document(dict(pub, hf_revision="short"), expected_schema="psf-publication-v1")


def test_canonical_json_and_strict_loader_reject_nonfinite(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})
    bad_file = tmp_path / "bad.json"
    bad_file.write_text('{"x": Infinity}\n', encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        load_json_strict(bad_file)


def test_receipt_accepts_optional_top_level_and_provenance_judge_id() -> None:
    rec = make_minimal_receipt(judge_id="openai:gpt-4.1-mini")
    rec["judge_id"] = "openai:gpt-4.1-mini"
    require_valid_document(rec, expected_schema="psf-receipt-v1")
    # Bare 64-hex digest is also accepted for interoperability with core_boundary_judge
    rec["compat_key"] = parse_sha256_ref(rec["compat_key"])
    require_valid_document(rec, expected_schema="psf-receipt-v1")

    # Null primary_metric (e.g. failed/no-metric receipts from core forge_receipt) is valid;
    # non-object non-null primary_metric and non-canonical exec_status are rejected.
    null_pm = json.loads(json.dumps(rec))
    null_pm["outcome"]["primary_metric"] = None
    null_pm["outcome"]["exec_status"] = "preempted"
    require_valid_document(null_pm, expected_schema="psf-receipt-v1")

    bad_pm = json.loads(json.dumps(rec))
    bad_pm["outcome"]["primary_metric"] = "not-an-object"
    assert any("primary_metric" in err for err in validate_document(bad_pm, expected_schema="psf-receipt-v1"))

    bad_exec = json.loads(json.dumps(rec))
    bad_exec["outcome"]["exec_status"] = "checkpointed"
    assert any("exec_status" in err for err in validate_document(bad_exec, expected_schema="psf-receipt-v1"))


def test_boundary_registry_finalized_ratifications() -> None:
    counts = validate_boundary_registry()
    assert counts["upstream_locked"] > 0 and counts["core_architecture"] > 0
    assert BOUNDARY_REGISTRY["critic.form"] == (FieldOwner.CORE_ARCHITECTURE, "core_critic")
    assert BOUNDARY_REGISTRY["critic.pooling"] == (FieldOwner.CORE_ARCHITECTURE, "core_critic")
    assert BOUNDARY_REGISTRY["critic.spectral_norm"] == (FieldOwner.CORE_ARCHITECTURE, "core_critic")
    assert BOUNDARY_REGISTRY["particlegan.regularizer.l2_alpha"] == (FieldOwner.UPSTREAM_LOCKED, "upstream")
    assert BOUNDARY_REGISTRY["particlegan.ema_decay"] == (FieldOwner.UPSTREAM_LOCKED, "upstream")

    # Adding an undeclared knob to any config surface fails closed immediately
    with pytest.raises(BoundaryViolationError, match="undeclared fields"):
        validate_boundary_registry({"NewSurface": ["mystery.unregistered_knob"]})


def test_ownership_receipt_track_and_steering_guards() -> None:
    # Core architecture track permits critic topology changes
    rec = ownership_receipt({"critic.form": "joint-memvis", "critic.pooling": "mean"}, track="core_architecture")
    assert rec["owners_touched"] == ["core_architecture"]
    assert rec["evidence_use"] == "discovery"

    # Slider seat track blocks critic topology changes
    with pytest.raises(BoundaryViolationError, match="CORE_ARCHITECTURE"):
        ownership_receipt({"critic.form": "joint-memvis"}, track="slider_seat")

    # Strict mode blocks UPSTREAM_LOCKED regularizer and non-None ema_decay
    with pytest.raises(BoundaryViolationError, match="UPSTREAM_LOCKED"):
        ownership_receipt({"regularizer.l2_alpha": 0.0}, track="core_architecture")
    with pytest.raises(BoundaryViolationError, match="ema_decay"):
        ownership_receipt({"ema_decay": 0.995}, track="slider_seat")

    # Upstream settlement mode unlocks UPSTREAM_LOCKED and tags evidence_use
    up = ownership_receipt(
        {"particlegan.version": "0.19.0", "particlegan.preset": "unified_v21"},
        track="upstream_settlement",
        boundary_mode="upstream_settlement",
    )
    assert up["evidence_use"] == "upstream_settlement"

    # Steering guard rejects inference steering outside seat='diagnostic'
    with pytest.raises(BoundaryViolationError, match="blocked_steering"):
        check_steering_guard(mechanism_class="inference_steering", seat="targets")
    with pytest.raises(BoundaryViolationError, match="blocked_steering"):
        check_steering_guard(code_refs=["packages/particle-sliders-core/src/particle_sliders/adaptive_steering.py"], seat="strength")
    # Diagnostic read-only access is allowed
    check_steering_guard(mechanism_class="inference_steering", seat="diagnostic")


def test_technique_signature_separates_structural_toggles_from_lr_sweeps() -> None:
    sig_lr1 = technique_signature("particle-joint2-r16-v1", {"lr_budget.generator_lr": 0.0005})
    sig_lr2 = technique_signature("particle-joint2-r16-v1", {"lr_budget.generator_lr": 0.0010})
    sig_arch = technique_signature("particle-joint2-r16-v1", {"lr_budget.generator_lr": 0.0005, "critic.pooling": "softmin"})
    assert sig_lr1 == sig_lr2
    assert sig_lr1 != sig_arch


def test_ast_and_json_boundary_scanner(tmp_path: Path) -> None:
    # Forbidden JSON search over regularizer.l2_alpha + non-null ema_decay
    ps_dir = tmp_path / "examples" / "parameter_search"
    ps_dir.mkdir(parents=True)
    (ps_dir / "bad.json").write_text(
        json.dumps({
            "backend_options": {"ema_decay": 0.995},
            "fixed": {"regularizer.l2_alpha": 0.0},
            "space": {"regularizer.l2_alpha": {"low": 0.001, "high": 0.1}},
        }),
        encoding="utf-8",
    )
    (ps_dir / "good.json").write_text(
        json.dumps({
            "backend_options": {"ema_decay": None},
            "fixed": {"regularizer.l2_alpha": 0.01, "particles.population": 2},
            "space": {"lr.generator": {"low": 0.03, "high": 0.3}},
        }),
        encoding="utf-8",
    )
    # Forbidden Python AST patterns inside core src
    core_src = tmp_path / "packages" / "particle-sliders-core" / "src" / "particle_sliders"
    core_src.mkdir(parents=True)
    (core_src / "bad_mod.py").write_text(
        "from . import adaptive_steering\n"
        "def f():\n"
        "    get_recipe('gan', loss='mse', ema_decay=0.99)\n"
        "    foo(l2_alpha=0)\n",
        encoding="utf-8",
    )
    (core_src / "good_mod.py").write_text(
        "def ok():\n"
        "    get_recipe('unified_v21', ema_decay=0.0)\n"
        "    bar(ema_decay=None)\n",
        encoding="utf-8",
    )

    violations = check_boundary_ast(tmp_path)
    rules = {v.rule for v in violations}
    assert "upstream_locked_search_space" in rules
    assert "upstream_locked_ema_decay" in rules
    assert "upstream_locked_recipe_override" in rules
    assert "upstream_locked_regularizer_zero" in rules
    assert "blocked_steering_import" in rules
    assert all("good_mod.py" not in v.path for v in violations)
    assert all("good.json" not in v.path for v in violations)


def test_repo_defaults_pg019_and_judge_cohorts() -> None:
    defaults = require_valid_document(
        load_json_strict(REPO_ROOT / "research" / "selections" / "defaults.json"),
        expected_schema="psf-defaults-v1",
    )
    assert defaults["default_stamp"] == "particle-joint2-r16-v1"
    assert defaults["particlegan"]["version"] == "0.19.0"
    assert defaults["particlegan"]["preset"] == "unified_v21"
    assert defaults["particlegan"]["ema_decay"] is None
    assert defaults["modality_defaults"]["core"]["readout_id"] == "rd_paired_lb_pg019_l4_settle"
    assert defaults["modality_defaults"]["core"]["candidate_id"] == "particle-joint2-r16-v1"
    assert defaults["modality_defaults"]["merge"] == {
        "candidate_id": "iter215",
        "readout_id": "rd_merge_iter215_anima_real_e1797f3d",
        "track": "slider_seat",
    }

    judges = defaults["judges"]
    assert "openai_local" in judges and "openai_decisions" in judges
    od = judges["openai_decisions"]
    assert od["endpoint"] == "https://api.openai.com/v1/decisions"
    assert od["model"] == "gpt-6-luna"
    assert od["judge_id"] == "openai-decisions:gpt-6-luna"
    assert od["cohort_isolated"] is True
    assert od["key_file"] == "~/.openai-key"
    assert od["requires_fixture_qualification"] is True
    assert od["never_log_or_commit_secrets"] is True
    assert od["judge_id"] != judges["openai_local"]["judge_id"]
