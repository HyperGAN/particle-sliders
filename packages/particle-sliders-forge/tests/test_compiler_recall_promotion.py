"""Tests for promotion.py, proposals.py, compiler.py, and recall.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from particle_sliders_forge.compiler import (
    compile_repo,
    create_study,
    detect_resettlement,
    synthesize_readout,
    validate_repo,
)
from particle_sliders_forge.promotion import clopper_pearson_ci, preflight_promotion, promote_readout
from particle_sliders_forge.proposals import approve_proposals, check_intake, create_proposal
from particle_sliders_forge.recall import build_recall_index, recall_query
from particle_sliders_forge.schemas import atomic_write_json, format_sha256, load_json_strict, sha256_canonical

from conftest import make_minimal_receipt


def test_clopper_pearson_exact_95_ci() -> None:
    lo0, hi0 = clopper_pearson_ci(0, 10)
    assert lo0 == 0.0 and abs(hi0 - 0.308497) < 1e-4

    lo10, hi10 = clopper_pearson_ci(10, 10)
    assert abs(lo10 - 0.691503) < 1e-4 and hi10 == 1.0

    lo5, hi5 = clopper_pearson_ci(5, 10)
    assert abs(lo5 - 0.187086) < 1e-4 and abs(hi5 - 0.812914) < 1e-4

    lo18, hi18 = clopper_pearson_ci(18, 20)
    assert abs(lo18 - 0.683017) < 1e-4 and abs(hi18 - 0.987651) < 1e-4


def test_stage_b_promotion_calibrated_and_direct_confirmatory(temp_forge_repo: Path) -> None:
    receipt_paths = []
    for s in range(5):
        p = temp_forge_repo / "research/evidence/receipts/core_architecture/confirm" / f"att_c_s{s}.json"
        atomic_write_json(p, make_minimal_receipt(attempt_id=f"att_c_s{s}", candidate_id="particle-joint2-r16-v2", evidence_use="confirmatory"))
        receipt_paths.append(p)

    rd = synthesize_readout(
        readout_id="rd_confirm_v2",
        receipt_paths=receipt_paths,
        modality="core",
        concept="paired-response",
        budget_updates=3000,
        interaction_verdict="additive",
    )
    rd_path = temp_forge_repo / "research/evidence/readouts/rd_confirm_v2.json"
    atomic_write_json(rd_path, rd)

    # Without calibration confusion counts or direct_confirmatory -> ineligible
    pre_missing = preflight_promotion(rd)
    assert pre_missing["eligible"] is False

    # With direct_confirmatory=True -> eligible (never deadlocks default_adoption!)
    pre_direct = preflight_promotion(rd, direct_confirmatory=True)
    assert pre_direct["eligible"] is True and pre_direct["pathway"] == "direct_confirmatory"

    # With realistic passing calibration confusion counts (28/30 recall & specificity) -> eligible
    rd_cal = dict(rd, calibration={"tp": 28, "fn": 2, "tn": 28, "fp": 2})
    assert preflight_promotion(rd_cal)["eligible"] is True

    # Interfere verdict blocks promotion
    rd_bad_inter = dict(rd, interaction_verdict="interfere")
    assert preflight_promotion(rd_bad_inter, direct_confirmatory=True)["eligible"] is False

    # Execute promotion -> updates defaults.json atomically
    res = promote_readout(temp_forge_repo, rd_path, direct_confirmatory=True)
    assert res["promoted"] is True
    defaults = load_json_strict(temp_forge_repo / "research/selections/defaults.json")
    assert defaults["default_stamp"] == "particle-joint2-r16-v2"
    assert defaults["modality_defaults"]["core"]["readout_id"] == "rd_confirm_v2"


def test_proposals_and_intake_check(temp_forge_repo: Path) -> None:
    sha = format_sha256(sha256_canonical({"toy": "r7"}))
    path, doc = create_proposal(
        temp_forge_repo,
        proposal_id="prop_nuisance_deflate",
        title="Add fit-only target nuisance deflation hook",
        theory_id="th_target_side_nuisance_deflation",
        capability_id="cap_nuisance_subspace_deflation",
        track="slider_seat",
        seat="targets",
        toy_evidence_sha256=sha,
        api_diff={"module": "particle_sliders.teachers", "added": ["deflate_nuisance"]},
    )
    assert path.is_file() and doc["status"] == "proposed"

    approved = approve_proposals(temp_forge_repo, ["prop_nuisance_deflate"], approved_by="mikkel")
    assert approved[0]["status"] == "approved" and approved[0]["approved_by"] == "mikkel"

    # Intake check: valid PR against develop passes
    inc_dir = temp_forge_repo / "research/incoming/20261211-sample-toy"
    inc_dir.mkdir(parents=True)
    (inc_dir / "test_sample_toy.py").write_text('"""Claim."""\nimport pytest\npytestmark = pytest.mark.research\n', encoding="utf-8")
    atomic_write_json(inc_dir / "entry.json", {"id": "incoming-20261211-sample-toy", "workstream": "incoming", "pr_action": "none"})
    atomic_write_json(inc_dir / "receipt.json", make_minimal_receipt(attempt_id="att_inc_1"))
    pr_body = "Claim: test\nVerdict: proven\nSeat: targets\nAdmissibility: admissible\n"

    ok_res = check_intake(temp_forge_repo, incoming_dir=inc_dir, target_branch="develop", pr_body=pr_body)
    assert ok_res["ok"] is True, ok_res["errors"]

    # Wrong branch target ('main') fails immediately
    bad_branch = check_intake(temp_forge_repo, incoming_dir=inc_dir, target_branch="main", pr_body=pr_body)
    assert bad_branch["ok"] is False and any("develop" in e for e in bad_branch["errors"])


def test_single_ingestion_compiler_validation_resettlement_and_recall(temp_forge_repo: Path) -> None:
    # Clean repo validates strictly and passes compile --check
    val = validate_repo(temp_forge_repo, strict=True, bloat_check=True)
    assert val["ok"] is True, val["errors"]
    chk = compile_repo(temp_forge_repo, check_only=True, rebuild_recall_index=False)
    assert chk["ok"] is True

    # ParticleGAN 0.20.1 updates unified_v22 sources, flagging prior 0.19.x/0.18.x/0.17.0 readouts for resettlement.
    resettle = detect_resettlement(temp_forge_repo)
    assert resettle["current_particlegan"]["version"] == "0.20.1"
    assert resettle["stale_count"] == len(resettle["stale_readouts"]) == 17
    assert resettle["fresh_readout_ids"] == []
    assert "rd_paired_lb_pg019_l4_settle" in {r["readout_id"] for r in resettle["stale_readouts"]}
    stale_ids = {row["readout_id"] for row in resettle["stale_readouts"]}
    assert "rd_joint2_pg017_historical" in stale_ids
    assert "rd_joint2_pg018_baseline" in stale_ids

    # In-flight study appears cleanly in recall
    create_study(
        temp_forge_repo,
        study_id="st_joint2_inflight",
        track="core_architecture",
        evidence_use="discovery",
        candidate_id="particle-joint2-r16-v1",
        control_id="single-pass-mean",
        probe_ids=["probe_core_paired_lb"],
        seeds=[0, 1, 2],
    )
    idx = build_recall_index(temp_forge_repo, index_path=temp_forge_repo / ".forge_index.sqlite")
    assert idx["indexed_entities"] > 10
    rec = recall_query(temp_forge_repo, "joint2", index_path=temp_forge_repo / ".forge_index.sqlite")
    assert rec["exact_records"] >= 2
    assert any(s["id"] == "st_joint2_inflight" for s in rec["in_flight_studies"])
    assert any(s["id"] == "rd_joint2_pg017_historical" for s in rec["stale_upstream"])

    # Validation catches: (1) in-repo worktrees/, (2) dangling chain.depends_on, (3) .py bloat in evidence/
    (temp_forge_repo / "worktrees").mkdir()
    atomic_write_json(
        temp_forge_repo / "research/evidence/receipts/dangling.json",
        make_minimal_receipt(attempt_id="att_dangling", chain_depends=["nonexistent_pr_999"]),
    )
    (temp_forge_repo / "research/evidence/dead_repro.py").write_text("print('bloat')\n", encoding="utf-8")

    bad_val = validate_repo(temp_forge_repo, strict=True, bloat_check=True)
    assert bad_val["ok"] is False
    joined = "\n".join(bad_val["errors"])
    assert "worktrees" in joined
    assert "dangling chain.depends_on" in joined
    assert "bloat violation" in joined


def test_compile_renders_readout_with_null_primary_metric(temp_forge_repo: Path) -> None:
    from particle_sliders_forge.compiler import synthesize_readout

    rec = make_minimal_receipt(attempt_id="att_null_pm_1", verdict="FAIL")
    rec["outcome"]["primary_metric"] = None
    rec["outcome"]["exec_status"] = "failed"
    rec_path = temp_forge_repo / "research/evidence/receipts/null_pm.json"
    atomic_write_json(rec_path, rec)

    rd = synthesize_readout(
        readout_id="rd_null_pm_1",
        receipt_paths=[rec_path],
        modality="core",
        concept="null-metric-check",
        budget_updates=0,
    )
    assert rd["summary"]["primary_metric"] is None
    atomic_write_json(temp_forge_repo / "research/evidence/readouts/rd_null_pm_1.json", rd)

    assert validate_repo(temp_forge_repo, strict=True, bloat_check=True)["ok"] is True
    res = compile_repo(temp_forge_repo, check_only=False, rebuild_recall_index=False)
    assert res["ok"] is True
    md = (temp_forge_repo / "research/leaderboards/core_architecture-core.md").read_text(encoding="utf-8")
    assert "| UNMEASURED | n/a |" in md
    assert compile_repo(temp_forge_repo, check_only=True, rebuild_recall_index=False)["ok"] is True
