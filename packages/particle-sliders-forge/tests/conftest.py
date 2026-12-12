"""Shared test fixtures for particle-sliders-forge (pure stdlib + pytest)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from particle_sliders_forge.compiler import compile_repo, synthesize_readout
from particle_sliders_forge.schemas import atomic_write_json, format_sha256, sha256_canonical

REPO_ROOT = Path(__file__).resolve().parents[3]


def make_minimal_receipt(
    *,
    attempt_id: str = "att_test_s0",
    study_id: str = "st_test",
    candidate_id: str = "cand_joint2_v1",
    control_id: str = "single-pass-mean",
    track: str = "core_architecture",
    stage: str = "probe",
    evidence_use: str = "confirmatory",
    pg_version: str = "0.18.0",
    pg_preset: str = "unified_v20",
    pg_sources: str = "sha256:2ff2bf68b151afe1c44821eee467d5e0050d9f89bb109563bae6ffa9aefb8ea4",
    judge_id: str = "local:paired_mse",
    verdict: str = "PASS",
    metric_val: float = 0.101,
    control_val: float = 0.116,
    unmeasured_cases: int = 0,
    probe_id: str = "probe_core_paired_lb",
    chain_depends: list[str] | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema": "psf-receipt-v1",
        "attempt_id": attempt_id,
        "track": track,
        "stage": stage,
        "evidence_use": evidence_use,
        "study_id": study_id,
        "candidate_id": candidate_id,
        "control_id": control_id,
        "probe_id": probe_id,
        "theory_ids": ["th_antisymmetric_position_comparator"],
        "capability_ids": ["cap_paired_position_contrast"],
        "compat_key": format_sha256(sha256_canonical({"attempt_id": attempt_id, "pg": pg_version, "judge": judge_id})),
        "provenance": {
            "core_sha": "37a83312eaa14d3bf4131c5c035c1229a1ea536d",
            "particlegan": {
                "version": pg_version,
                "preset": pg_preset,
                "sources_sha256": pg_sources,
            },
            "product": {
                "repo": "HyperGAN/particle-sliders",
                "commit": "37a83312eaa14d3bf4131c5c035c1229a1ea536d",
                "model_rev": "particle-joint2-r16-v1",
            },
            "runtime": {
                "python": "3.12",
                "torch": "2.14.0+cpu",
                "gpu_model": "cpu",
                "deterministic_scope": True,
            },
            "judge_id": judge_id,
        },
        "artifacts": {},
        "outcome": {
            "exec_status": "completed",
            "verdict": verdict,
            "veto_gates": {"exact_zero_at_match": "PASS", "boundary_guard": "PASS"},
            "primary_metric": {
                "name": "paired_response_mse",
                "value": metric_val,
                "control_value": control_val,
                "paired_delta": round(metric_val - control_val, 6),
                "min_margin": round(abs(control_val - metric_val), 6),
            },
            "unmeasured_cases": unmeasured_cases,
        },
        "cost": {
            "wall_seconds": 1.25,
            "gpu_seconds": 0.0,
            "usd_spent": 0.0,
            "judge_calls": 0,
            "judge_cache_hits": 0,
        },
        "command_argv": ["slider-forge", "probe", "--probe", probe_id, "--candidate", candidate_id],
        "log_sha256": format_sha256(sha256_canonical({"attempt_id": attempt_id, "val": metric_val})),
    }
    if chain_depends is not None:
        doc["chain"] = {"depends_on": chain_depends}
    return doc


@pytest.fixture()
def temp_forge_repo(tmp_path: Path) -> Path:
    """Create a self-contained temp repo cloned from seeded registries with all probe files present."""
    for rel in ("research/registry", "research/selections", "research/proposals"):
        shutil.copytree(REPO_ROOT / rel, tmp_path / rel)
    # Copy existing toy files referenced by probes + stub test_paired_lb.py
    for p in (tmp_path / "research/registry/probes").glob("*.json"):
        import json

        doc = json.loads(p.read_text(encoding="utf-8"))
        code_rel = doc["code_ref"] if isinstance(doc["code_ref"], str) else doc["code_ref"]["path"]
        dst = tmp_path / code_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = REPO_ROOT / code_rel
        if src.is_file():
            shutil.copy2(src, dst)
        else:
            dst.write_text('"""Stub paired_lb probe for isolated test repo."""\n', encoding="utf-8")

    # Seed receipts & readout matching defaults.json
    shutil.copytree(REPO_ROOT / "research/evidence", tmp_path / "research/evidence")
    # Clean parameter search example (no locked fields)
    clean_ps = tmp_path / "examples" / "parameter_search" / "clean.json"
    atomic_write_json(
        clean_ps,
        {
            "backend_options": {"ema_decay": None},
            "fixed": {"particles.population": 2},
            "space": {"lr.generator": {"low": 0.01, "high": 0.1, "scale": "log", "include_zero": False, "initial": 0.05}},
        },
    )
    compile_repo(tmp_path, check_only=False, rebuild_recall_index=False)
    return tmp_path


__all__ = ["REPO_ROOT", "make_minimal_receipt", "synthesize_readout"]
