"""Tests for theories.py, capabilities.py, and probes.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from particle_sliders_forge.boundary import BoundaryViolationError
from particle_sliders_forge.capabilities import (
    CapabilityBleedError,
    CapabilityRegistry,
    check_bleed_guard,
    compute_capability_coverage,
    deduce_probe_theories,
    deduce_theory_probes,
)
from particle_sliders_forge.probes import (
    IsolationWitness,
    ProbeRegistry,
    ProbeSpec,
    check_alignment,
    discover_plugins,
    run_stage_a_probe,
)
from particle_sliders_forge.theories import TheoryRegistry

from conftest import REPO_ROOT


def test_bleed_guard_rejects_solution_tokens_and_phrases() -> None:
    assert check_bleed_guard("cap_paired_position_contrast", "Per-Position Paired Response Fidelity") == []
    assert check_bleed_guard("cap_joint2_comparator", "Good Title")
    assert check_bleed_guard("cap_clean_id", "Shared Mixing Net Capacity")
    assert check_bleed_guard("cap_clean_id", "Use steering vector projection")
    assert check_bleed_guard("cap_openai_eval", "Clean title")

    bad_doc = {
        "schema": "psf-capabilities-v1",
        "capabilities": [{
            "id": "cap_softmin_pooling",
            "title": "Soft-Min Pooling Fidelity",
            "description": "Leaks solution name",
            "track": "core_architecture",
            "seat": "core_critic",
            "modalities": ["core"],
            "primary_observables": ["mse"],
            "bypass_risks": ["risk"],
            "theory_ids": [],
        }],
    }
    with pytest.raises(CapabilityBleedError):
        CapabilityRegistry.from_dict(bad_doc)


def test_dynamic_rbac_joins_and_blind_spot_demotion() -> None:
    theories = TheoryRegistry.load(REPO_ROOT / "research/registry/theories.json")
    caps = CapabilityRegistry.load(REPO_ROOT / "research/registry/capabilities.json")
    probes = ProbeRegistry.load_dir(REPO_ROOT / "research/registry/probes")

    # Dynamic Probe -> Theories join requires zero hardcoded theory IDs on probes
    paired_probe = probes.get("probe_core_paired_lb")
    assert paired_probe is not None
    derived = deduce_probe_theories(paired_probe, caps, theories)
    assert "th_antisymmetric_position_comparator" in derived
    assert "th_memory_visible_critic" in derived

    # Dynamic Theory -> Probes join
    t_probes = deduce_theory_probes("th_rack_merge_scaling_and_overlap", caps, theories, probes.probes.values())
    assert set(t_probes["isolating"]) == {"probe_merge_rack_scale", "probe_merge_overlap_interference"}

    # Mechanical demotion: unwitnessed isolates cannot fill active-suite coverage
    cov_unverified = compute_capability_coverage(caps, probes.probes.values(), witness_verified_pairs=set())
    assert cov_unverified["active_suite_covered_count"] == 0
    assert cov_unverified["active_suite_blind_spot_count"] == len(caps.capabilities)


def test_isolation_witness_external_judge_requirements() -> None:
    w_ok = IsolationWitness(
        probe_id="p1",
        capability_id="c1",
        bound_gates=("g1",),
        oracle_arm="oracle",
        knockout_arms=("sham",),
        goodhart_attacks=("blinded_forbidden_key_leak",),
        observer_blinded=True,
        judge_fixtures_ref="fixtures.json",
    )
    assert w_ok.validate(uses_external_judge=True) == []

    w_missing_fix = IsolationWitness(
        probe_id="p1",
        capability_id="c1",
        bound_gates=("g1",),
        oracle_arm="oracle",
        knockout_arms=("sham",),
        goodhart_attacks=("blinded_forbidden_key_leak",),
        observer_blinded=False,
        judge_fixtures_ref=None,
    )
    errs = w_missing_fix.validate(uses_external_judge=True)
    assert len(errs) == 2


def test_plugin_discovery_all_four_groups() -> None:
    assert "builtin_paired_lb" in discover_plugins("probes")
    assert "goodhart_veto" in discover_plugins("evaluators")
    judges = discover_plugins("judges")
    assert "nanogpt_jev" in judges and "openai_local" in judges
    assert "generic_profile" in discover_plugins("product_adapters")


def test_stage_a_probe_runner_and_alignment(temp_forge_repo: Path) -> None:
    al = check_alignment(temp_forge_repo, require_witness=True, check_files=True, run_goodhart=True)
    assert al["ok"], al["errors"]
    assert al["coverage"]["active_suite_blind_spots"] == ["cap_judge_ranking_stability"]

    receipt = run_stage_a_probe(
        repo_root=temp_forge_repo,
        probe_id="probe_targets_fg_matte",
        candidate_id="cand_bgfloor_045",
        control_id="particle-joint2-r16-v1",
        overrides={"targets.bg_floor": 0.45},
        track="slider_seat",
        seed=7,
    )
    assert receipt["schema"] == "psf-receipt-v1"
    assert receipt["outcome"]["verdict"] == "PASS"

    # Boundary violations rejected immediately in Stage A probe
    with pytest.raises(BoundaryViolationError):
        run_stage_a_probe(
            repo_root=temp_forge_repo,
            probe_id="probe_targets_fg_matte",
            candidate_id="cand_illegal",
            control_id="particle-joint2-r16-v1",
            overrides={"regularizer.l2_alpha": 0.0},
            track="slider_seat",
        )

    # ProbeSpec schema validation rejects overlapping isolates/exercises
    with pytest.raises(ValueError):
        ProbeSpec.from_dict({
            "schema": "psf-probe-v1",
            "probe_id": "bad",
            "title": "Bad",
            "track": "slider_seat",
            "seat": "targets",
            "suite": "active",
            "code_ref": "a.py",
            "isolates": ["c1"],
            "exercises": ["c1"],
        })
