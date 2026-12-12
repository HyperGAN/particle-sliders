"""Tests for dag.py (CrossRepoCompatKey, scientific hashing, 7-stage DAG) and artifacts.py (CAS + HF mirror)."""

from __future__ import annotations

import tarfile
from pathlib import Path

import pytest

from particle_sliders_forge.artifacts import (
    ArtifactError,
    ArtifactStatus,
    ArtifactStore,
    FileRecord,
    HfDatasetLocator,
)
from particle_sliders_forge.dag import (
    CrossRepoCompatKey,
    candidate_delta_digest,
    compute_scientific_source_sha256,
    plan_experiment_dag,
)


def test_scientific_source_hashing_excludes_non_scientific_paths(tmp_path: Path) -> None:
    sci_file = tmp_path / "packages/particle-sliders-forge/src/particle_sliders_forge/mod.py"
    sci_file.parent.mkdir(parents=True)
    sci_file.write_text("X = 1\n", encoding="utf-8")

    doc_file = tmp_path / "reports/summary.md"
    doc_file.parent.mkdir(parents=True)
    doc_file.write_text("v1\n", encoding="utf-8")

    lb_file = tmp_path / "research/leaderboards/board.md"
    lb_file.parent.mkdir(parents=True)
    lb_file.write_text("v1\n", encoding="utf-8")

    h1 = compute_scientific_source_sha256(tmp_path)["sha256"]

    # Mutating reports/ or leaderboards/ MUST NOT perturb scientific source hash
    doc_file.write_text("v2 changed report\n", encoding="utf-8")
    lb_file.write_text("v2 changed leaderboard\n", encoding="utf-8")
    h2 = compute_scientific_source_sha256(tmp_path)["sha256"]
    assert h1 == h2

    # Mutating scientific .py MUST change hash
    sci_file.write_text("X = 2\n", encoding="utf-8")
    h3 = compute_scientific_source_sha256(tmp_path)["sha256"]
    assert h3 != h1


def test_dag_7_stage_reuse_and_judge_cohort_isolation() -> None:
    common = dict(
        study_id="st_anima_alpha",
        candidate_id="cand_joint2_a1",
        base_stamp_id="particle-joint2-r16-v1",
        core_scientific_sha256="sha256:" + "a" * 64,
        particlegan_version="0.18.0",
        particlegan_preset="unified_v20",
        particlegan_sources_sha256="sha256:" + "b" * 64,
        product_repo="HyperGAN/anima-particle-sliders",
        product_commit_sha="c" * 40,
        product_profile_sha256="sha256:" + "d" * 64,
        model_revision="anima-turbo-v1.1",
        runtime_cohort={"python": "3.12", "gpu_model": "L4", "deterministic_scope": True},
        protocol_sha256="sha256:" + "e" * 64,
        evidence_use="discovery",
    )

    plan1 = plan_experiment_dag(
        **common,
        overrides={"strength.alpha": 1.0, "strength.schedule_profile": "constant"},
        judge_id="nanogpt:typesafe/jev-1.14",
    )
    assert len(plan1.nodes) == 8  # 7 stages incl. shared OFF render bundle
    cached_keys = {n.compat_key for n in plan1.nodes}

    # Alpha/schedule sweep + switching judge to OpenAI reuses TeacherPool, TeacherCache,
    # CheckpointFull, AdapterRaw, and shared OFF renders 100%!
    plan2 = plan_experiment_dag(
        **common,
        overrides={"strength.alpha": 1.5, "strength.schedule_profile": "late"},
        judge_id="openai:gpt-4.1-mini",
        existing_compat_keys=cached_keys,
    )
    by_id = {n.node_id: n for n in plan2.nodes}
    for reused in ("teacher_pool", "teacher_cache", "checkpoint_full", "adapter_raw", "render_off"):
        assert by_id[reused].cache_status == "CACHE_HIT", f"{reused} should hit cache"
    assert by_id["inference_profile"].cache_status == "RUN"
    assert by_id["render_bundle"].cache_status == "RUN"
    assert by_id["judge_cache"].cache_status == "RUN"

    # Judge-only switch with identical alpha reuses EVERYTHING up through render_bundle!
    plan3 = plan_experiment_dag(
        **common,
        overrides={"strength.alpha": 1.0, "strength.schedule_profile": "constant"},
        judge_id="openai:gpt-4.1-mini",
        existing_compat_keys=cached_keys,
    )
    assert plan3.cache_hits == 7 and plan3.stages_to_run == 1
    assert plan3.nodes[-1].node_id == "judge_cache"
    assert plan3.nodes[-1].compat_key != plan1.nodes[-1].compat_key

    # Optional distill/merge stage branches cleanly off AdapterRaw
    plan_merge = plan_experiment_dag(
        **common,
        overrides={"merge.gamma": 0.5},
        judge_id="nanogpt:typesafe/jev-1.14",
        include_distill_merge="merge",
        existing_compat_keys=cached_keys,
    )
    assert any(n.node_id == "adapter_merge" for n in plan_merge.nodes)

    # Sparse candidate_delta_digest is order-independent (no 64-field shim)
    d1 = candidate_delta_digest("particle-joint2-r16-v1", {"targets.bg_floor": 0.6, "strength.alpha": 1.0})
    d2 = candidate_delta_digest("particle-joint2-r16-v1", {"strength.alpha": 1.0, "targets.bg_floor": 0.6})
    assert d1 == d2


def test_artifact_store_local_cas_and_opt_in_hf_hydration(tmp_path: Path) -> None:
    cas = ArtifactStore(root=tmp_path / "cas", hf_repo="HyperGAN/slider-forge-cas")
    src = tmp_path / "sample.bin"
    payload = b"particle-sliders-forge cas blob v1"
    src.write_bytes(payload)

    rec = cas.put(src)
    assert Path(rec.path) == tmp_path / "cas" / "sha256" / rec.sha256[:2] / rec.sha256
    assert cas.inspect(rec.sha256, expected_bytes=len(payload))["status"] == ArtifactStatus.PRESENT.value
    FileRecord.from_path(src).verify()

    # Missing blob fails closed with MISSING status
    missing_sha = "0" * 64
    assert cas.inspect(missing_sha)["status"] == ArtifactStatus.MISSING.value
    with pytest.raises(ArtifactError) as exc_info:
        cas.hydrate(missing_sha)
    assert exc_info.value.status == "MISSING"

    # Publish spec builds verified HF dataset locator
    spec = cas.publish_spec(rec.sha256)
    assert spec["hf"]["uri"].startswith("hf://datasets/HyperGAN/slider-forge-cas@main/cas/sha256/")
    parsed = HfDatasetLocator.parse_uri(spec["hf"]["uri"])
    assert parsed.repo == "HyperGAN/slider-forge-cas"

    # Hydrate into a second empty CAS via mock HF downloader verifying SHA-256 + byte size
    cas2 = ArtifactStore(root=tmp_path / "cas2")
    remote_blob = tmp_path / "remote_hf_blob"
    remote_blob.write_bytes(payload)

    # Requires explicit allow_hf=True
    with pytest.raises(ArtifactError) as blocked:
        cas2.hydrate(rec.sha256, hf_uri=spec["hf"]["uri"], allow_hf=False, hf_downloader=lambda _loc: remote_blob)
    assert blocked.value.status == "MISSING"

    # Succeeds when allow_hf=True and bytes match
    hydrated = cas2.hydrate(
        rec.sha256,
        expected_bytes=len(payload),
        dest=tmp_path / "out.bin",
        hf_uri=spec["hf"]["uri"],
        allow_hf=True,
        hf_downloader=lambda _loc: remote_blob,
    )
    assert hydrated["status"] == "PRESENT"
    assert (tmp_path / "out.bin").read_bytes() == payload

    # Tampered HF blob is rejected fail-closed as CORRUPT
    cas3 = ArtifactStore(root=tmp_path / "cas3")
    tampered = tmp_path / "tampered_hf_blob"
    tampered.write_bytes(b"corrupted bytes")
    with pytest.raises(ArtifactError) as corrupt:
        cas3.hydrate(
            rec.sha256,
            expected_bytes=len(payload),
            hf_uri=spec["hf"]["uri"],
            allow_hf=True,
            hf_downloader=lambda _loc: tampered,
        )
    assert corrupt.value.status == "CORRUPT"

    # Tar traversal safety check rejects "../escape"
    bad_tar = tmp_path / "bad.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        info = tarfile.TarInfo(name="../escape.txt")
        info.size = 3
        import io

        tf.addfile(info, io.BytesIO(b"abc"))
    bad_rec = cas3.put(bad_tar)
    with pytest.raises(ArtifactError):
        cas3.hydrate(bad_rec.sha256, verify_tar=True)
