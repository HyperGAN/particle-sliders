"""Cross-repo compatibility keys, scientific source hashing, and 7-stage Artifact DAG planning."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .artifacts import ArtifactStatus, ArtifactStore
from .boundary import technique_signature
from .schemas import format_sha256, sha256_canonical, sha256_file

# Paths explicitly excluded from scientific source hashing so editing docs,
# reports, or leaderboards never invalidates cached experimental cohorts.
NON_SCIENTIFIC_SOURCE_PATHS: tuple[str, ...] = (
    "docs/",
    "reports/",
    "research/leaderboards/",
    "research/evidence/",
    "research/proposals/",
    "scratchpad/",
    "analysis/",
    ".github/",
    "README.md",
    "MEMORY.md",
    ".gitignore",
    "packages/particle-sliders-core/src/particle_sliders/textsliders/",
)

SCIENTIFIC_SOURCE_ROOTS: tuple[str, ...] = (
    "packages/particle-sliders-core/src",
    "packages/particle-sliders-vibe/src",
    "packages/particle-slider-merging/src",
    "packages/particle-sliders-forge/src",
)

DAG_STAGE_SCHEMAS: dict[str, str] = {
    "collect": "psf-teacher-pool-v1",
    "freeze": "psf-teacher-cache-v1",
    "train_checkpoint": "psf-checkpoint-full-v1",
    "train_raw": "psf-adapter-raw-v1",
    "calibrate": "psf-inference-profile-v1",
    "render": "psf-render-bundle-v1",
    "judge": "psf-judge-cache-v1",
}


def is_non_scientific_path(rel_posix: str) -> bool:
    norm = rel_posix.lstrip("./")
    for prefix in NON_SCIENTIFIC_SOURCE_PATHS:
        if prefix.endswith("/"):
            if norm.startswith(prefix) or f"/{prefix}" in f"/{norm}":
                return True
        elif norm == prefix or norm.endswith(f"/{prefix}"):
            return True
    return False


def compute_scientific_source_sha256(
    repo_root: str | Path,
    *,
    roots: tuple[str, ...] = SCIENTIFIC_SOURCE_ROOTS,
) -> dict[str, Any]:
    """Hash all scientific source files while excluding ``NON_SCIENTIFIC_SOURCE_PATHS``."""
    root = Path(repo_root).resolve()
    file_hashes: dict[str, str] = {}
    for rel_root in roots:
        base = root / rel_root
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix not in (".py", ".json"):
                continue
            rel = path.relative_to(root).as_posix()
            if is_non_scientific_path(rel):
                continue
            digest, _ = sha256_file(path)
            file_hashes[rel] = digest
    combined = format_sha256(sha256_canonical(file_hashes))
    return {
        "sha256": combined,
        "file_count": len(file_hashes),
        "excluded_prefixes": list(NON_SCIENTIFIC_SOURCE_PATHS),
        "files": file_hashes,
    }


def candidate_delta_digest(base_stamp_id: str, sparse_overrides: Mapping[str, Any]) -> str:
    """Hash canonical sparse overrides + technique signature (zero 64-field shims).

    Adding new default-disabled parameters to core configs never perturbs
    historical candidate hashes.
    """
    sig = technique_signature(base_stamp_id, sparse_overrides)
    payload = {
        "base_stamp_id": base_stamp_id,
        "sparse_overrides": {k: sparse_overrides[k] for k in sorted(sparse_overrides)},
        "technique_signature": sig,
    }
    return format_sha256(sha256_canonical(payload))


@dataclass(frozen=True)
class CrossRepoCompatKey:
    stage: str
    upstream_artifacts: dict[str, str]
    core_scientific_sha256: str
    particlegan_version: str
    particlegan_preset: str
    particlegan_sources_sha256: str
    product_repo: str
    product_commit_sha: str
    product_profile_sha256: str
    model_revision: str
    runtime_cohort: dict[str, Any]
    candidate_delta_sha256: str
    protocol_sha256: str
    evidence_use: str
    judge_id: str = "none"
    metric_version: str = "v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "upstream_artifacts": {k: self.upstream_artifacts[k] for k in sorted(self.upstream_artifacts)},
            "core_scientific_sha256": self.core_scientific_sha256,
            "particlegan_version": self.particlegan_version,
            "particlegan_preset": self.particlegan_preset,
            "particlegan_sources_sha256": self.particlegan_sources_sha256,
            "product_repo": self.product_repo,
            "product_commit_sha": self.product_commit_sha,
            "product_profile_sha256": self.product_profile_sha256,
            "model_revision": self.model_revision,
            "runtime_cohort": dict(self.runtime_cohort),
            "candidate_delta_sha256": self.candidate_delta_sha256,
            "protocol_sha256": self.protocol_sha256,
            "evidence_use": self.evidence_use,
            "judge_id": self.judge_id,
            "metric_version": self.metric_version,
        }

    def digest(self) -> str:
        return format_sha256(sha256_canonical(self.to_dict()))


@dataclass(frozen=True)
class DAGNode:
    node_id: str
    stage: str
    schema: str
    depends_on: tuple[str, ...]
    compat_key: str
    cache_status: str  # "CACHE_HIT" | "RUN"
    shared_role: str | None = None
    estimated_usd: float = 0.0
    estimated_gpu_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "stage": self.stage,
            "schema": self.schema,
            "depends_on": list(self.depends_on),
            "compat_key": self.compat_key,
            "cache_status": self.cache_status,
            "shared_role": self.shared_role,
            "estimated_usd": self.estimated_usd,
            "estimated_gpu_seconds": self.estimated_gpu_seconds,
        }


@dataclass(frozen=True)
class DAGPlan:
    study_id: str
    candidate_id: str
    nodes: tuple[DAGNode, ...]
    cache_hits: int
    stages_to_run: int
    estimated_usd_total: float
    estimated_gpu_seconds_total: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "study_id": self.study_id,
            "candidate_id": self.candidate_id,
            "cache_hits": self.cache_hits,
            "stages_to_run": self.stages_to_run,
            "estimated_usd_total": round(self.estimated_usd_total, 4),
            "estimated_gpu_seconds_total": round(self.estimated_gpu_seconds_total, 2),
            "nodes": [n.to_dict() for n in self.nodes],
        }


def _filter_stage_overrides(overrides: Mapping[str, Any], prefixes: tuple[str, ...]) -> dict[str, Any]:
    return {k: v for k, v in sorted(overrides.items()) if any(k.startswith(p) for p in prefixes)}


def plan_experiment_dag(
    *,
    study_id: str,
    candidate_id: str,
    base_stamp_id: str,
    overrides: Mapping[str, Any],
    core_scientific_sha256: str,
    particlegan_version: str,
    particlegan_preset: str,
    particlegan_sources_sha256: str,
    product_repo: str,
    product_commit_sha: str,
    product_profile_sha256: str,
    model_revision: str,
    runtime_cohort: Mapping[str, Any],
    protocol_sha256: str,
    evidence_use: str = "discovery",
    judge_id: str = "nanogpt:typesafe/jev-1.14",
    metric_version: str = "v1",
    include_distill_merge: str | None = None,  # None | "distill" | "merge"
    existing_compat_keys: set[str] | None = None,
    artifact_store: ArtifactStore | None = None,
    stage_estimates: Mapping[str, tuple[float, float]] | None = None,
) -> DAGPlan:
    """Plan the 7-stage Artifact DAG with content-addressed reuse across sweeps.

    Stage-scoped override partitioning guarantees that sweeping ``strength.*``
    or changing ``judge.*`` / ``judge_id`` achieves 100% cache reuse of
    ``TeacherPool``, ``TeacherCache``, ``CheckpointFull``, ``AdapterRaw``, and
    shared ``OFF`` renders!
    """
    known = set(existing_compat_keys or ())
    estimates = dict(stage_estimates or {
        "collect": (0.10, 60.0),
        "freeze": (0.0, 45.0),
        "train_checkpoint": (0.0, 300.0),
        "train_raw": (0.0, 5.0),
        "calibrate": (0.15, 30.0),
        "render_off": (0.0, 20.0),
        "render": (0.0, 25.0),
        "judge": (0.25, 0.0),
        "distill": (0.0, 40.0),
        "merge": (0.0, 10.0),
    })

    def _is_hit(compat_digest: str) -> bool:
        if compat_digest in known:
            return True
        if artifact_store is not None:
            return artifact_store.inspect(compat_digest)["status"] == ArtifactStatus.PRESENT.value
        return False

    def _make_key(stage: str, upstream: dict[str, str], stage_ov: Mapping[str, Any], *, stage_judge: str = "none") -> str:
        key = CrossRepoCompatKey(
            stage=stage,
            upstream_artifacts=upstream,
            core_scientific_sha256=core_scientific_sha256,
            particlegan_version=particlegan_version,
            particlegan_preset=particlegan_preset,
            particlegan_sources_sha256=particlegan_sources_sha256,
            product_repo=product_repo,
            product_commit_sha=product_commit_sha,
            product_profile_sha256=product_profile_sha256,
            model_revision=model_revision,
            runtime_cohort=dict(runtime_cohort),
            candidate_delta_sha256=candidate_delta_digest(base_stamp_id, stage_ov),
            protocol_sha256=protocol_sha256,
            evidence_use=evidence_use,
            judge_id=stage_judge,
            metric_version=metric_version,
        )
        return key.digest()

    nodes: list[DAGNode] = []

    def _add(node_id: str, stage: str, schema: str, deps: tuple[str, ...], ckey: str, shared_role: str | None = None) -> str:
        hit = _is_hit(ckey)
        est_usd, est_gpu = estimates.get(node_id, estimates.get(stage, (0.0, 0.0)))
        nodes.append(
            DAGNode(
                node_id=node_id,
                stage=stage,
                schema=schema,
                depends_on=deps,
                compat_key=ckey,
                cache_status="CACHE_HIT" if hit else "RUN",
                shared_role=shared_role,
                estimated_usd=0.0 if hit else est_usd,
                estimated_gpu_seconds=0.0 if hit else est_gpu,
            )
        )
        return ckey

    # 1. TeacherPool (depends only on collection.* overrides)
    ov_collect = _filter_stage_overrides(overrides, ("collection.",))
    k_pool = _add("teacher_pool", "collect", "psf-teacher-pool-v1", (), _make_key("collect", {}, ov_collect))

    # 2. TeacherCache (depends on TeacherPool + targets.* overrides)
    ov_freeze = _filter_stage_overrides(overrides, ("collection.", "targets."))
    k_cache = _add(
        "teacher_cache",
        "freeze",
        "psf-teacher-cache-v1",
        ("teacher_pool",),
        _make_key("freeze", {"teacher_pool": k_pool}, ov_freeze),
    )

    # 3. CheckpointFull (depends on TeacherCache + architecture/lr/upstream overrides)
    ov_train = _filter_stage_overrides(
        overrides, ("collection.", "targets.", "adapter.", "critic.", "lr_budget.", "particlegan.")
    )
    k_full = _add(
        "checkpoint_full",
        "train",
        "psf-checkpoint-full-v1",
        ("teacher_cache",),
        _make_key("train", {"teacher_cache": k_cache}, ov_train),
    )

    # 4. AdapterRaw (derived from CheckpointFull + export.*)
    ov_raw = _filter_stage_overrides(
        overrides, ("collection.", "targets.", "adapter.", "critic.", "lr_budget.", "particlegan.", "export.")
    )
    k_raw = _add(
        "adapter_raw",
        "train",
        "psf-adapter-raw-v1",
        ("checkpoint_full",),
        _make_key("train", {"checkpoint_full": k_full}, ov_raw),
    )

    # Optional Distill / Merge branch from AdapterRaw
    render_adapter_node = "adapter_raw"
    render_adapter_key = k_raw
    if include_distill_merge in ("distill", "merge"):
        ov_dm = _filter_stage_overrides(overrides, ("merge.", "export."))
        dm_key = _make_key(include_distill_merge, {"adapter_raw": k_raw}, ov_dm)
        render_adapter_node = f"adapter_{include_distill_merge}"
        render_adapter_key = _add(
            render_adapter_node,
            include_distill_merge,
            "psf-adapter-raw-v1",
            ("adapter_raw",),
            dm_key,
        )

    # 5. InferenceProfile (alpha + interval schedule; reuses AdapterRaw!)
    ov_cal = _filter_stage_overrides(overrides, ("strength.",))
    k_profile = _add(
        "inference_profile",
        "calibrate",
        "psf-inference-profile-v1",
        (render_adapter_node,),
        _make_key("calibrate", {"adapter_raw": render_adapter_key}, ov_cal),
    )

    # 6a. Shared deduplicated OFF renders (independent of candidate overrides!)
    k_off = _add(
        "render_off",
        "render",
        "psf-render-bundle-v1",
        (),
        _make_key("render", {}, {}, stage_judge="none"),
        shared_role="shared_off",
    )

    # 6b. ON RenderBundle (depends on AdapterRaw/Distill/Merge + InferenceProfile + shared OFF)
    k_render = _add(
        "render_bundle",
        "render",
        "psf-render-bundle-v1",
        (render_adapter_node, "inference_profile", "render_off"),
        _make_key(
            "render",
            {
                "adapter_raw": render_adapter_key,
                "inference_profile": k_profile,
                "shared_off": k_off,
            },
            ov_cal,
        ),
    )

    # 7. JudgeCallCache (strictly cohort-bound by judge_id + judge.* overrides)
    ov_judge = _filter_stage_overrides(overrides, ("judge.", "gate."))
    _add(
        "judge_cache",
        "judge",
        "psf-judge-cache-v1",
        ("render_bundle",),
        _make_key("judge", {"render_bundle": k_render}, ov_judge, stage_judge=judge_id),
    )

    hits = sum(1 for n in nodes if n.cache_status == "CACHE_HIT")
    return DAGPlan(
        study_id=study_id,
        candidate_id=candidate_id,
        nodes=tuple(nodes),
        cache_hits=hits,
        stages_to_run=len(nodes) - hits,
        estimated_usd_total=sum(n.estimated_usd for n in nodes),
        estimated_gpu_seconds_total=sum(n.estimated_gpu_seconds for n in nodes),
    )


class GenericProductAdapterPlugin:
    """Entry-point product adapter plugin describing isolated product execution."""

    name = "generic_profile"

    def resolve_profile(self, profile: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "repo": str(profile.get("repo", "HyperGAN/particle-sliders")),
            "modality": str(profile.get("modality", "core")),
            "runtime_python": str(profile.get("runtime_python", "python3")),
            "profile_sha256": format_sha256(sha256_canonical(dict(profile))),
        }
