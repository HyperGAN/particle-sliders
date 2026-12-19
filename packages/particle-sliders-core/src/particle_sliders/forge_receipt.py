"""Lightweight stdlib psf-receipt-v1 emission helper with zero circular dependencies.

Emits schema-valid ``psf-receipt-v1`` receipts from ``execution/``,
``parameter_search/runner.py``, and ``alpha_tune.py`` without importing
``particle-sliders-forge`` or Torch.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile

from ._release import DEFAULT_PRESET, PG_SOURCES_SHA256, PG_VERSION

SCHEMA = "psf-receipt-v1"

REQUIRED_FIELDS = frozenset({
    "schema",
    "attempt_id",
    "track",
    "stage",
    "evidence_use",
    "study_id",
    "candidate_id",
    "control_id",
    "compat_key",
    "provenance",
    "artifacts",
    "outcome",
    "cost",
    "command_argv",
    "log_sha256",
})

VALID_TRACKS = frozenset({"slider_seat", "core_architecture", "upstream_settlement"})
VALID_STAGES = frozenset({
    "collect",
    "freeze",
    "train",
    "calibrate",
    "render",
    "judge",
    "distill",
    "merge",
})
VALID_EVIDENCE_USES = frozenset({"discovery", "confirmatory", "upstream_settlement"})
VALID_EXEC_STATUSES = frozenset({"completed", "failed", "blocked", "preempted"})
VALID_VERDICTS = frozenset({"PASS", "FAIL", "BLOCKED", "UNMEASURED"})


def _normalize_exec_status(status: str | None) -> str:
    lowered = str(status or "failed").strip().lower()
    if lowered == "completed":
        return "completed"
    if lowered in ("checkpointed", "preempted", "interrupted"):
        return "preempted"
    if lowered == "blocked":
        return "blocked"
    return "failed"


def canonical_bytes(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


def sha256_prefixed(data: bytes | str) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def digest_object(value) -> str:
    return sha256_prefixed(canonical_bytes(value))


def file_sha256_prefixed(path: str | Path, *, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(block):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _normalize_digest(value: str | None) -> str:
    if not value:
        return sha256_prefixed(b"")
    text = str(value).strip()
    if text.startswith("sha256:"):
        return text
    if len(text) == 64 and all(c in "0123456789abcdefABCDEF" for c in text):
        return "sha256:" + text.lower()
    return sha256_prefixed(text)


def _normalize_evidence_use(evidence_use: str | None) -> str:
    if evidence_use in (None, "", "production"):
        return "discovery"
    if evidence_use not in VALID_EVIDENCE_USES:
        raise ValueError(
            f"evidence_use must be one of {sorted(VALID_EVIDENCE_USES)!r}, got {evidence_use!r}"
        )
    return evidence_use


def _runtime_summary() -> dict:
    torch_mod = sys.modules.get("torch")
    torch_ver = str(getattr(torch_mod, "__version__", "unloaded")) if torch_mod is not None else "unloaded"
    det = False
    if torch_mod is not None and callable(getattr(torch_mod, "are_deterministic_algorithms_enabled", None)):
        try:
            det = bool(torch_mod.are_deterministic_algorithms_enabled())
        except Exception:
            det = False
    return {
        "python": ".".join(platform.python_version_tuple()[:2]),
        "torch": torch_ver,
        "gpu_model": "cpu",
        "deterministic_scope": det,
    }


def compute_compat_key(
    *,
    stage: str,
    upstream_artifacts: dict[str, str] | None = None,
    core_sha: str = "untracked",
    particlegan_version: str = PG_VERSION,
    particlegan_preset: str = DEFAULT_PRESET,
    particlegan_sources_sha256: str = PG_SOURCES_SHA256,
    product_repo: str = "particle-sliders-core",
    product_commit_sha: str = "untracked",
    model_revision: str = "unspecified",
    candidate_delta_sha256: str = "",
    protocol_sha256: str = "",
    evidence_use: str = "discovery",
    judge_id: str | None = None,
    runtime_cohort: dict | None = None,
) -> str:
    """Compute a deterministic cross-repo compat_key digest binding cohort & judge_id."""
    normalized_use = _normalize_evidence_use(evidence_use)
    payload = {
        "stage": stage,
        "upstream_artifacts": dict(sorted((upstream_artifacts or {}).items())),
        "core_scientific_sha256": str(core_sha),
        "particlegan_version": str(particlegan_version),
        "particlegan_preset": str(particlegan_preset),
        "particlegan_sources_sha256": _normalize_digest(particlegan_sources_sha256),
        "product_repo": str(product_repo),
        "product_commit_sha": str(product_commit_sha),
        "model_revision": str(model_revision),
        "runtime_cohort": dict(sorted((runtime_cohort or _runtime_summary()).items())),
        "candidate_delta_sha256": _normalize_digest(candidate_delta_sha256),
        "protocol_sha256": _normalize_digest(protocol_sha256),
        "evidence_use": normalized_use,
        "judge_id": judge_id,
    }
    return digest_object(payload)


def build_psf_receipt(
    *,
    attempt_id: str,
    track: str,
    stage: str,
    study_id: str,
    candidate_id: str,
    control_id: str = "control:baseline",
    evidence_use: str = "discovery",
    compat_key: str | None = None,
    provenance: dict | None = None,
    artifacts: dict[str, str] | None = None,
    outcome: dict | None = None,
    cost: dict | None = None,
    command_argv: list[str] | tuple[str, ...] | None = None,
    log_sha256: str | None = None,
    judge_id: str | None = None,
) -> dict:
    """Construct and validate a canonical psf-receipt-v1 dictionary."""
    normalized_use = _normalize_evidence_use(evidence_use)
    if track not in VALID_TRACKS:
        raise ValueError(f"track must be one of {sorted(VALID_TRACKS)!r}, got {track!r}")
    if stage not in VALID_STAGES:
        raise ValueError(f"stage must be one of {sorted(VALID_STAGES)!r}, got {stage!r}")

    prov = dict(provenance or {})
    prov.setdefault("core_sha", "local")
    pg_prov = dict(prov.get("particlegan") or {})
    pg_prov.setdefault("version", PG_VERSION)
    pg_prov.setdefault("preset", DEFAULT_PRESET)
    pg_prov["sources_sha256"] = _normalize_digest(pg_prov.get("sources_sha256") or PG_SOURCES_SHA256)
    prov["particlegan"] = pg_prov

    prod_prov = dict(prov.get("product") or {})
    prod_prov.setdefault("repo", "particle-sliders")
    prod_prov.setdefault("commit", "local")
    prod_prov.setdefault("model_rev", "unspecified")
    prov["product"] = prod_prov

    runtime_prov = dict(_runtime_summary())
    if isinstance(prov.get("runtime"), dict):
        runtime_prov.update(prov["runtime"])
    prov["runtime"] = runtime_prov

    resolved_judge_id = judge_id if judge_id is not None else prov.get("judge_id")
    if resolved_judge_id is not None:
        prov["judge_id"] = str(resolved_judge_id)

    norm_artifacts = {str(k): _normalize_digest(v) for k, v in (artifacts or {}).items() if v is not None}

    out_block = dict(outcome or {})
    out_block.setdefault("exec_status", "completed")
    out_block.setdefault("verdict", "PASS")
    out_block.setdefault("veto_gates", {})
    out_block.setdefault("primary_metric", None)
    out_block.setdefault("unmeasured_cases", 0)
    out_block.setdefault("diagnostics", {})

    cost_block = {
        "wall_seconds": 0.0,
        "gpu_seconds": 0.0,
        "nvml_dynamic_joules": None,
        "usd_spent": 0.0,
        "judge_calls": 0,
        "judge_cache_hits": 0,
    }
    if isinstance(cost, dict):
        for key, value in cost.items():
            cost_block[key] = value

    argv = [str(item) for item in (command_argv if command_argv is not None else sys.argv)]
    if not argv:
        argv = ["particle-sliders"]

    resolved_compat = (
        _normalize_digest(compat_key)
        if compat_key
        else compute_compat_key(
            stage=stage,
            upstream_artifacts=norm_artifacts,
            core_sha=str(prov["core_sha"]),
            particlegan_version=str(pg_prov["version"]),
            particlegan_preset=str(pg_prov["preset"]),
            particlegan_sources_sha256=str(pg_prov["sources_sha256"]),
            product_repo=str(prod_prov["repo"]),
            product_commit_sha=str(prod_prov["commit"]),
            model_revision=str(prod_prov["model_rev"]),
            candidate_delta_sha256=candidate_id,
            protocol_sha256=study_id,
            evidence_use=normalized_use,
            judge_id=resolved_judge_id,
            runtime_cohort=runtime_prov,
        )
    )

    receipt = {
        "schema": SCHEMA,
        "attempt_id": str(attempt_id),
        "track": track,
        "stage": stage,
        "evidence_use": normalized_use,
        "study_id": str(study_id),
        "candidate_id": str(candidate_id),
        "control_id": str(control_id) if control_id is not None else "control:baseline",
        "compat_key": resolved_compat,
        "provenance": prov,
        "artifacts": norm_artifacts,
        "outcome": out_block,
        "cost": cost_block,
        "command_argv": argv,
        "log_sha256": _normalize_digest(log_sha256),
    }
    if resolved_judge_id is not None:
        receipt["judge_id"] = str(resolved_judge_id)
    return validate_psf_receipt(receipt)


def validate_psf_receipt(receipt: dict) -> dict:
    """Validate required fields and value invariants of a psf-receipt-v1 document."""
    if not isinstance(receipt, dict):
        raise ValueError("psf-receipt-v1 must be a JSON object")
    missing = sorted(REQUIRED_FIELDS - set(receipt.keys()))
    if missing:
        raise ValueError("psf-receipt-v1 missing required fields: " + ", ".join(missing))
    if receipt["schema"] != SCHEMA:
        raise ValueError(f"Expected schema {SCHEMA!r}, got {receipt['schema']!r}")
    for key in ("attempt_id", "study_id", "candidate_id", "control_id"):
        if not isinstance(receipt[key], str) or not receipt[key].strip():
            raise ValueError(f"psf-receipt-v1 field {key!r} must be a non-empty string")
    if receipt["track"] not in VALID_TRACKS:
        raise ValueError(f"Invalid psf-receipt-v1 track: {receipt['track']!r}")
    if receipt["stage"] not in VALID_STAGES:
        raise ValueError(f"Invalid psf-receipt-v1 stage: {receipt['stage']!r}")
    if receipt["evidence_use"] not in VALID_EVIDENCE_USES:
        raise ValueError(f"Invalid psf-receipt-v1 evidence_use: {receipt['evidence_use']!r}")
    for key in ("compat_key", "log_sha256"):
        value = receipt[key]
        if not isinstance(value, str) or not value.startswith("sha256:") or len(value) != 71:
            raise ValueError(f"psf-receipt-v1 {key!r} must be a sha256:<64hex> digest")
    for key in ("provenance", "artifacts", "outcome", "cost"):
        if not isinstance(receipt[key], dict):
            raise ValueError(f"psf-receipt-v1 {key!r} must be an object")
    if not isinstance(receipt["command_argv"], list) or not all(
        isinstance(item, str) for item in receipt["command_argv"]
    ):
        raise ValueError("psf-receipt-v1 command_argv must be a list of strings")
    outcome = receipt["outcome"]
    if outcome.get("exec_status") not in VALID_EXEC_STATUSES:
        raise ValueError(f"Invalid psf-receipt-v1 outcome.exec_status: {outcome.get('exec_status')!r}")
    if outcome.get("verdict") not in VALID_VERDICTS:
        raise ValueError(f"Invalid psf-receipt-v1 outcome.verdict: {outcome.get('verdict')!r}")
    unmeasured = outcome.get("unmeasured_cases", 0)
    if isinstance(unmeasured, bool) or type(unmeasured) is not int or unmeasured < 0:
        raise ValueError("psf-receipt-v1 outcome.unmeasured_cases must be a non-negative integer")
    cost = receipt["cost"]
    for num_key in ("wall_seconds", "gpu_seconds", "usd_spent"):
        val = cost.get(num_key, 0.0)
        if isinstance(val, bool) or type(val) not in (int, float) or not math.isfinite(val) or val < 0:
            raise ValueError(f"psf-receipt-v1 cost.{num_key} must be finite and non-negative")
    for int_key in ("judge_calls", "judge_cache_hits"):
        val = cost.get(int_key, 0)
        if isinstance(val, bool) or type(val) is not int or val < 0:
            raise ValueError(f"psf-receipt-v1 cost.{int_key} must be a non-negative integer")
    canonical_bytes(receipt)
    return receipt


def write_psf_receipt(path: str | Path, receipt: dict) -> Path:
    """Validate and atomically write a psf-receipt-v1 JSON file."""
    validated = validate_psf_receipt(receipt)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="." + target.name, dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical_bytes(validated) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return target


def _safe_file_digest(path: str | Path | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if p.is_file():
        return file_sha256_prefixed(p)
    if p.is_dir():
        files = {
            str(child.relative_to(p).as_posix()): file_sha256_prefixed(child)
            for child in sorted(p.rglob("*"))
            if child.is_file()
        }
        return digest_object(files)
    return None


def receipt_from_execution(
    request: dict,
    result: dict,
    *,
    log_path: str | Path | None = None,
    wall_seconds: float = 0.0,
    command_argv: list[str] | None = None,
    evidence_use: str = "discovery",
) -> dict:
    """Build a psf-receipt-v1 dict from an execution/local.py resolved run result."""
    spec = (request.get("resolved") or {}).get("profile") or {}
    semantic_sha = str((request.get("resolved") or {}).get("semantic_sha256") or "")
    raw_status = str(result.get("status") or "failed")
    exec_status = _normalize_exec_status(raw_status)
    verdict = "PASS" if raw_status in ("completed", "checkpointed") else "FAIL"
    artifacts = {}
    for role, key in (("checkpoint_full", "checkpoint"), ("adapter_raw", "adapter")):
        digest_val = _safe_file_digest(result.get(key))
        if digest_val:
            artifacts[role] = digest_val
    log_digest = _safe_file_digest(log_path) or sha256_prefixed(b"")
    profile_name = str(spec.get("name") or result.get("profile") or "execution")
    product_name = str(spec.get("product") or profile_name)
    device = str((request.get("execution") or {}).get("device") or "cpu")
    norm_use = _normalize_evidence_use(evidence_use)
    track = "upstream_settlement" if norm_use == "upstream_settlement" else "slider_seat"
    return build_psf_receipt(
        attempt_id=f"att_exec_{profile_name}_{semantic_sha[:12] or 'run'}",
        track=track,
        stage="train",
        evidence_use=norm_use,
        study_id=f"st_exec_{profile_name}",
        candidate_id=f"cand_{profile_name}_{semantic_sha[:12] or 'default'}",
        control_id=f"ctrl_{profile_name}_default",
        provenance={
            "product": {
                "repo": product_name,
                "commit": "local",
                "model_rev": profile_name,
            },
            "runtime": {
                "gpu_model": device,
            },
            "semantic_sha256": semantic_sha,
            "runtime_sha256": str((request.get("resolved") or {}).get("runtime_sha256") or ""),
        },
        artifacts=artifacts,
        outcome={
            "exec_status": exec_status,
            "verdict": verdict,
            "veto_gates": {"worker_completed": "PASS" if verdict == "PASS" else "FAIL"},
            "primary_metric": {
                "name": "completed_steps",
                "value": int(result.get("completed_steps") or 0),
                "target": int(result.get("target_steps") or 0),
            },
            "unmeasured_cases": 0,
            "diagnostics": {
                "qualification": str(result.get("qualification") or ""),
                "raw_status": raw_status,
            },
        },
        cost={
            "wall_seconds": max(0.0, float(wall_seconds)),
            "gpu_seconds": max(0.0, float(wall_seconds)) if device.startswith("cuda") else 0.0,
            "nvml_dynamic_joules": None,
            "usd_spent": 0.0,
            "judge_calls": 0,
            "judge_cache_hits": 0,
        },
        command_argv=command_argv or ["particle-slider", "train", "--profile", profile_name],
        log_sha256=log_digest,
    )


def receipt_from_parameter_search(
    run_identity: str,
    config: dict,
    report: dict,
    *,
    wall_seconds: float | None = None,
    command_argv: list[str] | None = None,
    log_sha256: str | None = None,
) -> dict:
    """Build a psf-receipt-v1 dict from a parameter_search/runner.py report."""
    boundary_mode = config.get("boundary_mode", "strict")
    evidence_use = "upstream_settlement" if boundary_mode == "upstream_settlement" else "discovery"
    track = "upstream_settlement" if boundary_mode == "upstream_settlement" else "slider_seat"
    overall = report.get("overall_nomination")
    nominations = report.get("nominations") or []
    resources = report.get("resources") or {}
    elapsed = (
        float(wall_seconds)
        if wall_seconds is not None
        else float(resources.get("elapsed_seconds") or 0.0)
    )
    winner = None
    if isinstance(overall, dict):
        winner = next(
            (row for row in nominations if row.get("candidate") == overall.get("candidate")),
            None,
        )
    candidate_id = (
        f"cand_search_{overall['candidate']}"
        if isinstance(overall, dict) and overall.get("candidate")
        else f"cand_search_{run_identity[:12]}"
    )
    primary_metric = None
    if isinstance(winner, dict):
        primary_metric = {
            "name": "raw_relative_sse_fp64",
            "value": float(winner["error"]),
            "completed_steps": int(winner.get("completed_steps") or 0),
        }
    verdict = "PASS" if overall is not None else "FAIL"
    backend_name = str(config.get("backend") or "search")
    return build_psf_receipt(
        attempt_id=f"att_search_{run_identity[:16]}",
        track=track,
        stage="calibrate",
        evidence_use=evidence_use,
        study_id=f"st_search_{backend_name}_{run_identity[:12]}",
        candidate_id=candidate_id,
        control_id=f"ctrl_search_{backend_name}_initial",
        provenance={
            "product": {
                "repo": backend_name,
                "commit": "local",
                "model_rev": backend_name,
            },
            "boundary_mode": boundary_mode,
            "run_identity": run_identity,
        },
        artifacts={"search_report": digest_object(report)},
        outcome={
            "exec_status": "completed",
            "verdict": verdict,
            "veto_gates": {
                "raw_selection": "PASS" if config.get("selection") == "raw" else "FAIL",
                "no_weight_ema": "PASS" if (config.get("backend_options") or {}).get("ema_decay") is None else "FAIL",
            },
            "primary_metric": primary_metric,
            "unmeasured_cases": 0,
            "diagnostics": {
                "attempted_updates": int(resources.get("attempted_updates") or 0),
                "completed_update_calls": int(resources.get("completed_update_calls") or 0),
                "nomination_count": len(nominations),
            },
        },
        cost={
            "wall_seconds": max(0.0, elapsed),
            "gpu_seconds": 0.0,
            "nvml_dynamic_joules": None,
            "usd_spent": 0.0,
            "judge_calls": 0,
            "judge_cache_hits": 0,
        },
        command_argv=command_argv or ["particle-slider-search", "run"],
        log_sha256=log_sha256 or digest_object({"run": run_identity, "results_sha256": digest_object(report)}),
    )


def receipt_from_alpha_tune(
    source_record: dict,
    checkpoint_record: dict,
    tuning_payload: dict,
    *,
    root: str | Path | None = None,
    judge_id: str | None = None,
    cost: dict | None = None,
    wall_seconds: float = 0.0,
    command_argv: list[str] | None = None,
    evidence_use: str = "discovery",
) -> dict:
    """Build a psf-receipt-v1 dict from an alpha_tune.py committed tuning payload."""
    resolved_judge_id = judge_id or tuning_payload.get("judge_id") or (
        f"{tuning_payload.get('judge_provider', 'nanogpt')}:{tuning_payload.get('judge_model', 'typesafe/jev-1.14')}"
    )
    selected = tuning_payload.get("selected") or []
    best = selected[0] if selected else None
    def_sha = str(source_record.get("sha256") or "")
    ckpt_sha = str(checkpoint_record.get("sha256") or "")
    primary_metric = None
    if isinstance(best, dict):
        primary_metric = {
            "name": "alpha_tune_search_gain",
            "value": float(best["search_gain"]),
            "reserved_gain": best.get("reserved_gain"),
            "alpha": float(best["alpha"]),
            "profile": str(best["profile"]),
        }
    cost_payload = {
        "wall_seconds": max(0.0, float(wall_seconds)),
        "gpu_seconds": 0.0,
        "nvml_dynamic_joules": None,
        "usd_spent": 0.0,
        "judge_calls": 0,
        "judge_cache_hits": 0,
    }
    if isinstance(cost, dict):
        for key in ("usd_spent", "judge_calls", "judge_cache_hits", "gpu_seconds"):
            if key in cost and cost[key] is not None:
                cost_payload[key] = cost[key]
    artifacts = {
        "definition": _normalize_digest(def_sha),
        "adapter_raw": _normalize_digest(ckpt_sha),
        "inference_profile": digest_object(tuning_payload),
    }
    if root is not None:
        qual = Path(root) / "qualification.json"
        if qual.is_file():
            artifacts["judge_qualification"] = file_sha256_prefixed(qual)
    sampler = tuning_payload.get("sampler") or {}
    model_rev = str(sampler.get("model") or "unspecified")
    return build_psf_receipt(
        attempt_id=f"att_alpha_{def_sha[:12]}_{ckpt_sha[:8]}",
        track="slider_seat",
        stage="calibrate",
        evidence_use=evidence_use,
        study_id=f"st_alpha_{def_sha[:12]}",
        candidate_id=f"cand_alpha_{ckpt_sha[:12]}",
        control_id=f"ctrl_alpha_off_{ckpt_sha[:12]}",
        judge_id=resolved_judge_id,
        provenance={
            "product": {
                "repo": "alpha-tune",
                "commit": "local",
                "model_rev": model_rev,
            },
            "judge_id": resolved_judge_id,
            "judge_provider": tuning_payload.get("judge_provider", "nanogpt"),
            "judge_model": tuning_payload.get("judge_model"),
            "subtle_preservation": bool(tuning_payload.get("subtle_preservation", False)),
            "sampler": sampler,
        },
        artifacts=artifacts,
        outcome={
            "exec_status": "completed",
            "verdict": "PASS" if selected else "FAIL",
            "veto_gates": {
                "judge_fixtures": "PASS",
                "reserved_split": "PASS" if selected else "FAIL",
            },
            "primary_metric": primary_metric,
            "unmeasured_cases": 0,
            "diagnostics": {
                "selected_count": len(selected),
                "interval_widths": list(tuning_payload.get("interval_widths") or []),
            },
        },
        cost=cost_payload,
        command_argv=command_argv or ["alpha-tune"],
        log_sha256=digest_object(tuning_payload),
    )
