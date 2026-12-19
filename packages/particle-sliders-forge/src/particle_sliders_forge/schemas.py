"""Canonical JSON serialization, SHA-256 helpers, and strict v1 schema validation.

Covers all 10 governance/execution schemas plus all 7 Artifact DAG node schemas
without carrying multi-version hash-compatibility shims.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Callable

SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
SHA256_REF_RE = re.compile(r"^(?:sha256:)?([0-9a-f]{64})$")
GIT_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
HF_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

TRACK_VALUES = frozenset({"slider_seat", "core_architecture", "upstream_settlement"})
STAGE_VALUES = frozenset({
    "collect",
    "freeze",
    "train",
    "calibrate",
    "render",
    "judge",
    "distill",
    "merge",
    "probe",
})
EVIDENCE_USE_VALUES = frozenset({"discovery", "confirmatory", "upstream_settlement"})
EXEC_STATUS_VALUES = frozenset({"completed", "failed", "blocked", "preempted"})
VERDICT_VALUES = frozenset({"PASS", "FAIL", "BLOCKED", "UNMEASURED"})
INTERACTION_VERDICTS = frozenset({"additive", "overlap", "interfere"})
THEORY_KINDS = frozenset({"structural_law", "empirical_rule", "principle", "hypothesis"})
RULE_STATUSES = frozenset({"shipped_default", "confirmed", "validated_target_seat", "candidate", "solver", "toy", "rejected", "retired"})
PROPOSAL_STATUSES = frozenset({"proposed", "approved", "rejected", "implemented", "superseded"})
JUDGE_TIERS = frozenset({"J0_local", "J1_micro_vlm", "J2_confirmatory"})

ALL_SEATS = frozenset({
    "upstream",
    "core_critic",
    "core_adapter",
    "collection",
    "targets",
    "architecture",
    "lr_budget",
    "judge",
    "gate",
    "merge",
    "strength",
    "export",
    "removal",
    "diagnostic",
    "none",
})

ARTIFACT_SCHEMAS = frozenset({
    "psf-teacher-pool-v1",
    "psf-teacher-cache-v1",
    "psf-checkpoint-full-v1",
    "psf-adapter-raw-v1",
    "psf-inference-profile-v1",
    "psf-render-bundle-v1",
    "psf-judge-cache-v1",
})

KNOWN_SCHEMAS = frozenset({
    "psf-theories-v1",
    "psf-capabilities-v1",
    "psf-probe-v1",
    "psf-candidate-v1",
    "psf-study-v1",
    "psf-receipt-v1",
    "psf-readout-v1",
    "psf-budget-ledger-v1",
    "psf-proposal-v1",
    "psf-defaults-v1",
    "psf-publication-v1",
    *ARTIFACT_SCHEMAS,
})


class SchemaValidationError(ValueError):
    """Raised when a Forge JSON document violates its v1 schema contract."""

    def __init__(self, message: str, errors: list[str] | None = None) -> None:
        self.errors = list(errors or [message])
        super().__init__(message)


def canonical_json(obj: Any) -> str:
    """Serialize *obj* to deterministic canonical JSON (forbids NaN/Infinity)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonical_bytes(obj: Any) -> bytes:
    """Return UTF-8 bytes of :func:`canonical_json`."""
    return canonical_json(obj).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    """Return 64-char lowercase hex SHA-256 of raw *data*."""
    return hashlib.sha256(data).hexdigest()


def sha256_canonical(obj: Any) -> str:
    """Return 64-char lowercase hex SHA-256 of canonical JSON encoding."""
    return sha256_bytes(canonical_bytes(obj))


def format_sha256(digest: str) -> str:
    """Normalize a SHA-256 digest to ``sha256:<64hex>``."""
    return f"sha256:{parse_sha256_ref(digest)}"


def parse_sha256_ref(value: Any) -> str:
    """Validate a ``sha256:<64hex>`` or bare 64-hex string, returning lowercase hex."""
    if not isinstance(value, str):
        raise SchemaValidationError(f"expected SHA-256 string, got {type(value).__name__}")
    match = SHA256_REF_RE.fullmatch(value)
    if not match:
        raise SchemaValidationError(f"invalid SHA-256 reference: {value!r}")
    return match.group(1)


def sha256_file(path: str | Path) -> tuple[str, int]:
    """Stream-hash *path*, returning ``(hex_digest, byte_size)``."""
    h = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def load_json_strict(path: str | Path) -> Any:
    """Load JSON strictly rejecting NaN / Infinity / -Infinity tokens."""
    def _reject_constant(token: str) -> Any:
        raise SchemaValidationError(f"non-finite JSON constant not allowed: {token!r}")

    text = Path(path).read_text(encoding="utf-8")
    try:
        return json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"invalid JSON in {path}: {exc}") from exc


def atomic_write_json(path: str | Path, data: Any, *, indent: int | None = 2) -> None:
    """Atomically write *data* as canonical UTF-8 JSON with fsync + rename."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if indent is None:
        payload = canonical_json(data) + "\n"
    else:
        payload = json.dumps(data, sort_keys=True, indent=indent, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


# ---------------------------------------------------------------------------
# Validation primitives
# ---------------------------------------------------------------------------

def _is_nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


def _is_int(val: Any) -> bool:
    return type(val) is int


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _is_sha_ref(val: Any) -> bool:
    return isinstance(val, str) and bool(SHA256_REF_RE.fullmatch(val))


def _is_str_list(val: Any, *, allow_empty: bool = True) -> bool:
    if not isinstance(val, list):
        return False
    if not allow_empty and not val:
        return False
    return all(_is_nonempty_str(x) for x in val)


def _require_keys(doc: dict[str, Any], keys: tuple[str, ...], prefix: str, errors: list[str]) -> None:
    for key in keys:
        if key not in doc:
            errors.append(f"{prefix}: missing required key {key!r}")


def _check_file_record(rec: Any, prefix: str, errors: list[str]) -> None:
    if not isinstance(rec, dict):
        errors.append(f"{prefix}: FileRecord must be an object")
        return
    _require_keys(rec, ("path", "bytes", "sha256"), prefix, errors)
    if "path" in rec and not _is_nonempty_str(rec["path"]):
        errors.append(f"{prefix}.path: must be non-empty string")
    if "bytes" in rec and (not _is_int(rec["bytes"]) or rec["bytes"] < 0):
        errors.append(f"{prefix}.bytes: must be non-negative int")
    if "sha256" in rec and not _is_sha_ref(rec["sha256"]):
        errors.append(f"{prefix}.sha256: invalid SHA-256")


def _check_code_ref(ref: Any, prefix: str, errors: list[str]) -> None:
    if not isinstance(ref, dict):
        errors.append(f"{prefix}: code_ref must be an object")
        return
    _require_keys(ref, ("repo", "commit", "path", "sha256"), prefix, errors)
    if "repo" in ref and not _is_nonempty_str(ref["repo"]):
        errors.append(f"{prefix}.repo: must be non-empty string")
    if "commit" in ref and (not isinstance(ref["commit"], str) or not GIT_SHA_RE.fullmatch(ref["commit"])):
        errors.append(f"{prefix}.commit: must be 7..40 lowercase hex git SHA")
    if "path" in ref and not _is_nonempty_str(ref["path"]):
        errors.append(f"{prefix}.path: must be non-empty relative path")
    if "sha256" in ref and not _is_sha_ref(ref["sha256"]):
        errors.append(f"{prefix}.sha256: invalid SHA-256")


# ---------------------------------------------------------------------------
# Per-schema validators (registered via SCHEMA_VALIDATORS dispatch map)
# ---------------------------------------------------------------------------

def _validate_theories(doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if not isinstance(doc.get("theories"), list):
        return ["psf-theories-v1: 'theories' must be a list"]
    seen: set[str] = set()
    for i, item in enumerate(doc["theories"]):
        p = f"theories[{i}]"
        if not isinstance(item, dict):
            errors.append(f"{p}: must be object")
            continue
        _require_keys(item, ("id", "title", "kind", "open_empirical", "capabilities", "provenance"), p, errors)
        tid = item.get("id")
        if _is_nonempty_str(tid):
            if tid in seen:
                errors.append(f"{p}.id: duplicate theory id {tid!r}")
            seen.add(tid)
        elif "id" in item:
            errors.append(f"{p}.id: must be non-empty string")
        if "kind" in item and item["kind"] not in THEORY_KINDS:
            errors.append(f"{p}.kind: invalid theory kind {item['kind']!r}")
        if "open_empirical" in item and type(item["open_empirical"]) is not bool:
            errors.append(f"{p}.open_empirical: must be bool")
        if "capabilities" in item and not _is_str_list(item["capabilities"], allow_empty=bool(item.get("open_empirical"))):
            errors.append(f"{p}.capabilities: must be list of capability IDs")
        if "provenance" in item and not _is_str_list(item["provenance"], allow_empty=False):
            errors.append(f"{p}.provenance: must be non-empty list of strings")
        for j, rule in enumerate(item.get("operational_rules", [])):
            rp = f"{p}.operational_rules[{j}]"
            if not isinstance(rule, dict):
                errors.append(f"{rp}: must be object")
                continue
            _require_keys(rule, ("rule_id", "seat", "track", "status"), rp, errors)
            if rule.get("seat") not in ALL_SEATS:
                errors.append(f"{rp}.seat: unknown seat {rule.get('seat')!r}")
            if rule.get("track") not in TRACK_VALUES:
                errors.append(f"{rp}.track: invalid track {rule.get('track')!r}")
            if rule.get("status") not in RULE_STATUSES:
                errors.append(f"{rp}.status: invalid rule status {rule.get('status')!r}")
    return errors


def _validate_capabilities(doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if not isinstance(doc.get("capabilities"), list):
        return ["psf-capabilities-v1: 'capabilities' must be a list"]
    seen: set[str] = set()
    for i, cap in enumerate(doc["capabilities"]):
        p = f"capabilities[{i}]"
        if not isinstance(cap, dict):
            errors.append(f"{p}: must be object")
            continue
        _require_keys(
            cap,
            ("id", "title", "description", "track", "seat", "modalities", "primary_observables", "bypass_risks", "theory_ids"),
            p,
            errors,
        )
        cid = cap.get("id")
        if _is_nonempty_str(cid):
            if cid in seen:
                errors.append(f"{p}.id: duplicate capability id {cid!r}")
            seen.add(cid)
        elif "id" in cap:
            errors.append(f"{p}.id: must be non-empty string")
        if cap.get("track") not in TRACK_VALUES:
            errors.append(f"{p}.track: invalid track {cap.get('track')!r}")
        if cap.get("seat") not in ALL_SEATS:
            errors.append(f"{p}.seat: invalid seat {cap.get('seat')!r}")
        for list_field in ("modalities", "primary_observables", "bypass_risks"):
            if list_field in cap and not _is_str_list(cap[list_field], allow_empty=False):
                errors.append(f"{p}.{list_field}: must be non-empty list of strings")
        if "theory_ids" in cap and not _is_str_list(cap["theory_ids"], allow_empty=True):
            errors.append(f"{p}.theory_ids: must be list of strings")
    return errors


def _validate_probe(doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    _require_keys(
        doc,
        ("probe_id", "title", "track", "seat", "suite", "code_ref", "isolates", "exercises"),
        "psf-probe-v1",
        errors,
    )
    if doc.get("track") not in TRACK_VALUES:
        errors.append(f"psf-probe-v1.track: invalid track {doc.get('track')!r}")
    if doc.get("seat") not in ALL_SEATS:
        errors.append(f"psf-probe-v1.seat: invalid seat {doc.get('seat')!r}")
    if doc.get("suite") not in ("active", "diagnostic"):
        errors.append("psf-probe-v1.suite: must be 'active' or 'diagnostic'")
    if "code_ref" in doc:
        if isinstance(doc["code_ref"], str):
            if not doc["code_ref"].strip():
                errors.append("psf-probe-v1.code_ref: must be non-empty")
        else:
            _check_code_ref(doc["code_ref"], "psf-probe-v1.code_ref", errors)
    isolates = doc.get("isolates", [])
    exercises = doc.get("exercises", [])
    if not _is_str_list(isolates, allow_empty=True):
        errors.append("psf-probe-v1.isolates: must be list of capability IDs")
    if not _is_str_list(exercises, allow_empty=True):
        errors.append("psf-probe-v1.exercises: must be list of capability IDs")
    if isinstance(isolates, list) and isinstance(exercises, list):
        overlap = set(isolates) & set(exercises)
        if overlap:
            errors.append(f"psf-probe-v1: isolates and exercises must be disjoint, overlap={sorted(overlap)}")
    witnesses = doc.get("qualification_witnesses", [])
    if not isinstance(witnesses, list):
        errors.append("psf-probe-v1.qualification_witnesses: must be a list")
    else:
        for i, w in enumerate(witnesses):
            wp = f"psf-probe-v1.qualification_witnesses[{i}]"
            if not isinstance(w, dict):
                errors.append(f"{wp}: must be object")
                continue
            _require_keys(
                w,
                ("probe_id", "capability_id", "bound_gates", "oracle_arm", "knockout_arms", "goodhart_attacks", "observer_blinded"),
                wp,
                errors,
            )
            if "bound_gates" in w and not _is_str_list(w["bound_gates"], allow_empty=False):
                errors.append(f"{wp}.bound_gates: must be non-empty list")
            if "knockout_arms" in w and not _is_str_list(w["knockout_arms"], allow_empty=False):
                errors.append(f"{wp}.knockout_arms: must be non-empty list")
            if "goodhart_attacks" in w and not _is_str_list(w["goodhart_attacks"], allow_empty=False):
                errors.append(f"{wp}.goodhart_attacks: must be non-empty list")
            if "observer_blinded" in w and type(w["observer_blinded"]) is not bool:
                errors.append(f"{wp}.observer_blinded: must be bool")
    return errors


def _validate_candidate(doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    _require_keys(
        doc,
        ("candidate_id", "track", "seat", "base_stamp_id", "overrides", "code_ref", "theory_ids", "capability_ids"),
        "psf-candidate-v1",
        errors,
    )
    if doc.get("track") not in TRACK_VALUES:
        errors.append(f"psf-candidate-v1.track: invalid track {doc.get('track')!r}")
    if doc.get("seat") not in ALL_SEATS:
        errors.append(f"psf-candidate-v1.seat: invalid seat {doc.get('seat')!r}")
    if not isinstance(doc.get("overrides"), dict):
        errors.append("psf-candidate-v1.overrides: must be dict")
    if "code_ref" in doc:
        _check_code_ref(doc["code_ref"], "psf-candidate-v1.code_ref", errors)
    for field in ("theory_ids", "capability_ids"):
        if field in doc and not _is_str_list(doc[field], allow_empty=True):
            errors.append(f"psf-candidate-v1.{field}: must be list of strings")
    return errors


def _validate_study(doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    _require_keys(
        doc,
        ("study_id", "track", "evidence_use", "candidate_id", "control_id", "probe_ids", "seeds", "status"),
        "psf-study-v1",
        errors,
    )
    if doc.get("track") not in TRACK_VALUES:
        errors.append(f"psf-study-v1.track: invalid track {doc.get('track')!r}")
    if doc.get("evidence_use") not in EVIDENCE_USE_VALUES:
        errors.append(f"psf-study-v1.evidence_use: invalid evidence_use {doc.get('evidence_use')!r}")
    if not _is_str_list(doc.get("probe_ids"), allow_empty=False):
        errors.append("psf-study-v1.probe_ids: must be non-empty list of probe IDs")
    seeds = doc.get("seeds")
    if not isinstance(seeds, list) or not seeds or not all(_is_int(s) for s in seeds):
        errors.append("psf-study-v1.seeds: must be non-empty list of ints")
    if doc.get("status") not in ("draft", "planned", "running", "completed", "promoted", "aborted"):
        errors.append(f"psf-study-v1.status: invalid status {doc.get('status')!r}")
    return errors


def _validate_receipt(doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    _require_keys(
        doc,
        (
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
        ),
        "psf-receipt-v1",
        errors,
    )
    if "attempt_id" in doc and not _is_nonempty_str(doc["attempt_id"]):
        errors.append("psf-receipt-v1.attempt_id: must be non-empty string")
    if doc.get("track") not in TRACK_VALUES:
        errors.append(f"psf-receipt-v1.track: invalid track {doc.get('track')!r}")
    if doc.get("stage") not in STAGE_VALUES:
        errors.append(f"psf-receipt-v1.stage: invalid stage {doc.get('stage')!r}")
    if doc.get("evidence_use") not in EVIDENCE_USE_VALUES:
        errors.append(f"psf-receipt-v1.evidence_use: invalid evidence_use {doc.get('evidence_use')!r}")
    if "compat_key" in doc and not _is_sha_ref(doc["compat_key"]):
        errors.append("psf-receipt-v1.compat_key: invalid SHA-256 ref")
    if "log_sha256" in doc and not _is_sha_ref(doc["log_sha256"]):
        errors.append("psf-receipt-v1.log_sha256: invalid SHA-256 ref")
    if "command_argv" in doc and not _is_str_list(doc["command_argv"], allow_empty=False):
        errors.append("psf-receipt-v1.command_argv: must be non-empty list of strings")

    prov = doc.get("provenance")
    if isinstance(prov, dict):
        _require_keys(prov, ("core_sha", "particlegan", "runtime"), "psf-receipt-v1.provenance", errors)
        pg = prov.get("particlegan")
        if isinstance(pg, dict):
            _require_keys(pg, ("version", "preset", "sources_sha256"), "psf-receipt-v1.provenance.particlegan", errors)
            if "sources_sha256" in pg and not _is_sha_ref(pg["sources_sha256"]):
                errors.append("psf-receipt-v1.provenance.particlegan.sources_sha256: invalid SHA-256")
        else:
            errors.append("psf-receipt-v1.provenance.particlegan: must be object")
        if "runtime" in prov and not isinstance(prov["runtime"], dict):
            errors.append("psf-receipt-v1.provenance.runtime: must be object")
    elif "provenance" in doc:
        errors.append("psf-receipt-v1.provenance: must be object")

    arts = doc.get("artifacts")
    if isinstance(arts, dict):
        for role, val in arts.items():
            if isinstance(val, dict):
                _check_file_record(val, f"psf-receipt-v1.artifacts.{role}", errors)
            elif not _is_sha_ref(val):
                errors.append(f"psf-receipt-v1.artifacts.{role}: must be SHA-256 ref or FileRecord")
    elif "artifacts" in doc:
        errors.append("psf-receipt-v1.artifacts: must be object")

    outcome = doc.get("outcome")
    if isinstance(outcome, dict):
        _require_keys(outcome, ("exec_status", "verdict", "veto_gates", "primary_metric", "unmeasured_cases"), "psf-receipt-v1.outcome", errors)
        if outcome.get("exec_status") not in EXEC_STATUS_VALUES:
            errors.append(f"psf-receipt-v1.outcome.exec_status: invalid {outcome.get('exec_status')!r}")
        if outcome.get("verdict") not in VERDICT_VALUES:
            errors.append(f"psf-receipt-v1.outcome.verdict: invalid {outcome.get('verdict')!r}")
        gates = outcome.get("veto_gates")
        if isinstance(gates, dict):
            for gk, gv in gates.items():
                if gv not in VERDICT_VALUES:
                    errors.append(f"psf-receipt-v1.outcome.veto_gates.{gk}: invalid verdict {gv!r}")
        elif "veto_gates" in outcome:
            errors.append("psf-receipt-v1.outcome.veto_gates: must be object")
        pm = outcome.get("primary_metric")
        if isinstance(pm, dict):
            _require_keys(pm, ("name", "value"), "psf-receipt-v1.outcome.primary_metric", errors)
            for num_k in ("value", "control_value", "paired_delta", "min_margin"):
                if num_k in pm and pm[num_k] is not None and not _is_finite_num(pm[num_k]):
                    errors.append(f"psf-receipt-v1.outcome.primary_metric.{num_k}: must be finite number")
        elif "primary_metric" in outcome and pm is not None:
            errors.append("psf-receipt-v1.outcome.primary_metric: must be object or null")
        if "unmeasured_cases" in outcome and (not _is_int(outcome["unmeasured_cases"]) or outcome["unmeasured_cases"] < 0):
            errors.append("psf-receipt-v1.outcome.unmeasured_cases: must be non-negative int")
        if "interaction_verdict" in outcome and outcome["interaction_verdict"] is not None:
            if outcome["interaction_verdict"] not in INTERACTION_VERDICTS:
                errors.append(f"psf-receipt-v1.outcome.interaction_verdict: invalid {outcome['interaction_verdict']!r}")
    elif "outcome" in doc:
        errors.append("psf-receipt-v1.outcome: must be object")

    cost = doc.get("cost")
    if isinstance(cost, dict):
        if "wall_seconds" not in cost or not _is_finite_num(cost["wall_seconds"]) or cost["wall_seconds"] < 0:
            errors.append("psf-receipt-v1.cost.wall_seconds: must be non-negative finite number")
        for opt_num in ("gpu_seconds", "nvml_dynamic_joules", "usd_spent"):
            if opt_num in cost and cost[opt_num] is not None:
                if not _is_finite_num(cost[opt_num]) or cost[opt_num] < 0:
                    errors.append(f"psf-receipt-v1.cost.{opt_num}: must be non-negative finite number")
        for opt_int in ("judge_calls", "judge_cache_hits"):
            if opt_int in cost and cost[opt_int] is not None:
                if not _is_int(cost[opt_int]) or cost[opt_int] < 0:
                    errors.append(f"psf-receipt-v1.cost.{opt_int}: must be non-negative int")
    elif "cost" in doc:
        errors.append("psf-receipt-v1.cost: must be object")

    if "chain" in doc and doc["chain"] is not None:
        if not isinstance(doc["chain"], dict) or not _is_str_list(doc["chain"].get("depends_on", []), allow_empty=True):
            errors.append("psf-receipt-v1.chain: must be object with depends_on list")
    return errors


def _validate_readout(doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    _require_keys(
        doc,
        (
            "readout_id",
            "study_id",
            "track",
            "evidence_use",
            "candidate_id",
            "control_id",
            "cohort",
            "attempt_hashes",
            "verdict",
            "summary",
            "created_at",
        ),
        "psf-readout-v1",
        errors,
    )
    if doc.get("track") not in TRACK_VALUES:
        errors.append(f"psf-readout-v1.track: invalid track {doc.get('track')!r}")
    if doc.get("evidence_use") not in EVIDENCE_USE_VALUES:
        errors.append(f"psf-readout-v1.evidence_use: invalid evidence_use {doc.get('evidence_use')!r}")
    if doc.get("verdict") not in VERDICT_VALUES:
        errors.append(f"psf-readout-v1.verdict: invalid verdict {doc.get('verdict')!r}")
    ah = doc.get("attempt_hashes")
    if not isinstance(ah, dict) or not ah:
        errors.append("psf-readout-v1.attempt_hashes: must be non-empty {attempt_id: sha256} map")
    else:
        for aid, digest in ah.items():
            if not _is_nonempty_str(aid) or not _is_sha_ref(digest):
                errors.append(f"psf-readout-v1.attempt_hashes[{aid!r}]: invalid SHA-256")
    cohort = doc.get("cohort")
    if isinstance(cohort, dict):
        _require_keys(
            cohort,
            ("track", "modality", "product", "model_rev", "concept", "budget_updates", "particlegan_release", "metric_version", "judge_id"),
            "psf-readout-v1.cohort",
            errors,
        )
    elif "cohort" in doc:
        errors.append("psf-readout-v1.cohort: must be object")
    summary = doc.get("summary")
    if isinstance(summary, dict):
        _require_keys(summary, ("seeds_total", "seeds_passed", "unmeasured_cases", "primary_metric"), "psf-readout-v1.summary", errors)
    elif "summary" in doc:
        errors.append("psf-readout-v1.summary: must be object")
    if "interaction_verdict" in doc and doc["interaction_verdict"] is not None:
        if doc["interaction_verdict"] not in INTERACTION_VERDICTS:
            errors.append(f"psf-readout-v1.interaction_verdict: invalid {doc['interaction_verdict']!r}")
    return errors


def _validate_budget_ledger(doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    _require_keys(doc, ("scope", "caps", "accounting", "reservations"), "psf-budget-ledger-v1", errors)
    caps = doc.get("caps")
    if isinstance(caps, dict):
        _require_keys(caps, ("usd_limit", "max_judge_calls", "gpu_seconds_limit"), "psf-budget-ledger-v1.caps", errors)
        for k in ("usd_limit", "gpu_seconds_limit"):
            if k in caps and (not _is_finite_num(caps[k]) or caps[k] < 0):
                errors.append(f"psf-budget-ledger-v1.caps.{k}: must be non-negative finite number")
        if "max_judge_calls" in caps and (not _is_int(caps["max_judge_calls"]) or caps["max_judge_calls"] < 0):
            errors.append("psf-budget-ledger-v1.caps.max_judge_calls: must be non-negative int")
    elif "caps" in doc:
        errors.append("psf-budget-ledger-v1.caps: must be object")

    acct = doc.get("accounting")
    if isinstance(acct, dict):
        _require_keys(
            acct,
            ("usd_spent", "usd_reserved", "judge_calls_spent", "judge_calls_reserved", "gpu_seconds_spent"),
            "psf-budget-ledger-v1.accounting",
            errors,
        )
    elif "accounting" in doc:
        errors.append("psf-budget-ledger-v1.accounting: must be object")

    reservations = doc.get("reservations")
    if not isinstance(reservations, list):
        errors.append("psf-budget-ledger-v1.reservations: must be list")
    else:
        for i, res in enumerate(reservations):
            rp = f"psf-budget-ledger-v1.reservations[{i}]"
            if not isinstance(res, dict):
                errors.append(f"{rp}: must be object")
                continue
            _require_keys(res, ("reservation_id", "study_id", "tier", "usd_max", "calls_max", "status", "created_at"), rp, errors)
            if res.get("tier") not in JUDGE_TIERS:
                errors.append(f"{rp}.tier: invalid tier {res.get('tier')!r}")
            if res.get("status") not in ("active", "reconciled", "released", "aborted"):
                errors.append(f"{rp}.status: invalid status {res.get('status')!r}")
    return errors


def _validate_proposal(doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    _require_keys(
        doc,
        ("proposal_id", "title", "theory_id", "capability_id", "track", "seat", "status", "toy_evidence_sha256", "api_diff", "created_at"),
        "psf-proposal-v1",
        errors,
    )
    if doc.get("track") not in TRACK_VALUES:
        errors.append(f"psf-proposal-v1.track: invalid track {doc.get('track')!r}")
    if doc.get("seat") not in ALL_SEATS:
        errors.append(f"psf-proposal-v1.seat: invalid seat {doc.get('seat')!r}")
    if doc.get("status") not in PROPOSAL_STATUSES:
        errors.append(f"psf-proposal-v1.status: invalid status {doc.get('status')!r}")
    if "toy_evidence_sha256" in doc and not _is_sha_ref(doc["toy_evidence_sha256"]):
        errors.append("psf-proposal-v1.toy_evidence_sha256: invalid SHA-256")
    if "api_diff" in doc and not isinstance(doc["api_diff"], dict):
        errors.append("psf-proposal-v1.api_diff: must be object")
    return errors


def _validate_defaults(doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    _require_keys(
        doc,
        ("canonical_branch", "default_stamp", "particlegan", "judges", "cas_policy", "modality_defaults"),
        "psf-defaults-v1",
        errors,
    )
    if doc.get("canonical_branch") != "develop":
        errors.append(f"psf-defaults-v1.canonical_branch: expected 'develop', got {doc.get('canonical_branch')!r}")
    pg = doc.get("particlegan")
    if isinstance(pg, dict):
        _require_keys(pg, ("version", "preset", "sources_sha256"), "psf-defaults-v1.particlegan", errors)
        if "sources_sha256" in pg and not _is_sha_ref(pg["sources_sha256"]):
            errors.append("psf-defaults-v1.particlegan.sources_sha256: invalid SHA-256")
    elif "particlegan" in doc:
        errors.append("psf-defaults-v1.particlegan: must be object")
    judges = doc.get("judges")
    if not isinstance(judges, dict) or not judges:
        errors.append("psf-defaults-v1.judges: must be non-empty judge cohort map")
    cas = doc.get("cas_policy")
    if isinstance(cas, dict):
        _require_keys(cas, ("local_env_var", "layout", "hf_mirror", "fail_closed_missing"), "psf-defaults-v1.cas_policy", errors)
    elif "cas_policy" in doc:
        errors.append("psf-defaults-v1.cas_policy: must be object")
    if not isinstance(doc.get("modality_defaults"), dict):
        errors.append("psf-defaults-v1.modality_defaults: must be object")
    cp = doc.get("compute_policy")
    if cp is not None:
        if not isinstance(cp, dict):
            errors.append("psf-defaults-v1.compute_policy: must be object")
        else:
            if "local_gpus_enabled" in cp and type(cp["local_gpus_enabled"]) is not bool:
                errors.append("psf-defaults-v1.compute_policy.local_gpus_enabled: must be bool")
            if "default_gpu_backend" in cp and cp["default_gpu_backend"] not in ("colab", "local-cpu", "local-gpu"):
                errors.append("psf-defaults-v1.compute_policy.default_gpu_backend: invalid backend")
    return errors


def _validate_publication(doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    _require_keys(
        doc,
        ("dataset_repo", "space_repo", "hf_revision", "published_at", "files", "core_sha"),
        "psf-publication-v1",
        errors,
    )
    ds = doc.get("dataset_repo")
    if "dataset_repo" in doc and (not _is_nonempty_str(ds) or not HF_REPO_ID_RE.fullmatch(ds) or ".." in ds):
        errors.append(f"psf-publication-v1.dataset_repo: invalid HF repo id {ds!r}")
    sp = doc.get("space_repo")
    if sp is not None and (not _is_nonempty_str(sp) or not HF_REPO_ID_RE.fullmatch(sp) or ".." in sp):
        errors.append(f"psf-publication-v1.space_repo: invalid HF repo id {sp!r}")
    dry_run = doc.get("dry_run", False)
    if "dry_run" in doc and type(dry_run) is not bool:
        errors.append("psf-publication-v1.dry_run: must be bool")
    rev = doc.get("hf_revision")
    if rev is None:
        if not dry_run:
            errors.append("psf-publication-v1.hf_revision: must be 40-char hex SHA when dry_run is false")
    elif not isinstance(rev, str) or not HF_COMMIT_SHA_RE.fullmatch(rev):
        errors.append(f"psf-publication-v1.hf_revision: expected 40-char lowercase hex SHA, got {rev!r}")
    if "published_at" in doc and not _is_nonempty_str(doc["published_at"]):
        errors.append("psf-publication-v1.published_at: must be non-empty ISO timestamp")
    core_sha = doc.get("core_sha")
    if "core_sha" in doc and (not isinstance(core_sha, str) or not GIT_SHA_RE.fullmatch(core_sha)):
        errors.append(f"psf-publication-v1.core_sha: must be 7..40 lowercase hex git SHA, got {core_sha!r}")
    files = doc.get("files")
    if isinstance(files, dict):
        if not files:
            errors.append("psf-publication-v1.files: must be non-empty manifest")
        for rel_path, meta in files.items():
            if not _is_nonempty_str(rel_path) or rel_path.startswith("/") or "\\" in rel_path or ".." in rel_path.split("/"):
                errors.append(f"psf-publication-v1.files[{rel_path!r}]: unsafe relative path")
            if not isinstance(meta, dict):
                errors.append(f"psf-publication-v1.files[{rel_path!r}]: entry must be object")
                continue
            _require_keys(meta, ("sha256", "bytes"), f"psf-publication-v1.files[{rel_path!r}]", errors)
            if "sha256" in meta and not _is_sha_ref(meta["sha256"]):
                errors.append(f"psf-publication-v1.files[{rel_path!r}].sha256: invalid SHA-256")
            if "bytes" in meta and (not _is_int(meta["bytes"]) or meta["bytes"] < 0):
                errors.append(f"psf-publication-v1.files[{rel_path!r}].bytes: must be non-negative int")
    elif "files" in doc:
        errors.append("psf-publication-v1.files: must be object")
    return errors


def _make_artifact_validator(
    schema_name: str,
    stage: str,
    extra_keys: tuple[str, ...],
) -> Callable[[dict[str, Any]], list[str]]:
    def _validate(doc: dict[str, Any]) -> list[str]:
        errors: list[str] = []
        _require_keys(doc, ("artifact_id", "stage", "compat_key", "file", *extra_keys), schema_name, errors)
        if doc.get("stage") != stage:
            errors.append(f"{schema_name}.stage: expected {stage!r}, got {doc.get('stage')!r}")
        if "compat_key" in doc and not _is_sha_ref(doc["compat_key"]):
            errors.append(f"{schema_name}.compat_key: invalid SHA-256")
        if "file" in doc:
            _check_file_record(doc["file"], f"{schema_name}.file", errors)
        if "upstream_artifacts" in doc:
            ua = doc["upstream_artifacts"]
            if not isinstance(ua, dict) or not all(_is_nonempty_str(k) and _is_sha_ref(v) for k, v in ua.items()):
                errors.append(f"{schema_name}.upstream_artifacts: must be {{role: sha256}} map")
        return errors

    return _validate


SCHEMA_VALIDATORS: dict[str, Callable[[dict[str, Any]], list[str]]] = {
    "psf-theories-v1": _validate_theories,
    "psf-capabilities-v1": _validate_capabilities,
    "psf-probe-v1": _validate_probe,
    "psf-candidate-v1": _validate_candidate,
    "psf-study-v1": _validate_study,
    "psf-receipt-v1": _validate_receipt,
    "psf-readout-v1": _validate_readout,
    "psf-budget-ledger-v1": _validate_budget_ledger,
    "psf-proposal-v1": _validate_proposal,
    "psf-defaults-v1": _validate_defaults,
    "psf-publication-v1": _validate_publication,
    "psf-teacher-pool-v1": _make_artifact_validator("psf-teacher-pool-v1", "collect", ("request_scope_id", "admitted_count")),
    "psf-teacher-cache-v1": _make_artifact_validator("psf-teacher-cache-v1", "freeze", ("teacher_count", "response_domain")),
    "psf-checkpoint-full-v1": _make_artifact_validator("psf-checkpoint-full-v1", "train", ("completed_updates", "rng_streams")),
    "psf-adapter-raw-v1": _make_artifact_validator("psf-adapter-raw-v1", "train", ("ema_decay", "formulation_stamp")),
    "psf-inference-profile-v1": _make_artifact_validator("psf-inference-profile-v1", "calibrate", ("alpha", "schedule_profile")),
    "psf-render-bundle-v1": _make_artifact_validator("psf-render-bundle-v1", "render", ("split_id", "shared_off_sha256")),
    "psf-judge-cache-v1": _make_artifact_validator("psf-judge-cache-v1", "judge", ("judge_id", "rubric_sha256", "tier")),
}


def validate_document(doc: Any, expected_schema: str | None = None) -> list[str]:
    """Validate *doc* against its declared (or *expected_schema*) Forge v1 schema."""
    if not isinstance(doc, dict):
        return [f"document must be a JSON object, got {type(doc).__name__}"]
    schema = doc.get("schema")
    if not isinstance(schema, str):
        return ["missing or non-string 'schema' field"]
    if expected_schema is not None and schema != expected_schema:
        return [f"schema mismatch: expected {expected_schema!r}, got {schema!r}"]
    validator = SCHEMA_VALIDATORS.get(schema)
    if validator is None:
        return [f"unknown Forge schema {schema!r}; known: {sorted(KNOWN_SCHEMAS)}"]
    # Also enforce finite JSON serializability globally.
    try:
        canonical_json(doc)
    except (TypeError, ValueError) as exc:
        return [f"{schema}: non-canonical or non-finite value: {exc}"]
    errors = validator(doc)
    if schema == "psf-adapter-raw-v1" and doc.get("ema_decay") is not None:
        errors.append("psf-adapter-raw-v1.ema_decay: must be null (RAW weights only, no EMA)")
    return errors


def require_valid_document(doc: Any, expected_schema: str | None = None) -> dict[str, Any]:
    """Validate *doc* and raise :class:`SchemaValidationError` on any error."""
    errors = validate_document(doc, expected_schema=expected_schema)
    if errors:
        raise SchemaValidationError("; ".join(errors), errors=errors)
    return doc
