"""Typed CapabilityProposal lifecycle (`propose`/`approve`) and PR `intake check`."""

from __future__ import annotations

import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from .boundary import BoundaryViolation, _scan_parameter_search_json, _scan_python_ast
from .capabilities import CapabilityRegistry
from .schemas import (
    atomic_write_json,
    format_sha256,
    load_json_strict,
    require_valid_document,
    validate_document,
)
from .theories import TheoryRegistry

INCOMING_DIR_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})-([a-z0-9]+(?:-[a-z0-9]+)*)$")
REQUIRED_PR_FIELDS = ("claim", "verdict", "seat", "admissibility")


def create_proposal(
    repo_root: str | Path,
    *,
    proposal_id: str,
    title: str,
    theory_id: str,
    capability_id: str,
    track: str,
    seat: str,
    toy_evidence_sha256: str,
    api_diff: dict[str, Any],
    summary: str = "",
) -> tuple[Path, dict[str, Any]]:
    """Create a validated ``psf-proposal-v1`` under ``research/proposals/``."""
    root = Path(repo_root).resolve()
    theories = TheoryRegistry.load(root / "research" / "registry" / "theories.json")
    capabilities = CapabilityRegistry.load(root / "research" / "registry" / "capabilities.json")
    if theories.get(theory_id) is None:
        raise KeyError(f"unknown theory_id {theory_id!r}")
    if capabilities.get(capability_id) is None:
        raise KeyError(f"unknown capability_id {capability_id!r}")

    doc: dict[str, Any] = {
        "schema": "psf-proposal-v1",
        "proposal_id": proposal_id,
        "title": title,
        "theory_id": theory_id,
        "capability_id": capability_id,
        "track": track,
        "seat": seat,
        "status": "proposed",
        "toy_evidence_sha256": format_sha256(toy_evidence_sha256),
        "api_diff": api_diff,
        "summary": summary,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    require_valid_document(doc, expected_schema="psf-proposal-v1")
    out_path = root / "research" / "proposals" / f"{proposal_id}.json"
    atomic_write_json(out_path, doc)
    return out_path, doc


def approve_proposals(
    repo_root: str | Path,
    proposal_ids: list[str],
    *,
    approved_by: str,
) -> list[dict[str, Any]]:
    """Approve one or more ``psf-proposal-v1`` records for core-builder execution."""
    if not approved_by.strip():
        raise ValueError("approved_by must be non-empty")
    root = Path(repo_root).resolve()
    approved: list[dict[str, Any]] = []
    now = datetime.now(timezone.utc).isoformat()
    for pid in proposal_ids:
        path = root / "research" / "proposals" / f"{pid}.json"
        if not path.is_file():
            raise FileNotFoundError(f"proposal not found: {path}")
        doc = require_valid_document(load_json_strict(path), expected_schema="psf-proposal-v1")
        if doc["status"] not in ("proposed", "approved"):
            raise ValueError(f"proposal {pid!r} cannot be approved from status={doc['status']!r}")
        doc["status"] = "approved"
        doc["approved_by"] = approved_by.strip()
        doc["approved_at"] = now
        require_valid_document(doc, expected_schema="psf-proposal-v1")
        atomic_write_json(path, doc)
        approved.append(doc)
    return approved


def check_intake(
    repo_root: str | Path,
    *,
    incoming_dir: str | Path | None = None,
    target_branch: str = "develop",
    pr_body: str | None = None,
) -> dict[str, Any]:
    """Validate a paper-test intake directory and PR opening fields against ``develop`` contract."""
    root = Path(repo_root).resolve()
    errors: list[str] = []
    warnings: list[str] = []

    if target_branch != "develop":
        errors.append(f"PR target branch must be 'develop', got {target_branch!r}")

    if pr_body is not None:
        lines = [ln.strip() for ln in pr_body.splitlines() if ln.strip()][:8]
        joined = "\n".join(lines).lower()
        for field in REQUIRED_PR_FIELDS:
            if f"{field}:" not in joined:
                errors.append(f"PR body opening lines missing required field '{field}:'")

    checked_dirs: list[str] = []
    dirs_to_check: list[Path] = []
    if incoming_dir is not None:
        p = Path(incoming_dir)
        dirs_to_check.append(p if p.is_absolute() else (root / p))
    else:
        inc_root = root / "research" / "incoming"
        if inc_root.is_dir():
            dirs_to_check = [d for d in sorted(inc_root.iterdir()) if d.is_dir()]

    for dpath in dirs_to_check:
        name = dpath.name
        checked_dirs.append(name)
        match = INCOMING_DIR_RE.fullmatch(name)
        if not match:
            errors.append(f"incoming directory {name!r} does not match YYYYMMDD-lowercase-slug")
            continue
        yr, mo, dy, slug = int(match.group(1)), int(match.group(2)), int(match.group(3)), match.group(4)
        try:
            date(yr, mo, dy)
        except ValueError:
            errors.append(f"incoming directory {name!r} has invalid calendar date")
            continue

        expected_test = dpath / f"test_{slug.replace('-', '_')}.py"
        if not expected_test.is_file():
            errors.append(f"{name}: missing required test file {expected_test.name}")
        else:
            src = expected_test.read_text(encoding="utf-8")
            if "pytest.mark.research" not in src:
                errors.append(f"{name}/{expected_test.name}: missing `pytest.mark.research` marker")
            violations: list[BoundaryViolation] = _scan_python_ast(expected_test, root)
            for v in violations:
                errors.append(f"{v.path}:{v.line}: boundary violation ({v.rule}): {v.detail}")

        entry_path = dpath / "entry.json"
        if not entry_path.is_file():
            errors.append(f"{name}: missing required entry.json")
        else:
            try:
                entry = load_json_strict(entry_path)
            except Exception as exc:
                errors.append(f"{name}/entry.json: invalid JSON: {exc}")
            else:
                if not isinstance(entry, dict):
                    errors.append(f"{name}/entry.json: must be a JSON object")
                else:
                    expected_id = f"incoming-{name}"
                    if entry.get("id") != expected_id:
                        errors.append(f"{name}/entry.json: id must be {expected_id!r}, got {entry.get('id')!r}")
                    if entry.get("workstream") != "incoming":
                        errors.append(f"{name}/entry.json: workstream must be 'incoming'")
                    if entry.get("pr_action") != "none":
                        errors.append(f"{name}/entry.json: pr_action must be 'none'")

        receipts = sorted(dpath.glob("receipt*.json"))
        if not receipts:
            errors.append(f"{name}: missing required receipt*.json")
        else:
            for rpath in receipts:
                try:
                    rdoc = load_json_strict(rpath)
                except Exception as exc:
                    errors.append(f"{name}/{rpath.name}: invalid JSON: {exc}")
                    continue
                if isinstance(rdoc, dict) and rdoc.get("schema") == "psf-receipt-v1":
                    for err in validate_document(rdoc, expected_schema="psf-receipt-v1"):
                        errors.append(f"{name}/{rpath.name}: {err}")
                elif isinstance(rdoc, dict):
                    for req in ("kind", "command", "exit_code", "started_at", "wall_seconds", "log_sha256"):
                        if req not in rdoc:
                            errors.append(f"{name}/{rpath.name}: missing required receipt field {req!r}")
                else:
                    errors.append(f"{name}/{rpath.name}: receipt must be a JSON object")

        for jpath in sorted(dpath.glob("*.json")):
            if jpath.name != "entry.json" and not jpath.name.startswith("receipt"):
                for v in _scan_parameter_search_json(jpath, root):
                    errors.append(f"{v.path}:{v.line}: boundary violation ({v.rule}): {v.detail}")

    if not dirs_to_check:
        warnings.append("no incoming paper-test directories found under research/incoming/")

    return {
        "ok": not errors,
        "target_branch": target_branch,
        "checked_directories": checked_dirs,
        "errors": errors,
        "warnings": warnings,
    }
