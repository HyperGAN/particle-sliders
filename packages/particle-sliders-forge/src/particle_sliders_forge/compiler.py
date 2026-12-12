"""Single-ingestion compiler: receipts -> readouts -> leaderboards, matrix, resettlement, and validation."""

from __future__ import annotations

import hashlib
import json
import statistics as st
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .boundary import check_boundary_ast, validate_boundary_registry
from .capabilities import CapabilityRegistry, check_crosswalk, compute_capability_coverage
from .goodhart import paired_summary, selftest as goodhart_selftest
from .probes import ProbeRegistry, verify_probe_witnesses
from .promotion import clopper_pearson_ci
from .schemas import (
    atomic_write_json,
    canonical_json,
    format_sha256,
    load_json_strict,
    parse_sha256_ref,
    require_valid_document,
    sha256_canonical,
    validate_document,
)
from .theories import TheoryRegistry

MAX_EVIDENCE_JSON_BYTES = 256 * 1024
MAX_FORGE_SRC_LOC = 8000
FORBIDDEN_COMMITTED_EXTENSIONS = frozenset({
    ".pt",
    ".pth",
    ".safetensors",
    ".ckpt",
    ".bin",
    ".png",
    ".jpg",
    ".jpeg",
    ".wav",
    ".flac",
    ".mp4",
    ".sqlite",
    ".db",
})


def _load_engine_release_digest(repo_root: Path) -> dict[str, Any] | None:
    rel_path = repo_root / "packages" / "particle-sliders-core" / "src" / "particle_sliders" / "engine_release.json"
    if not rel_path.is_file():
        return None
    doc = load_json_strict(rel_path)
    py_sources = doc.get("python_sources", {})
    # Matches hypergan.backend.sources_sha256() byte-for-byte.
    digest = hashlib.sha256(json.dumps(py_sources, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "version": str(doc.get("version", "")),
        "source_commit": str(doc.get("source_commit", "")),
        "source_tag": str(doc.get("source_tag", "")),
        "sources_sha256": format_sha256(digest),
        "wheel_sha256": str(doc.get("wheel_sha256", "")),
    }


def _collect_json_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.rglob("*.json") if p.is_file())


def load_repo_evidence(repo_root: str | Path) -> dict[str, Any]:
    """Load all registries, defaults, receipts, readouts, studies, and proposals."""
    root = Path(repo_root).resolve()
    reg_dir = root / "research" / "registry"
    theories = TheoryRegistry.load(reg_dir / "theories.json")
    capabilities = CapabilityRegistry.load(reg_dir / "capabilities.json")
    probes = ProbeRegistry.load_dir(reg_dir / "probes")
    defaults = require_valid_document(
        load_json_strict(root / "research" / "selections" / "defaults.json"),
        expected_schema="psf-defaults-v1",
    )

    receipts: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in _collect_json_files(root / "research" / "evidence" / "receipts"):
        doc = load_json_strict(path)
        aid = str(doc.get("attempt_id", path.stem))
        receipts[aid] = (path, doc)

    readouts: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in _collect_json_files(root / "research" / "evidence" / "readouts"):
        doc = load_json_strict(path)
        rid = str(doc.get("readout_id", path.stem))
        readouts[rid] = (path, doc)

    studies: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in _collect_json_files(root / "research" / "evidence" / "studies"):
        doc = load_json_strict(path)
        sid = str(doc.get("study_id", path.stem))
        studies[sid] = (path, doc)

    proposals: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in _collect_json_files(root / "research" / "proposals"):
        doc = load_json_strict(path)
        pid = str(doc.get("proposal_id", path.stem))
        proposals[pid] = (path, doc)

    publications: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in _collect_json_files(root / "research" / "evidence" / "publications"):
        doc = load_json_strict(path)
        publications[path.stem] = (path, doc)

    return {
        "root": root,
        "theories": theories,
        "capabilities": capabilities,
        "probes": probes,
        "defaults": defaults,
        "receipts": receipts,
        "readouts": readouts,
        "studies": studies,
        "proposals": proposals,
        "publications": publications,
        "engine_release": _load_engine_release_digest(root),
    }


def check_repo_bloat(repo_root: str | Path) -> list[str]:
    """Enforce zero committed reproduction trees, bulk media, sqlite DBs, or LOC bloat."""
    root = Path(repo_root).resolve()
    errors: list[str] = []

    for sub in ("research/evidence", "research/leaderboards", "research/registry", "research/proposals", "research/selections"):
        base = root / sub
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            if p.suffix.lower() == ".py":
                errors.append(f"bloat violation: committed Python file inside {sub}/ ({rel})")
            if p.suffix.lower() in FORBIDDEN_COMMITTED_EXTENSIONS:
                errors.append(f"bloat violation: committed binary/media/db file ({rel})")
            if p.stat().st_size > MAX_EVIDENCE_JSON_BYTES:
                errors.append(
                    f"bloat violation: {rel} is {p.stat().st_size} bytes (> {MAX_EVIDENCE_JSON_BYTES} byte limit)"
                )

    forge_src = root / "packages" / "particle-sliders-forge" / "src"
    if forge_src.is_dir():
        loc = sum(
            len(p.read_text(encoding="utf-8").splitlines())
            for p in forge_src.rglob("*.py")
            if "__pycache__" not in p.parts
        )
        if loc >= MAX_FORGE_SRC_LOC:
            errors.append(f"bloat violation: particle-sliders-forge src LOC={loc} exceeds <{MAX_FORGE_SRC_LOC} budget")

    return errors


def validate_repo(
    repo_root: str | Path,
    *,
    strict: bool = True,
    bloat_check: bool = False,
    check_probe_files: bool = True,
    check_boundary: bool = True,
) -> dict[str, Any]:
    """Validate schemas, ownership boundaries, FKs, witnesses, worktrees, and bloat."""
    root = Path(repo_root).resolve()
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Refuse in-repo worktrees/ directory.
    if (root / "worktrees").exists():
        errors.append("repo hygiene violation: in-repo './worktrees' directory exists; move worktrees outside repo root")

    # 2. Import-time boundary registry + AST/JSON formulation scanner.
    validate_boundary_registry()
    if check_boundary:
        for v in check_boundary_ast(root):
            errors.append(f"boundary violation {v.path}:{v.line} [{v.rule}]: {v.detail}")

    # 3. Registries, bleed guard, crosswalk, witnesses, Goodhart selftest.
    try:
        data = load_repo_evidence(root)
    except Exception as exc:
        return {"ok": False, "errors": [*errors, f"failed loading repo evidence: {exc}"], "warnings": warnings}

    theories: TheoryRegistry = data["theories"]
    capabilities: CapabilityRegistry = data["capabilities"]
    probes: ProbeRegistry = data["probes"]
    defaults: dict[str, Any] = data["defaults"]
    receipts = data["receipts"]
    readouts = data["readouts"]
    studies = data["studies"]
    proposals = data["proposals"]
    publications = data.get("publications", {})

    errors.extend(check_crosswalk(theories, capabilities, probes.probes.values()))
    verified_pairs, w_errors, w_warnings = verify_probe_witnesses(
        probes,
        repo_root=root,
        require_witness=strict,
        check_files=check_probe_files and strict,
    )
    errors.extend(w_errors)
    warnings.extend(w_warnings)

    try:
        goodhart_selftest()
    except AssertionError as exc:
        errors.append(f"goodhart selftest failed: {exc}")

    # 4. Schema + FK + chain integrity across receipts, readouts, studies, proposals.
    known_ids = set(receipts) | set(readouts) | set(studies) | set(proposals)

    for aid, (path, doc) in sorted(receipts.items()):
        rel = path.relative_to(root).as_posix()
        for err in validate_document(doc, expected_schema="psf-receipt-v1"):
            errors.append(f"{rel}: {err}")
        chain = doc.get("chain") or {}
        for dep in chain.get("depends_on", []):
            if dep not in known_ids:
                errors.append(f"{rel}: dangling chain.depends_on reference {dep!r}")
        for cid in doc.get("capability_ids", []):
            if cid not in capabilities.capabilities:
                errors.append(f"{rel}: unknown capability_id {cid!r}")
        for tid in doc.get("theory_ids", []):
            if tid not in theories.theories:
                errors.append(f"{rel}: unknown theory_id {tid!r}")
        pid = doc.get("probe_id")
        if pid is not None and pid not in probes.probes:
            errors.append(f"{rel}: unknown probe_id {pid!r}")

    for rid, (path, doc) in sorted(readouts.items()):
        rel = path.relative_to(root).as_posix()
        for err in validate_document(doc, expected_schema="psf-readout-v1"):
            errors.append(f"{rel}: {err}")
        for aid, expected_hash in doc.get("attempt_hashes", {}).items():
            if aid not in receipts:
                errors.append(f"{rel}: readout references missing receipt attempt_id {aid!r}")
                continue
            _, rdoc = receipts[aid]
            actual_hash = sha256_canonical(rdoc)
            try:
                want_hex = parse_sha256_ref(expected_hash)
            except Exception:
                want_hex = ""
            if actual_hash != want_hex:
                errors.append(
                    f"{rel}: receipt hash mismatch for {aid!r}: expected {want_hex}, actual {actual_hash}"
                )
        for tid in doc.get("theory_ids", []):
            if tid not in theories.theories:
                errors.append(f"{rel}: unknown theory_id {tid!r}")
        for cid in doc.get("capability_ids", []):
            if cid not in capabilities.capabilities:
                errors.append(f"{rel}: unknown capability_id {cid!r}")

    for sid, (path, doc) in sorted(studies.items()):
        rel = path.relative_to(root).as_posix()
        for err in validate_document(doc, expected_schema="psf-study-v1"):
            errors.append(f"{rel}: {err}")
        for pid in doc.get("probe_ids", []):
            if pid not in probes.probes:
                errors.append(f"{rel}: unknown probe_id {pid!r}")

    for pid, (path, doc) in sorted(proposals.items()):
        rel = path.relative_to(root).as_posix()
        for err in validate_document(doc, expected_schema="psf-proposal-v1"):
            errors.append(f"{rel}: {err}")
        if doc.get("theory_id") not in theories.theories:
            errors.append(f"{rel}: unknown theory_id {doc.get('theory_id')!r}")
        if doc.get("capability_id") not in capabilities.capabilities:
            errors.append(f"{rel}: unknown capability_id {doc.get('capability_id')!r}")

    for _, (path, doc) in sorted(publications.items()):
        rel = path.relative_to(root).as_posix()
        for err in validate_document(doc, expected_schema="psf-publication-v1"):
            errors.append(f"{rel}: {err}")

    # Verify defaults.json readout FKs (single-ingestion invariant!)
    for mod, entry in sorted(defaults.get("modality_defaults", {}).items()):
        if isinstance(entry, dict) and entry.get("readout_id"):
            ref_rid = entry["readout_id"]
            if ref_rid not in readouts:
                errors.append(f"defaults.json modality_defaults[{mod!r}] references missing readout {ref_rid!r}")

    # Verify operational_rules evidence_readouts FKs when present
    for tid, rule in theories.all_rules():
        for ref_rid in rule.evidence_readouts:
            if ref_rid not in readouts:
                errors.append(f"theories.json rule {rule.rule_id!r} ({tid}) references missing readout {ref_rid!r}")

    if bloat_check:
        errors.extend(check_repo_bloat(root))

    coverage = compute_capability_coverage(
        capabilities,
        probes.probes.values(),
        witness_verified_pairs=verified_pairs,
    )
    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "counts": {
            "theories": len(theories.theories),
            "capabilities": len(capabilities.capabilities),
            "probes": len(probes.probes),
            "verified_witnesses": len(verified_pairs),
            "receipts": len(receipts),
            "readouts": len(readouts),
            "studies": len(studies),
            "proposals": len(proposals),
            "publications": len(publications),
        },
        "active_suite_blind_spot_count": coverage["active_suite_blind_spot_count"],
    }


def synthesize_readout(
    *,
    readout_id: str,
    receipt_paths: list[Path],
    modality: str,
    concept: str,
    budget_updates: int,
    metric_version: str = "v1",
    tuning_budget_disclosure: str = "fixed-default",
    holdout_disclosure: str = "disjoint-held-out-seeds",
    interaction_verdict: str | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Synthesize one canonical ``psf-readout-v1`` from committed ``psf-receipt-v1`` files."""
    if not receipt_paths:
        raise ValueError("synthesize_readout requires at least one receipt")
    loaded = [require_valid_document(load_json_strict(p), expected_schema="psf-receipt-v1") for p in receipt_paths]
    first = loaded[0]
    study_id = first["study_id"]
    track = first["track"]
    evidence_use = first["evidence_use"]
    candidate_id = first["candidate_id"]
    control_id = first["control_id"]
    prov0 = first["provenance"]
    pg0 = prov0["particlegan"]
    prod0 = prov0.get("product", {})
    judge_id = first.get("judge_id") or prov0.get("judge_id") or "none"

    attempt_hashes: dict[str, str] = {}
    values: list[float] = []
    deltas: list[float] = []
    controls: list[float] = []
    seeds_passed = 0
    unmeasured_total = 0
    usd_total = 0.0
    gpu_total = 0.0
    wall_total = 0.0
    theory_ids: set[str] = set()
    capability_ids: set[str] = set()
    probe_ids: set[str] = set()

    for rdoc in loaded:
        if rdoc["study_id"] != study_id or rdoc["candidate_id"] != candidate_id or rdoc["track"] != track:
            raise ValueError("all receipts in a readout must share study_id, candidate_id, and track")
        r_judge = rdoc.get("judge_id") or rdoc["provenance"].get("judge_id") or "none"
        if r_judge != judge_id:
            raise ValueError(f"cohort mismatch: cannot mix judge_id {r_judge!r} with {judge_id!r}")
        if rdoc["provenance"]["particlegan"]["version"] != pg0["version"]:
            raise ValueError("cohort mismatch: cannot mix ParticleGAN versions in one readout")

        attempt_hashes[rdoc["attempt_id"]] = format_sha256(sha256_canonical(rdoc))
        out = rdoc["outcome"]
        pm = out["primary_metric"]
        if isinstance(pm, dict):
            values.append(float(pm["value"]))
            if pm.get("control_value") is not None:
                controls.append(float(pm["control_value"]))
            if pm.get("paired_delta") is not None:
                deltas.append(float(pm["paired_delta"]))
        if out["verdict"] == "PASS":
            seeds_passed += 1
        unmeasured_total += int(out["unmeasured_cases"])
        usd_total += float(rdoc["cost"].get("usd_spent", 0.0) or 0.0)
        gpu_total += float(rdoc["cost"].get("gpu_seconds", 0.0) or 0.0)
        wall_total += float(rdoc["cost"].get("wall_seconds", 0.0) or 0.0)
        theory_ids.update(rdoc.get("theory_ids", []))
        capability_ids.update(rdoc.get("capability_ids", []))
        if rdoc.get("probe_id"):
            probe_ids.add(rdoc["probe_id"])

    n = len(loaded)
    any_blocked = any(r["outcome"]["verdict"] == "BLOCKED" for r in loaded)
    any_unmeasured = unmeasured_total > 0 or any(r["outcome"]["verdict"] == "UNMEASURED" for r in loaded)
    if any_blocked:
        verdict = "BLOCKED"
    elif any_unmeasured:
        verdict = "UNMEASURED"
    elif seeds_passed == n:
        verdict = "PASS"
    else:
        verdict = "FAIL"

    pass_ci = clopper_pearson_ci(seeds_passed, n, alpha=0.05)
    pstats = paired_summary(deltas) if deltas else {"mean": 0.0, "sd": 0.0, "sign_agree": 0.0, "sign_p": 1.0}

    pm_name = next(
        (
            r["outcome"]["primary_metric"]["name"]
            for r in loaded
            if isinstance(r["outcome"].get("primary_metric"), dict)
        ),
        None,
    )
    readout: dict[str, Any] = {
        "schema": "psf-readout-v1",
        "readout_id": readout_id,
        "study_id": study_id,
        "track": track,
        "evidence_use": evidence_use,
        "candidate_id": candidate_id,
        "control_id": control_id,
        "cohort": {
            "track": track,
            "modality": modality,
            "product": str(prod0.get("repo", "HyperGAN/particle-sliders")),
            "model_rev": str(prod0.get("model_rev", "core-toy")),
            "concept": concept,
            "budget_updates": int(budget_updates),
            "particlegan_release": f"{pg0['version']}:{pg0['preset']}",
            "metric_version": metric_version,
            "judge_id": judge_id,
        },
        "provenance": {
            "core_sha": prov0["core_sha"],
            "particlegan": dict(pg0),
        },
        "attempt_hashes": attempt_hashes,
        "verdict": verdict,
        "summary": {
            "seeds_total": n,
            "seeds_passed": seeds_passed,
            "seed_pass_ci_95": list(pass_ci),
            "unmeasured_cases": unmeasured_total,
            "primary_metric": (
                {
                    "name": pm_name,
                    "mean": round(st.mean(values), 6),
                    "sd": round(st.stdev(values), 6) if len(values) > 1 else 0.0,
                    "control_mean": round(st.mean(controls), 6) if controls else None,
                    "paired_delta_mean": round(pstats["mean"], 6),
                    "paired_delta_sd": round(pstats["sd"], 6),
                    "sign_p": round(pstats["sign_p"], 6),
                }
                if values and pm_name is not None
                else None
            ),
            "cost_totals": {
                "wall_seconds": round(wall_total, 4),
                "gpu_seconds": round(gpu_total, 4),
                "usd_spent": round(usd_total, 6),
            },
            "tuning_budget_disclosure": tuning_budget_disclosure,
            "holdout_disclosure": holdout_disclosure,
        },
        "theory_ids": sorted(theory_ids),
        "capability_ids": sorted(capability_ids),
        "probe_ids": sorted(probe_ids),
        "created_at": created_at or datetime.now(timezone.utc).isoformat(),
    }
    if interaction_verdict is not None:
        readout["interaction_verdict"] = interaction_verdict
    return require_valid_document(readout, expected_schema="psf-readout-v1")


def detect_resettlement(repo_root: str | Path) -> dict[str, Any]:
    """Compare every committed readout against current pinned ParticleGAN release & defaults."""
    data = load_repo_evidence(repo_root)
    defaults = data["defaults"]
    current_pg = defaults["particlegan"]
    engine_rel = data.get("engine_release")
    current_ver = str(engine_rel["version"] if engine_rel and engine_rel.get("version") else current_pg["version"])
    current_preset = str(current_pg["preset"])
    current_sources = parse_sha256_ref(
        engine_rel["sources_sha256"] if engine_rel and engine_rel.get("sources_sha256") else current_pg["sources_sha256"]
    )

    stale_rows: list[dict[str, Any]] = []
    fresh_rows: list[str] = []

    for rid, (_, rdoc) in sorted(data["readouts"].items()):
        prov_pg = rdoc.get("provenance", {}).get("particlegan", {})
        r_ver = str(prov_pg.get("version", ""))
        r_preset = str(prov_pg.get("preset", ""))
        raw_src = prov_pg.get("sources_sha256", "")
        try:
            r_src = parse_sha256_ref(raw_src)
        except Exception:
            r_src = ""
        reasons: list[str] = []
        if r_ver != current_ver:
            reasons.append(f"particlegan_version {r_ver!r} != {current_ver!r}")
        if r_preset != current_preset:
            reasons.append(f"particlegan_preset {r_preset!r} != {current_preset!r}")
        if r_src != current_sources:
            reasons.append("particlegan_sources_sha256 mismatch")

        if reasons:
            stale_rows.append({
                "readout_id": rid,
                "candidate_id": rdoc["candidate_id"],
                "track": rdoc["track"],
                "cohort": rdoc["cohort"],
                "status": "stale_upstream",
                "reasons": reasons,
                "recommended_command": [
                    "slider-forge",
                    "plan",
                    "--study",
                    f"st_resettle_{rdoc['candidate_id']}",
                    "--candidate",
                    rdoc["candidate_id"],
                ],
            })
        else:
            fresh_rows.append(rid)

    return {
        "schema": "psf-resettlement-plan-v1",
        "current_particlegan": {
            "version": current_ver,
            "preset": current_preset,
            "sources_sha256": format_sha256(current_sources),
        },
        "stale_count": len(stale_rows),
        "fresh_count": len(fresh_rows),
        "stale_readouts": stale_rows,
        "fresh_readout_ids": fresh_rows,
    }


def _render_leaderboard_markdown(track: str, modality: str, cohorts: list[dict[str, Any]]) -> str:
    lines = [
        f"# Leaderboard: `{track}` / `{modality}`",
        "",
        "Generated deterministically by `slider-forge compile` from committed `psf-readout-v1` records.",
        "Denominators are fixed per cohort; `UNMEASURED` is never coerced to `0`.",
        "",
    ]
    for cohort_block in cohorts:
        c = cohort_block["cohort"]
        lines.extend([
            f"## Cohort: `{c['product']}` · `{c['model_rev']}` · `{c['concept']}`",
            "",
            f"- **Updates:** `{c['budget_updates']}` · **ParticleGAN:** `{c['particlegan_release']}` "
            f"· **Judge:** `{c['judge_id']}` · **Metric:** `{c['metric_version']}`",
            f"- **Fixed Seed Denominator:** `{cohort_block['fixed_seed_denominator']}`",
            "",
            "| Candidate | Control | Verdict | Upstream | Seeds (95% CI) | Unmeasured | Primary Mean ± SD | Paired Delta | Interaction | USD | GPU-s |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for row in cohort_block["rows"]:
            pm = row["primary_metric"]
            ci = row["seed_pass_ci_95"]
            seed_txt = f"{row['seeds_passed']}/{row['seeds_total']} [{ci[0]:.2f}, {ci[1]:.2f}]"
            if isinstance(pm, dict):
                pm_txt = f"{pm['mean']:.4f} ± {pm['sd']:.4f}"
                delta = pm.get("paired_delta_mean")
                delta_txt = "n/a" if delta is None else f"{delta:+.4f}"
            else:
                pm_txt = "UNMEASURED"
                delta_txt = "n/a"
            lines.append(
                f"| `{row['candidate_id']}` | `{row['control_id']}` | **{row['verdict']}** | `{row['upstream_status']}` "
                f"| {seed_txt} | {row['unmeasured_cases']} | {pm_txt} "
                f"| {delta_txt} | `{row['interaction_verdict'] or 'n/a'}` "
                f"| ${row['cost_totals']['usd_spent']:.2f} | {row['cost_totals']['gpu_seconds']:.1f} |"
            )
        lines.append("")
    return "\n".join(lines)


def _render_matrix_markdown(matrix_doc: dict[str, Any]) -> str:
    cov = matrix_doc["coverage"]
    lines = [
        "# Capability × Candidate Matrix",
        "",
        f"- **Total Capabilities:** `{cov['total_capabilities']}`",
        f"- **Active-Suite Witnessed Covered:** `{cov['active_suite_covered_count']}/{cov['total_capabilities']}`",
        f"- **Active-Suite Blind Spots:** `{cov['active_suite_blind_spot_count']}`"
        + (f" ({', '.join(cov['active_suite_blind_spots'])})" if cov["active_suite_blind_spots"] else " (none)"),
        "",
        "| Capability | Track | Seat | Active Isolators | Diagnostic Isolators | Status | Verified Candidates |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for row in matrix_doc["rows"]:
        act = ", ".join(f"`{p}`" for p in row["active_isolators"]) or "—"
        diag = ", ".join(f"`{p}`" for p in row["diagnostic_isolators"]) or "—"
        cands = ", ".join(f"`{cid}` ({v})" for cid, v in sorted(row["candidate_verdicts"].items())) or "UNMEASURED"
        lines.append(
            f"| `{row['capability_id']}` | `{row['track']}` | `{row['seat']}` | {act} | {diag} | `{row['status']}` | {cands} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_compiled_outputs(repo_root: str | Path) -> dict[Path, str]:
    """Deterministically materialize all leaderboard, capability-matrix, and resettlement files in memory."""
    root = Path(repo_root).resolve()
    data = load_repo_evidence(root)
    capabilities: CapabilityRegistry = data["capabilities"]
    probes: ProbeRegistry = data["probes"]
    readouts = data["readouts"]

    resettlement = detect_resettlement(root)
    stale_ids = {r["readout_id"] for r in resettlement["stale_readouts"]}

    verified_pairs, _, _ = verify_probe_witnesses(probes, repo_root=root, require_witness=False, check_files=False)
    coverage = compute_capability_coverage(capabilities, probes.probes.values(), witness_verified_pairs=verified_pairs)

    # Group readouts by (track, modality) -> exact cohort tuple
    by_surface: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
    for rid, (_, rdoc) in sorted(readouts.items()):
        c = rdoc["cohort"]
        surface_key = (c["track"], c["modality"])
        cohort_key = canonical_json(c)
        by_surface.setdefault(surface_key, {}).setdefault(cohort_key, []).append(rdoc)

    outputs: dict[Path, str] = {}
    lb_dir = root / "research" / "leaderboards"
    index_surfaces: list[dict[str, Any]] = []

    for (track, modality), cohort_map in sorted(by_surface.items()):
        cohorts_out: list[dict[str, Any]] = []
        for cohort_key in sorted(cohort_map):
            group = cohort_map[cohort_key]
            cohort_obj = group[0]["cohort"]
            fixed_denom = max(int(r["summary"]["seeds_total"]) for r in group)
            rows = []
            for rdoc in sorted(group, key=lambda r: (r["candidate_id"], r["readout_id"])):
                summ = rdoc["summary"]
                rows.append({
                    "readout_id": rdoc["readout_id"],
                    "study_id": rdoc["study_id"],
                    "candidate_id": rdoc["candidate_id"],
                    "control_id": rdoc["control_id"],
                    "evidence_use": rdoc["evidence_use"],
                    "verdict": rdoc["verdict"],
                    "upstream_status": "stale_upstream" if rdoc["readout_id"] in stale_ids else "current",
                    "seeds_passed": summ["seeds_passed"],
                    "seeds_total": summ["seeds_total"],
                    "seed_pass_ci_95": summ.get(
                        "seed_pass_ci_95",
                        list(clopper_pearson_ci(summ["seeds_passed"], summ["seeds_total"])),
                    ),
                    "unmeasured_cases": summ["unmeasured_cases"],
                    "primary_metric": summ["primary_metric"],
                    "interaction_verdict": rdoc.get("interaction_verdict"),
                    "cost_totals": summ.get("cost_totals", {"wall_seconds": 0.0, "gpu_seconds": 0.0, "usd_spent": 0.0}),
                    "tuning_budget_disclosure": summ.get("tuning_budget_disclosure", "undisclosed"),
                    "holdout_disclosure": summ.get("holdout_disclosure", "undisclosed"),
                })
            cohorts_out.append({
                "cohort": cohort_obj,
                "fixed_seed_denominator": fixed_denom,
                "rows": rows,
            })

        slug = f"{track}-{modality}"
        json_doc = {
            "schema": "psf-leaderboard-v1",
            "track": track,
            "modality": modality,
            "cohorts": cohorts_out,
        }
        outputs[lb_dir / f"{slug}.json"] = json.dumps(json_doc, sort_keys=True, indent=2) + "\n"
        outputs[lb_dir / f"{slug}.md"] = _render_leaderboard_markdown(track, modality, cohorts_out)
        index_surfaces.append({
            "slug": slug,
            "track": track,
            "modality": modality,
            "cohort_count": len(cohorts_out),
            "row_count": sum(len(c["rows"]) for c in cohorts_out),
        })

    # Build Capability x Candidate Matrix (ONLY active-suite witnessed isolates fill cells!)
    matrix_rows: list[dict[str, Any]] = []
    for cid in sorted(capabilities.capabilities):
        cap = capabilities.capabilities[cid]
        cov_row = coverage["per_capability"][cid]
        active_isolators = set(cov_row["active_isolators"])
        candidate_verdicts: dict[str, str] = {}
        if active_isolators:
            for _, rdoc in sorted(readouts.values(), key=lambda pair: pair[1]["readout_id"]):
                r_probes = set(rdoc.get("probe_ids", []))
                r_caps = set(rdoc.get("capability_ids", []))
                if (r_probes & active_isolators) and (not r_caps or cid in r_caps):
                    candidate_verdicts[rdoc["candidate_id"]] = rdoc["verdict"]
        matrix_rows.append({
            "capability_id": cid,
            "title": cap.title,
            "track": cap.track,
            "seat": cap.seat,
            "active_isolators": cov_row["active_isolators"],
            "diagnostic_isolators": cov_row["diagnostic_isolators"],
            "exercisers": cov_row["exercisers"],
            "status": cov_row["status"],
            "candidate_verdicts": candidate_verdicts,
        })

    matrix_doc = {
        "schema": "psf-capability-matrix-v1",
        "coverage": coverage,
        "rows": matrix_rows,
    }
    outputs[lb_dir / "capability-matrix.json"] = json.dumps(matrix_doc, sort_keys=True, indent=2) + "\n"
    outputs[lb_dir / "capability-matrix.md"] = _render_matrix_markdown(matrix_doc)

    index_doc = {
        "schema": "psf-leaderboard-index-v1",
        "surfaces": index_surfaces,
        "stale_upstream_count": resettlement["stale_count"],
        "active_suite_blind_spot_count": coverage["active_suite_blind_spot_count"],
    }
    outputs[lb_dir / "index.json"] = json.dumps(index_doc, sort_keys=True, indent=2) + "\n"
    outputs[root / "research" / "evidence" / "resettlement-plan.json"] = (
        json.dumps(resettlement, sort_keys=True, indent=2) + "\n"
    )
    return outputs


def compile_repo(
    repo_root: str | Path,
    *,
    check_only: bool = False,
    rebuild_recall_index: bool = True,
) -> dict[str, Any]:
    """Compile committed evidence into deterministic leaderboards, matrix, resettlement, and recall index."""
    root = Path(repo_root).resolve()
    outputs = build_compiled_outputs(root)

    drifted: list[str] = []
    missing: list[str] = []
    extra: list[str] = []

    lb_dir = root / "research" / "leaderboards"
    expected_lb_files = {p for p in outputs if p.parent == lb_dir}
    if lb_dir.is_dir():
        for existing in sorted(lb_dir.iterdir()):
            if existing.is_file() and existing not in expected_lb_files:
                extra.append(existing.relative_to(root).as_posix())

    for path, content in sorted(outputs.items()):
        rel = path.relative_to(root).as_posix()
        if not path.is_file():
            missing.append(rel)
        elif path.read_text(encoding="utf-8") != content:
            drifted.append(rel)

    if check_only:
        ok = not missing and not drifted and not extra
        return {
            "ok": ok,
            "mode": "check",
            "missing": missing,
            "drifted": drifted,
            "extra": extra,
            "checked_files": len(outputs),
        }

    for path, content in sorted(outputs.items()):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    for rel in extra:
        (root / rel).unlink(missing_ok=True)

    index_stats = None
    if rebuild_recall_index:
        from .recall import build_recall_index

        index_stats = build_recall_index(root)

    return {
        "ok": True,
        "mode": "write",
        "written_files": [p.relative_to(root).as_posix() for p in sorted(outputs)],
        "removed_extra": extra,
        "recall_index": index_stats,
    }


def create_study(
    repo_root: str | Path,
    *,
    study_id: str,
    track: str,
    evidence_use: str,
    candidate_id: str,
    control_id: str,
    probe_ids: list[str],
    seeds: list[int],
    overrides: dict[str, Any] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Create a validated ``psf-study-v1`` descriptor under ``research/evidence/studies/``."""
    root = Path(repo_root).resolve()
    doc = {
        "schema": "psf-study-v1",
        "study_id": study_id,
        "track": track,
        "evidence_use": evidence_use,
        "candidate_id": candidate_id,
        "control_id": control_id,
        "probe_ids": probe_ids,
        "seeds": seeds,
        "overrides": overrides or {},
        "status": "planned",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    require_valid_document(doc, expected_schema="psf-study-v1")
    out = root / "research" / "evidence" / "studies" / f"{study_id}.json"
    atomic_write_json(out, doc)
    return out, doc
