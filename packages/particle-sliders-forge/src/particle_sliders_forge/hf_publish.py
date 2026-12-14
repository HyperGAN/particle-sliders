"""Hugging Face Dataset & Static Space staging, export, and atomic publisher.

Pure Python stdlib at import time (`dependencies = []` invariant). Optional
`pyarrow` and `huggingface_hub` are imported lazily only inside tabular Parquet
export and live HF upload calls, with deterministic JSONL fallback in pure
stdlib environments. Zero secrets are ever read, logged, or persisted.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .artifacts import ArtifactError, ArtifactStatus, ArtifactStore
from .compiler import build_compiled_outputs, load_repo_evidence
from .schemas import (
    GIT_SHA_RE,
    HF_COMMIT_SHA_RE,
    HF_REPO_ID_RE,
    atomic_write_json,
    parse_sha256_ref,
    require_valid_document,
    sha256_file,
)

DEFAULT_DATASET_REPO = "HyperGAN/particle-sliders-forge-evidence"
DEFAULT_SPACE_REPO = "HyperGAN/particle-sliders-leaderboard"
DEFAULT_RECEIPT_RELPATH = Path("research/evidence/publications/inventory-latest.json")
DEFAULT_SPACE_RELPATH = Path("ops/hf_space")

SPACE_REQUIRED_FILES = ("README.md", "index.html", "app.js", "styles.css")
SPACE_REQUIRED_FRONTMATTER = ("title", "emoji", "sdk", "pinned", "license", "short_description")
SPACE_ALLOWED_COLORS = frozenset({"red", "yellow", "green", "blue", "indigo", "purple", "pink", "gray"})
SPACE_MAX_SHORT_DESC = 60
SPACE_IGNORE_PATTERNS = ("deploy.py", "__pycache__", "__pycache__/*", "*.pyc", "*.pyo", ".DS_Store")

SCIENTIFIC_CAVEATS = [
    "Leaderboards are strictly cohort-partitioned by (track, modality, product, model_rev, concept, budget_updates, particlegan_release, metric_version, judge_id); cohorts are never merged.",
    "UNMEASURED, BLOCKED, and stale_upstream outcomes remain explicit and are never coerced to 0 or silent FAIL.",
    "Rows with different tuning budgets or holdout disclosures are not equally tuned comparisons.",
    "Pre-promotion adapters are RAW weights only (ema_decay=null); upstream ParticleGAN hyperparameters are locked outside upstream_settlement.",
    "Derived Parquet/JSON views never substitute for byte-exact verified CAS blobs or committed psf-receipt-v1 / psf-readout-v1 records.",
]

TABLE_SCHEMAS: dict[str, tuple[tuple[str, str], ...]] = {
    "leaderboard": (
        ("track", "string"), ("modality", "string"), ("product", "string"), ("model_rev", "string"),
        ("concept", "string"), ("budget_updates", "int64"), ("particlegan_release", "string"),
        ("metric_version", "string"), ("judge_id", "string"), ("gpu_model", "string"),
        ("readout_id", "string"), ("study_id", "string"), ("candidate_id", "string"),
        ("control_id", "string"), ("evidence_use", "string"), ("verdict", "string"),
        ("upstream_status", "string"), ("seeds_passed", "int64"), ("seeds_total", "int64"),
        ("fixed_seed_denominator", "int64"), ("seed_pass_ci_lo", "float64"),
        ("seed_pass_ci_hi", "float64"), ("unmeasured_cases", "int64"),
        ("primary_metric_name", "string"), ("primary_metric_mean", "float64"),
        ("primary_metric_sd", "float64"), ("control_mean", "float64"),
        ("paired_delta_mean", "float64"), ("paired_delta_sd", "float64"),
        ("sign_p", "float64"), ("interaction_verdict", "string"), ("wall_seconds", "float64"),
        ("gpu_seconds", "float64"), ("usd_spent", "float64"),
        ("tuning_budget_disclosure", "string"), ("holdout_disclosure", "string"),
    ),
    "readouts": (
        ("readout_id", "string"), ("study_id", "string"), ("track", "string"), ("modality", "string"),
        ("evidence_use", "string"), ("candidate_id", "string"), ("control_id", "string"),
        ("verdict", "string"), ("upstream_status", "string"), ("product", "string"),
        ("model_rev", "string"), ("concept", "string"), ("budget_updates", "int64"),
        ("particlegan_release", "string"), ("particlegan_version", "string"),
        ("particlegan_preset", "string"), ("particlegan_sources_sha256", "string"),
        ("core_sha", "string"), ("metric_version", "string"), ("judge_id", "string"),
        ("gpu_model", "string"), ("seeds_passed", "int64"), ("seeds_total", "int64"),
        ("unmeasured_cases", "int64"), ("attempt_count", "int64"), ("primary_metric_name", "string"),
        ("primary_metric_mean", "float64"), ("control_mean", "float64"),
        ("paired_delta_mean", "float64"), ("sign_p", "float64"), ("interaction_verdict", "string"),
        ("wall_seconds", "float64"), ("gpu_seconds", "float64"), ("usd_spent", "float64"),
        ("tuning_budget_disclosure", "string"), ("holdout_disclosure", "string"),
        ("theory_ids_json", "string"), ("capability_ids_json", "string"),
        ("probe_ids_json", "string"), ("created_at", "string"),
    ),
    "receipts": (
        ("attempt_id", "string"), ("study_id", "string"), ("track", "string"), ("stage", "string"),
        ("evidence_use", "string"), ("candidate_id", "string"), ("control_id", "string"),
        ("probe_id", "string"), ("compat_key", "string"), ("core_sha", "string"),
        ("particlegan_version", "string"), ("particlegan_preset", "string"), ("gpu_model", "string"),
        ("python_version", "string"), ("torch_version", "string"), ("judge_id", "string"),
        ("exec_status", "string"), ("verdict", "string"), ("primary_metric_name", "string"),
        ("primary_metric_value", "float64"), ("control_value", "float64"),
        ("paired_delta", "float64"), ("unmeasured_cases", "int64"),
        ("interaction_verdict", "string"), ("wall_seconds", "float64"), ("gpu_seconds", "float64"),
        ("nvml_dynamic_joules", "float64"), ("usd_spent", "float64"), ("judge_calls", "int64"),
        ("judge_cache_hits", "int64"), ("veto_gates_json", "string"),
        ("artifacts_json", "string"), ("log_sha256", "string"),
    ),
    "capabilities": (
        ("capability_id", "string"), ("title", "string"), ("description", "string"),
        ("track", "string"), ("seat", "string"), ("status", "string"),
        ("active_suite_covered", "bool"), ("is_blind_spot", "bool"),
        ("active_isolators_json", "string"), ("diagnostic_isolators_json", "string"),
        ("exercisers_json", "string"), ("theory_ids_json", "string"),
        ("candidate_verdicts_json", "string"), ("verified_candidate_count", "int64"),
    ),
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_hf_repo_id(repo_id: str, label: str = "HF repo") -> str:
    cleaned = repo_id.strip()
    if not cleaned or not HF_REPO_ID_RE.fullmatch(cleaned) or ".." in cleaned:
        raise ValueError(f"invalid {label} id: {repo_id!r}")
    return cleaned


def _resolve_core_sha(root: Path, data: dict[str, Any]) -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True).strip()
        if GIT_SHA_RE.fullmatch(sha):
            return sha
    except (OSError, subprocess.CalledProcessError):
        pass
    for bucket in ("readouts", "receipts"):
        for _, (_, doc) in sorted(data.get(bucket, {}).items()):
            csha = str((doc.get("provenance") or {}).get("core_sha", ""))
            if GIT_SHA_RE.fullmatch(csha):
                return csha
    return "0" * 40


def _opt_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if f == f and abs(f) != float("inf") else None


def _opt_int(val: Any) -> int | None:
    return int(val) if type(val) is int else None


def _opt_str(val: Any) -> str | None:
    return val.strip() if isinstance(val, str) and val.strip() else None


def _jdump(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, allow_nan=False)


def _probe_dict(p: Any) -> dict[str, Any]:
    return {
        "probe_id": p.probe_id, "title": p.title, "track": p.track, "seat": p.seat,
        "suite": p.suite, "code_path": p.code_path, "isolates": list(p.isolates),
        "exercises": list(p.exercises), "modalities": list(p.modalities),
        "uses_external_judge": p.uses_external_judge, "description": p.description,
    }


def build_inventory_exports(
    repo_root: str | Path,
    *,
    dataset_repo: str = DEFAULT_DATASET_REPO,
    space_repo: str | None = DEFAULT_SPACE_REPO,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Compile all leaderboards, readouts, receipts, capabilities, and theories in memory."""
    root = Path(repo_root).resolve()
    ds_repo = _validate_hf_repo_id(dataset_repo, "HF dataset repo")
    sp_repo = _validate_hf_repo_id(space_repo, "HF space repo") if space_repo else None

    data = load_repo_evidence(root)
    compiled = build_compiled_outputs(root)
    timestamp = generated_at or _utc_now()
    core_sha = _resolve_core_sha(root, data)

    lb_dir = root / "research" / "leaderboards"
    index_doc = json.loads(compiled[lb_dir / "index.json"])
    matrix_doc = json.loads(compiled[lb_dir / "capability-matrix.json"])
    resettlement_doc = json.loads(compiled[root / "research" / "evidence" / "resettlement-plan.json"])
    stale_ids = {r["readout_id"] for r in resettlement_doc.get("stale_readouts", [])}
    receipts_by_id = {aid: doc for aid, (_, doc) in data["receipts"].items()}
    readouts_by_id = {rid: doc for rid, (_, doc) in data["readouts"].items()}

    def _gpus_for(rdoc: dict[str, Any]) -> list[str]:
        found = {
            gm for aid in (rdoc.get("attempt_hashes") or {})
            if isinstance(receipts_by_id.get(aid), dict)
            for gm in [_opt_str(((receipts_by_id[aid].get("provenance") or {}).get("runtime") or {}).get("gpu_model"))]
            if gm
        }
        return sorted(found)

    boards: list[dict[str, Any]] = []
    leaderboard_rows: list[dict[str, Any]] = []
    for surface in index_doc.get("surfaces", []):
        board_doc = json.loads(compiled[lb_dir / f"{surface['slug']}.json"])
        for block in board_doc.get("cohorts", []):
            c = block["cohort"]
            cohort_gpus: set[str] = set()
            for row in block.get("rows", []):
                row_gpus = _gpus_for(readouts_by_id.get(row["readout_id"], {}))
                cohort_gpus.update(row_gpus)
                row["gpu_models"] = row_gpus
                pm = row.get("primary_metric") if isinstance(row.get("primary_metric"), dict) else {}
                ci = row.get("seed_pass_ci_95") or [None, None]
                costs = row.get("cost_totals") if isinstance(row.get("cost_totals"), dict) else {}
                leaderboard_rows.append({
                    **{k: c[k] for k in ("track", "modality", "product", "model_rev", "concept", "particlegan_release", "metric_version", "judge_id")},
                    "budget_updates": _opt_int(c.get("budget_updates")),
                    "gpu_model": ", ".join(row_gpus) if row_gpus else "unknown",
                    **{k: row[k] for k in ("readout_id", "study_id", "candidate_id", "control_id", "evidence_use", "verdict", "upstream_status")},
                    "seeds_passed": _opt_int(row.get("seeds_passed")), "seeds_total": _opt_int(row.get("seeds_total")),
                    "fixed_seed_denominator": _opt_int(block.get("fixed_seed_denominator")),
                    "seed_pass_ci_lo": _opt_float(ci[0]) if len(ci) > 0 else None,
                    "seed_pass_ci_hi": _opt_float(ci[1]) if len(ci) > 1 else None,
                    "unmeasured_cases": _opt_int(row.get("unmeasured_cases")),
                    "primary_metric_name": _opt_str(pm.get("name")), "primary_metric_mean": _opt_float(pm.get("mean")),
                    "primary_metric_sd": _opt_float(pm.get("sd")), "control_mean": _opt_float(pm.get("control_mean")),
                    "paired_delta_mean": _opt_float(pm.get("paired_delta_mean")), "paired_delta_sd": _opt_float(pm.get("paired_delta_sd")),
                    "sign_p": _opt_float(pm.get("sign_p")), "interaction_verdict": _opt_str(row.get("interaction_verdict")),
                    "wall_seconds": _opt_float(costs.get("wall_seconds")), "gpu_seconds": _opt_float(costs.get("gpu_seconds")),
                    "usd_spent": _opt_float(costs.get("usd_spent")),
                    "tuning_budget_disclosure": _opt_str(row.get("tuning_budget_disclosure")),
                    "holdout_disclosure": _opt_str(row.get("holdout_disclosure")),
                })
            block["gpu_models"] = sorted(cohort_gpus)
        boards.append(board_doc)

    readout_rows: list[dict[str, Any]] = []
    for rid, (_, rdoc) in sorted(data["readouts"].items()):
        c, summ = rdoc["cohort"], rdoc["summary"]
        pm = summ.get("primary_metric") if isinstance(summ.get("primary_metric"), dict) else {}
        costs = summ.get("cost_totals") if isinstance(summ.get("cost_totals"), dict) else {}
        prov = rdoc.get("provenance") if isinstance(rdoc.get("provenance"), dict) else {}
        pg = prov.get("particlegan") if isinstance(prov.get("particlegan"), dict) else {}
        row_gpus = _gpus_for(rdoc)
        readout_rows.append({
            "readout_id": rid, "study_id": rdoc["study_id"], "track": rdoc["track"], "modality": c["modality"],
            "evidence_use": rdoc["evidence_use"], "candidate_id": rdoc["candidate_id"], "control_id": rdoc["control_id"],
            "verdict": rdoc["verdict"], "upstream_status": "stale_upstream" if rid in stale_ids else "current",
            "product": c["product"], "model_rev": c["model_rev"], "concept": c["concept"],
            "budget_updates": _opt_int(c.get("budget_updates")), "particlegan_release": c["particlegan_release"],
            "particlegan_version": _opt_str(pg.get("version")), "particlegan_preset": _opt_str(pg.get("preset")),
            "particlegan_sources_sha256": _opt_str(pg.get("sources_sha256")), "core_sha": _opt_str(prov.get("core_sha")),
            "metric_version": c["metric_version"], "judge_id": c["judge_id"],
            "gpu_model": ", ".join(row_gpus) if row_gpus else "unknown",
            "seeds_passed": _opt_int(summ.get("seeds_passed")), "seeds_total": _opt_int(summ.get("seeds_total")),
            "unmeasured_cases": _opt_int(summ.get("unmeasured_cases")), "attempt_count": len(rdoc.get("attempt_hashes") or {}),
            "primary_metric_name": _opt_str(pm.get("name")), "primary_metric_mean": _opt_float(pm.get("mean")),
            "control_mean": _opt_float(pm.get("control_mean")), "paired_delta_mean": _opt_float(pm.get("paired_delta_mean")),
            "sign_p": _opt_float(pm.get("sign_p")), "interaction_verdict": _opt_str(rdoc.get("interaction_verdict")),
            "wall_seconds": _opt_float(costs.get("wall_seconds")), "gpu_seconds": _opt_float(costs.get("gpu_seconds")),
            "usd_spent": _opt_float(costs.get("usd_spent")),
            "tuning_budget_disclosure": _opt_str(summ.get("tuning_budget_disclosure")),
            "holdout_disclosure": _opt_str(summ.get("holdout_disclosure")),
            "theory_ids_json": _jdump(rdoc.get("theory_ids", [])), "capability_ids_json": _jdump(rdoc.get("capability_ids", [])),
            "probe_ids_json": _jdump(rdoc.get("probe_ids", [])), "created_at": _opt_str(rdoc.get("created_at")),
        })

    receipt_rows: list[dict[str, Any]] = []
    for aid, (_, rec) in sorted(data["receipts"].items()):
        prov = rec.get("provenance") if isinstance(rec.get("provenance"), dict) else {}
        pg = prov.get("particlegan") if isinstance(prov.get("particlegan"), dict) else {}
        rt = prov.get("runtime") if isinstance(prov.get("runtime"), dict) else {}
        out = rec.get("outcome") if isinstance(rec.get("outcome"), dict) else {}
        pm = out.get("primary_metric") if isinstance(out.get("primary_metric"), dict) else {}
        cost = rec.get("cost") if isinstance(rec.get("cost"), dict) else {}
        receipt_rows.append({
            "attempt_id": aid, "study_id": rec["study_id"], "track": rec["track"], "stage": rec["stage"],
            "evidence_use": rec["evidence_use"], "candidate_id": rec["candidate_id"], "control_id": rec["control_id"],
            "probe_id": _opt_str(rec.get("probe_id")), "compat_key": rec["compat_key"], "core_sha": _opt_str(prov.get("core_sha")),
            "particlegan_version": _opt_str(pg.get("version")), "particlegan_preset": _opt_str(pg.get("preset")),
            "gpu_model": _opt_str(rt.get("gpu_model")) or "unknown", "python_version": _opt_str(rt.get("python")),
            "torch_version": _opt_str(rt.get("torch")), "judge_id": _opt_str(rec.get("judge_id") or prov.get("judge_id")) or "none",
            "exec_status": out.get("exec_status"), "verdict": out.get("verdict"),
            "primary_metric_name": _opt_str(pm.get("name")), "primary_metric_value": _opt_float(pm.get("value")),
            "control_value": _opt_float(pm.get("control_value")), "paired_delta": _opt_float(pm.get("paired_delta")),
            "unmeasured_cases": _opt_int(out.get("unmeasured_cases")), "interaction_verdict": _opt_str(out.get("interaction_verdict")),
            "wall_seconds": _opt_float(cost.get("wall_seconds")), "gpu_seconds": _opt_float(cost.get("gpu_seconds")),
            "nvml_dynamic_joules": _opt_float(cost.get("nvml_dynamic_joules")), "usd_spent": _opt_float(cost.get("usd_spent")),
            "judge_calls": _opt_int(cost.get("judge_calls")), "judge_cache_hits": _opt_int(cost.get("judge_cache_hits")),
            "veto_gates_json": _jdump(out.get("veto_gates", {})), "artifacts_json": _jdump(rec.get("artifacts", {})),
            "log_sha256": rec["log_sha256"],
        })

    cap_registry = data["capabilities"].capabilities
    blind_spots = set(matrix_doc["coverage"]["active_suite_blind_spots"])
    capability_rows = [
        {
            "capability_id": r["capability_id"], "title": r["title"],
            "description": cap_registry[r["capability_id"]].description if r["capability_id"] in cap_registry else "",
            "track": r["track"], "seat": r["seat"], "status": r["status"],
            "active_suite_covered": r["capability_id"] not in blind_spots,
            "is_blind_spot": r["capability_id"] in blind_spots,
            "active_isolators_json": _jdump(r["active_isolators"]),
            "diagnostic_isolators_json": _jdump(r["diagnostic_isolators"]),
            "exercisers_json": _jdump(r["exercisers"]),
            "theory_ids_json": _jdump(list(cap_registry[r["capability_id"]].theory_ids) if r["capability_id"] in cap_registry else []),
            "candidate_verdicts_json": _jdump(r["candidate_verdicts"]),
            "verified_candidate_count": len(r["candidate_verdicts"]),
        }
        for r in matrix_doc["rows"]
    ]

    theories_list = [t.to_dict() for _, t in sorted(data["theories"].theories.items())]
    probes_list = [_probe_dict(p) for _, p in sorted(data["probes"].probes.items())]
    summary = {
        "surface_count": len(boards),
        "cohort_count": sum(len(b.get("cohorts", [])) for b in boards),
        "leaderboard_rows": len(leaderboard_rows),
        "readout_count": len(readout_rows),
        "receipt_count": len(receipt_rows),
        "fresh_readout_count": resettlement_doc["fresh_count"],
        "stale_upstream_count": resettlement_doc["stale_count"],
        "capability_count": len(capability_rows),
        "active_suite_covered_count": matrix_doc["coverage"]["active_suite_covered_count"],
        "active_suite_blind_spot_count": matrix_doc["coverage"]["active_suite_blind_spot_count"],
        "theory_count": len(theories_list),
        "operational_rule_count": sum(len(t.get("operational_rules", [])) for t in theories_list),
        "probe_count": len(probes_list),
    }

    leaderboard_payload = {
        "schema": "psf-hf-leaderboard-v1", "schema_version": 1, "generated_at": timestamp,
        "core_sha": core_sha, "dataset_repo": ds_repo, "space_repo": sp_repo,
        "defaults": data["defaults"], "engine_release": data.get("engine_release"),
        "resettlement": resettlement_doc, "index": index_doc, "boards": boards,
        "capability_matrix": matrix_doc,
        "blind_spots": {
            "count": matrix_doc["coverage"]["active_suite_blind_spot_count"],
            "capability_ids": matrix_doc["coverage"]["active_suite_blind_spots"],
            "diagnostic_only": matrix_doc["coverage"]["diagnostic_only_capabilities"],
            "uncovered": matrix_doc["coverage"]["uncovered_capabilities"],
        },
        "theories": theories_list,
        "capabilities": [c.to_dict() for _, c in sorted(cap_registry.items())],
        "probes": probes_list, "receipts": receipt_rows, "summary": summary,
        "caveats": list(SCIENTIFIC_CAVEATS),
    }
    return {
        "core_sha": core_sha, "generated_at": timestamp, "dataset_repo": ds_repo, "space_repo": sp_repo,
        "leaderboard_json": leaderboard_payload, "leaderboard_rows": leaderboard_rows,
        "readout_rows": readout_rows, "receipt_rows": receipt_rows,
        "capability_rows": capability_rows, "receipts_raw": receipts_by_id,
    }


def _write_tabular_tables(
    staging_dir: Path,
    exports: dict[str, Any],
    *,
    require_parquet: bool = False,
) -> tuple[dict[str, tuple[Path, int]], str, bool]:
    """Write zstd Parquet tables if pyarrow is installed, else deterministic JSONL tables."""
    data_dir = staging_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, tuple[Path, int]] = {}
    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        type_map = {"string": pa.string(), "int64": pa.int64(), "float64": pa.float64(), "bool": pa.bool_()}
        pyarrow_available = True
    except ImportError as exc:
        if require_parquet:
            raise RuntimeError("pyarrow is required for Parquet export; install `particle-sliders-forge[hf]`") from exc
        pa = pq = type_map = None
        pyarrow_available = False

    fmt = "parquet" if pyarrow_available else "jsonl"
    manifest_tables: dict[str, Any] = {}
    table_inputs = (
        ("leaderboard", exports["leaderboard_rows"]),
        ("readouts", exports["readout_rows"]),
        ("receipts", exports["receipt_rows"]),
        ("capabilities", exports["capability_rows"]),
    )
    for name, rows in table_inputs:
        cols_spec = TABLE_SCHEMAS[name]
        hf_path = f"data/{name}.{fmt}"
        out_path = staging_dir / hf_path
        if pyarrow_available:
            schema = pa.schema([(c, type_map[t]) for c, t in cols_spec])
            col_dict = {c: [row.get(c) for row in rows] for c, _ in cols_spec}
            pq.write_table(pa.Table.from_pydict(col_dict, schema=schema), out_path, compression="zstd")
        else:
            lines = [_jdump({c: row.get(c) for c, _ in cols_spec}) for row in rows]
            out_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
        written[hf_path] = (out_path, len(rows))
        manifest_tables[name] = {
            "path": hf_path, "format": fmt, "rows": len(rows),
            "columns": [{"name": c, "type": t} for c, t in cols_spec],
        }

    manifest_path = data_dir / "tables-manifest.json"
    atomic_write_json(manifest_path, {
        "schema": "psf-tables-manifest-v1", "format": fmt,
        "pyarrow_available": pyarrow_available, "tables": manifest_tables,
    })
    written["data/tables-manifest.json"] = (manifest_path, len(manifest_tables))
    return written, fmt, pyarrow_available


def render_dataset_card(
    exports: dict[str, Any],
    *,
    dataset_repo: str = DEFAULT_DATASET_REPO,
    space_repo: str | None = DEFAULT_SPACE_REPO,
    table_ext: str = "parquet",
) -> str:
    """Render HF Dataset Card `README.md` with valid YAML `configs:` for Dataset Viewer."""
    payload = exports["leaderboard_json"]
    summ, defaults = payload["summary"], payload["defaults"]
    pg = defaults["particlegan"]
    core_sha = payload["core_sha"]
    space_link = f"[{space_repo}](https://huggingface.co/spaces/{space_repo})" if space_repo else "Static Space"
    lines = [
        "---", "license: mit", "pretty_name: Particle Sliders Forge Evidence & Leaderboards",
        "tags:", "  - particle-sliders", "  - particlegan", "  - lora", "  - benchmarks", "  - forge", "  - pytorch",
        "configs:",
        "  - config_name: leaderboard", "    default: true", "    data_files:", "      - split: train", f"        path: data/leaderboard.{table_ext}",
        "  - config_name: readouts", "    data_files:", "      - split: train", f"        path: data/readouts.{table_ext}",
        "  - config_name: receipts", "    data_files:", "      - split: train", f"        path: data/receipts.{table_ext}",
        "  - config_name: capabilities", "    data_files:", "      - split: train", f"        path: data/capabilities.{table_ext}",
        "---", "",
        "# Particle Sliders Forge Evidence & Leaderboards", "",
        "Public cohort-partitioned leaderboards, readouts, execution receipts, capability coverage matrices, and "
        "verified CAS blobs for [HyperGAN/particle-sliders](https://github.com/HyperGAN/particle-sliders).", "",
        f"- **Default Stamp:** `{defaults['default_stamp']}` (`particlegan=={pg['version']}`, `{pg['preset']}`, RAW `ema_decay=null`)",
        f"- **Source Git Commit:** `{core_sha[:12]}` (`{core_sha}`)",
        f"- **Generated (UTC):** `{payload['generated_at']}`",
        f"- **Cohorts / Rows:** {summ['cohort_count']} cohort(s), {summ['leaderboard_rows']} row(s) ({summ['fresh_readout_count']} current, {summ['stale_upstream_count']} `stale_upstream`)",
        f"- **Capabilities:** {summ['active_suite_covered_count']}/{summ['capability_count']} active-suite witnessed ({summ['active_suite_blind_spot_count']} blind spot(s))",
        f"- **Theories / Rules:** {summ['theory_count']} theories, {summ['operational_rule_count']} operational rules", "",
        "## Dataset Tables", "",
        "| Config | File | Description |", "| --- | --- | --- |",
        f"| `leaderboard` | `data/leaderboard.{table_ext}` | Cohort-partitioned leaderboard rows, paired deltas, GPU cohorts, and upstream status. |",
        f"| `readouts` | `data/readouts.{table_ext}` | Committed `psf-readout-v1` records and ParticleGAN provenance. |",
        f"| `receipts` | `data/receipts.{table_ext}` | Committed `psf-receipt-v1` execution receipts, gates, and costs. |",
        f"| `capabilities` | `data/capabilities.{table_ext}` | Active-suite Capability × Candidate matrix with explicit blind spots. |",
        f"| *(Space payload)* | `data/leaderboard.json` | Structured JSON consumed live by {space_link}. |", "",
        "## Scientific Caveats", "",
        *[f"- {c}" for c in SCIENTIFIC_CAVEATS], "",
        "## Opt-In CAS Hydration", "",
        "```bash",
        f"SLIDER_FORGE_HF_REPO={dataset_repo} slider-forge artifacts hydrate <sha256> --allow-hf --dest /tmp/artifact",
        "```", "",
    ]
    return "\n".join(lines)


def _stage_verified_cas_blobs(
    exports: dict[str, Any], staging_dir: Path, *, cas_root: str | Path | None = None
) -> tuple[dict[str, dict[str, Any]], dict[str, Path], list[str]]:
    """Stage locally verified CAS blobs referenced by receipts under `cas/sha256/<ab>/<hash>`."""
    store = ArtifactStore(root=cas_root)
    referenced: dict[str, int | None] = {}
    for rec in exports.get("receipts_raw", {}).values():
        arts = rec.get("artifacts") if isinstance(rec, dict) else None
        if not isinstance(arts, dict):
            continue
        for val in arts.values():
            if isinstance(val, dict) and val.get("sha256"):
                referenced[parse_sha256_ref(val["sha256"])] = _opt_int(val.get("bytes"))
            elif isinstance(val, str):
                try:
                    referenced.setdefault(parse_sha256_ref(val), None)
                except ValueError:
                    continue

    staged_meta: dict[str, dict[str, Any]] = {}
    upload_map: dict[str, Path] = {}
    missing_refs: list[str] = []
    for digest in sorted(referenced):
        exp_bytes = referenced[digest]
        info = store.inspect(digest, expected_bytes=exp_bytes)
        if info["status"] == ArtifactStatus.CORRUPT.value:
            raise ArtifactError(ArtifactStatus.CORRUPT.value, f"refusing to stage corrupt CAS blob {digest}")
        if info["status"] != ArtifactStatus.PRESENT.value:
            missing_refs.append(digest)
            continue
        hf_path = f"cas/sha256/{digest[:2]}/{digest}"
        dst = staging_dir / hf_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(info["cas_path"], dst)
        actual_sha, actual_size = sha256_file(dst)
        if actual_sha != digest or (exp_bytes is not None and actual_size != exp_bytes):
            raise ArtifactError(ArtifactStatus.CORRUPT.value, f"staged CAS blob mismatch for {digest}")
        staged_meta[hf_path] = {"sha256": actual_sha, "bytes": actual_size}
        upload_map[hf_path] = dst
    return staged_meta, upload_map, missing_refs


def build_hf_dataset_bundle(
    repo_root: str | Path,
    staging_dir: str | Path,
    *,
    dataset_repo: str = DEFAULT_DATASET_REPO,
    space_repo: str | None = DEFAULT_SPACE_REPO,
    include_cas: bool = True,
    cas_root: str | Path | None = None,
    require_parquet: bool = False,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Stage a complete HF Dataset bundle (JSON, Parquet/JSONL tables, README, optional CAS)."""
    root = Path(repo_root).resolve()
    stage = Path(staging_dir).resolve()
    stage.mkdir(parents=True, exist_ok=True)
    exports = build_inventory_exports(root, dataset_repo=dataset_repo, space_repo=space_repo, generated_at=generated_at)

    staged_files: dict[str, dict[str, Any]] = {}
    upload_map: dict[str, Path] = {}
    tabular_written, fmt, pyarrow_available = _write_tabular_tables(stage, exports, require_parquet=require_parquet)
    for hf_path, (local_path, row_count) in tabular_written.items():
        digest, size = sha256_file(local_path)
        staged_files[hf_path] = {"sha256": digest, "bytes": size, "rows": row_count}
        upload_map[hf_path] = local_path

    lb_json_path = stage / "data" / "leaderboard.json"
    atomic_write_json(lb_json_path, exports["leaderboard_json"], indent=2)
    digest, size = sha256_file(lb_json_path)
    staged_files["data/leaderboard.json"] = {
        "sha256": digest, "bytes": size,
        "cohorts": exports["leaderboard_json"]["summary"]["cohort_count"],
        "rows": exports["leaderboard_json"]["summary"]["leaderboard_rows"],
    }
    upload_map["data/leaderboard.json"] = lb_json_path

    readme_path = stage / "README.md"
    readme_path.write_text(
        render_dataset_card(exports, dataset_repo=exports["dataset_repo"], space_repo=exports["space_repo"], table_ext=fmt),
        encoding="utf-8",
    )
    digest, size = sha256_file(readme_path)
    staged_files["README.md"] = {"sha256": digest, "bytes": size}
    upload_map["README.md"] = readme_path

    cas_staged: list[str] = []
    cas_missing: list[str] = []
    if include_cas:
        cas_meta, cas_uploads, cas_missing = _stage_verified_cas_blobs(exports, stage, cas_root=cas_root)
        staged_files.update(cas_meta)
        upload_map.update(cas_uploads)
        cas_staged = sorted(cas_meta)

    return {
        "staging_dir": str(stage), "dataset_repo": exports["dataset_repo"], "space_repo": exports["space_repo"],
        "core_sha": exports["core_sha"], "generated_at": exports["generated_at"],
        "tabular_format": fmt, "pyarrow_available": pyarrow_available,
        "files": dict(sorted(staged_files.items())),
        "upload_map": {k: str(v) for k, v in sorted(upload_map.items())},
        "cas_staged": cas_staged, "cas_missing_refs": cas_missing,
        "summary": exports["leaderboard_json"]["summary"],
    }


def parse_space_frontmatter(readme_text: str) -> dict[str, Any]:
    """Parse YAML frontmatter block from a Hugging Face Space `README.md` (pure stdlib)."""
    lines = readme_text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("Space README.md must begin with a YAML frontmatter block ('---')")
    end_idx = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end_idx is None:
        raise ValueError("Space README.md frontmatter missing closing '---'")
    parsed: dict[str, Any] = {}
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in stripped:
            raise ValueError(f"Malformed frontmatter line: {line!r}")
        key, raw_val = stripped.split(":", 1)
        val = raw_val.strip().strip("'\"")
        parsed[key.strip()] = True if val.lower() == "true" else (False if val.lower() == "false" else val)
    return parsed


def validate_static_space_dir(space_dir: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate static Space required files and YAML `sdk: static` frontmatter."""
    src = Path(space_dir).resolve()
    if not src.is_dir():
        raise ValueError(f"Space source directory does not exist: {src}")
    missing = [name for name in SPACE_REQUIRED_FILES if not (src / name).is_file()]
    if missing:
        raise ValueError(f"Missing required Space file(s) in {src}: {', '.join(missing)}")
    fm = parse_space_frontmatter((src / "README.md").read_text(encoding="utf-8"))
    missing_keys = [k for k in SPACE_REQUIRED_FRONTMATTER if k not in fm]
    if missing_keys:
        raise ValueError(f"Space README.md frontmatter missing key(s): {', '.join(missing_keys)}")
    if fm.get("sdk") != "static":
        raise ValueError(f"Expected Space sdk='static', got {fm.get('sdk')!r}")
    short_desc = str(fm.get("short_description", "")).strip()
    if not short_desc or len(short_desc) > SPACE_MAX_SHORT_DESC:
        raise ValueError(f"short_description must be 1..{SPACE_MAX_SHORT_DESC} chars, got {len(short_desc)}")
    for ck in ("colorFrom", "colorTo"):
        if ck in fm and fm[ck] not in SPACE_ALLOWED_COLORS:
            raise ValueError(f"Space frontmatter {ck!r} must be one of {sorted(SPACE_ALLOWED_COLORS)}")

    files: list[dict[str, Any]] = []
    for path in sorted(src.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(src).as_posix()
        parts = Path(rel).parts
        if "__pycache__" in parts or parts[-1] in {"deploy.py", ".DS_Store"} or parts[-1].endswith((".pyc", ".pyo")):
            continue
        digest, size = sha256_file(path)
        files.append({"path": rel, "bytes": size, "sha256": digest})
    return fm, files


def verify_http_url(
    url: str, *, expected_sha256: str | None = None, timeout: float = 20.0, urlopen_fn: Callable[..., Any] | None = None
) -> dict[str, Any]:
    """HTTP GET *url* and verify status 200 and optional SHA-256 content parity."""
    opener = urlopen_fn or urllib.request.urlopen
    req = urllib.request.Request(url, headers={"User-Agent": "particle-sliders-forge/0.1"})
    with opener(req, timeout=timeout) as resp:
        status = int(getattr(resp, "status", 200))
        body = resp.read()
    actual_sha = hashlib.sha256(body).hexdigest()
    sha_match = (expected_sha256 is None) or (actual_sha == parse_sha256_ref(expected_sha256))
    if status != 200 or not sha_match:
        raise RuntimeError(f"HTTP verification failed for {url}: status={status}, sha_match={sha_match}")
    return {"url": url, "status": status, "bytes": len(body), "sha256": actual_sha, "verified": True}


def _extract_commit_sha(commit_info: Any, api: Any, repo_id: str, repo_type: str = "dataset") -> str:
    oid = getattr(commit_info, "oid", None)
    if isinstance(oid, str) and HF_COMMIT_SHA_RE.fullmatch(oid):
        return oid
    url = getattr(commit_info, "commit_url", None)
    if isinstance(url, str):
        tail = url.rstrip("/").rsplit("/", 1)[-1]
        if HF_COMMIT_SHA_RE.fullmatch(tail):
            return tail
    sha = getattr(api.repo_info(repo_id, repo_type=repo_type), "sha", None)
    if isinstance(sha, str) and HF_COMMIT_SHA_RE.fullmatch(sha):
        return sha
    raise RuntimeError(f"unable to determine immutable 40-char HF revision SHA for {repo_id}")


def publish_to_hf(
    repo_root: str | Path,
    *,
    dataset_repo: str = DEFAULT_DATASET_REPO,
    space_repo: str | None = DEFAULT_SPACE_REPO,
    dry_run: bool = False,
    include_cas: bool = True,
    cas_root: str | Path | None = None,
    deploy_space: bool = False,
    space_dir: str | Path | None = None,
    staging_dir: str | Path | None = None,
    receipt_path: str | Path | None = None,
    commit_message: str | None = None,
    verify_live: bool = True,
    require_parquet: bool = False,
    generated_at: str | None = None,
    api: Any = None,
    urlopen_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Stage and atomically publish Forge evidence to HF Dataset (and optionally Static Space)."""
    root = Path(repo_root).resolve()
    ds_repo = _validate_hf_repo_id(dataset_repo, "HF dataset repo")
    sp_repo = _validate_hf_repo_id(space_repo, "HF space repo") if space_repo else None

    temp_holder = None
    if staging_dir is not None:
        stage = Path(staging_dir).resolve()
        stage.mkdir(parents=True, exist_ok=True)
    else:
        temp_holder = tempfile.TemporaryDirectory(prefix="psf-hf-publish-")
        stage = Path(temp_holder.name)

    try:
        bundle = build_hf_dataset_bundle(
            root, stage, dataset_repo=ds_repo, space_repo=sp_repo, include_cas=include_cas,
            cas_root=cas_root, require_parquet=require_parquet, generated_at=generated_at,
        )
        hf_revision: str | None = None
        verified_urls: dict[str, Any] = {}
        space_report: dict[str, Any] | None = None

        if not dry_run:
            if api is None:
                try:
                    from huggingface_hub import CommitOperationAdd, HfApi  # type: ignore[import-not-found]
                except ImportError as exc:
                    raise RuntimeError("huggingface_hub is required for live publishing; install `particle-sliders-forge[hf]`") from exc
                api = HfApi()
            else:
                try:
                    from huggingface_hub import CommitOperationAdd  # type: ignore[import-not-found]
                except ImportError:
                    CommitOperationAdd = lambda **kw: dict(kw)  # type: ignore[assignment]

            api.create_repo(repo_id=ds_repo, repo_type="dataset", private=False, exist_ok=True)
            operations = [
                CommitOperationAdd(path_in_repo=hf_path, path_or_fileobj=local_str)
                for hf_path, local_str in sorted(bundle["upload_map"].items())
            ]
            msg = commit_message or f"Publish particle-sliders Forge evidence ({bundle['core_sha'][:12]})"
            commit_info = api.create_commit(repo_id=ds_repo, repo_type="dataset", operations=operations, commit_message=msg)
            hf_revision = _extract_commit_sha(commit_info, api, ds_repo, repo_type="dataset")
            if verify_live:
                lb_sha = bundle["files"]["data/leaderboard.json"]["sha256"]
                lb_url = f"https://huggingface.co/datasets/{ds_repo}/resolve/{hf_revision}/data/leaderboard.json"
                verified_urls["data/leaderboard.json"] = verify_http_url(lb_url, expected_sha256=lb_sha, urlopen_fn=urlopen_fn)

        if deploy_space:
            if not sp_repo:
                raise ValueError("space_repo is required when deploy_space=True")
            resolved_space = Path(space_dir).resolve() if space_dir is not None else (root / DEFAULT_SPACE_RELPATH)
            fm, sp_files = validate_static_space_dir(resolved_space)
            source_dir_label = resolved_space.relative_to(root).as_posix() if resolved_space.is_relative_to(root) else str(resolved_space)
            space_report = {
                "space_repo": sp_repo, "space_url": f"https://huggingface.co/spaces/{sp_repo}",
                "source_dir": source_dir_label, "dry_run": bool(dry_run),
                "frontmatter": fm, "files": sp_files, "file_count": len(sp_files),
            }
            if not dry_run:
                api.create_repo(repo_id=sp_repo, repo_type="space", space_sdk="static", private=False, exist_ok=True)
                sp_commit = api.upload_folder(
                    folder_path=str(resolved_space), repo_id=sp_repo, repo_type="space",
                    commit_message=commit_message or f"Deploy Particle Sliders Leaderboard Space ({bundle['core_sha'][:12]})",
                    ignore_patterns=list(SPACE_IGNORE_PATTERNS),
                )
                space_report["commit_oid"] = getattr(sp_commit, "oid", None)
                if verify_live:
                    space_report["verified_urls"] = {
                        item["path"]: verify_http_url(
                            f"https://huggingface.co/spaces/{sp_repo}/raw/main/{item['path']}",
                            expected_sha256=item["sha256"], urlopen_fn=urlopen_fn,
                        )
                        for item in sp_files if item["path"] in SPACE_REQUIRED_FILES
                    }

        receipt: dict[str, Any] = {
            "schema": "psf-publication-v1", "dataset_repo": ds_repo, "space_repo": sp_repo,
            "hf_revision": hf_revision, "published_at": bundle["generated_at"], "core_sha": bundle["core_sha"],
            "dry_run": bool(dry_run), "tabular_format": bundle["tabular_format"],
            "pyarrow_available": bundle["pyarrow_available"], "include_cas": bool(include_cas),
            "cas_staged_count": len(bundle["cas_staged"]), "cas_missing_refs": bundle["cas_missing_refs"],
            "files": bundle["files"], "summary": bundle["summary"],
        }
        if verified_urls:
            receipt["verified_urls"] = verified_urls
        if space_report is not None:
            receipt["space_deployment"] = space_report
        require_valid_document(receipt, expected_schema="psf-publication-v1")

        target_receipt = (
            (Path(receipt_path) if Path(receipt_path).is_absolute() else (root / receipt_path))
            if receipt_path is not None
            else (None if dry_run else (root / DEFAULT_RECEIPT_RELPATH))
        )
        if target_receipt is not None:
            atomic_write_json(target_receipt, receipt, indent=2)
            receipt["receipt_path"] = str(target_receipt)
        if staging_dir is not None:
            receipt["staging_dir"] = str(stage)
        return receipt
    finally:
        if temp_holder is not None:
            temp_holder.cleanup()
