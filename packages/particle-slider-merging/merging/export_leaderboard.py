#!/usr/bin/env python3
"""Unified Sliders Merge Leaderboard & Forge Evidence Exporter.

Reads verified on-disk result files (`packages/particle-slider-merging/results/iter*.json`)
and deterministically generates:
  1. `packages/particle-slider-merging/LEADERBOARD.md` (cofounder leaderboard layout)
  2. `packages/particle-slider-merging/LEDGER.md` (structured iteration verdicts + SHA-256s)
  3. Optional Forge `psf-receipt-v1` + `psf-readout-v1` evidence under `research/evidence/`
     so `python3 -m particle_sliders_forge compile` compiles
     `research/leaderboards/slider_seat-merge.{json,md}` and updates `index.json` +
     `capability-matrix.{json,md}` with 100% CI compliance.

Core Evidence Invariants:
  - "A claim without a result file on disk doesn't exist." Missing, unreadable, or
    non-finite (`NaN`/`Infinity`) result files are hard errors.
  - Permanently killed families cannot be exported as active candidates (only as
    explicit negative controls / reference rows).
  - Emitted Forge JSON artifacts are strictly validated against v1 schemas and the
    `< 256 KB` bloat limit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

MERGING_PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MERGING_PKG_ROOT.parents[1]
FORGE_SRC = REPO_ROOT / "packages" / "particle-sliders-forge" / "src"

MAX_FORGE_JSON_BYTES = 256 * 1024

KILLED_FAMILIES: dict[str, dict[str, str]] = {
    "weight_averaging": {
        "label": "Weight averaging (naive / perm / TIES / DARE / Fisher / RegMean)",
        "reason": "Collapses routed particle adapters sharply with N (0.354 -> 0.043 toy; collapses Dusk canary on real Anima).",
    },
    "global_only_mirage_refit": {
        "label": "Global ensemble-only refits (\"mirage merges\")",
        "reason": "High ensemble sum masks catastrophic per-slider contribution and strength-rescaling collapse.",
    },
    "shared_wd_basis": {
        "label": "Shared Wd basis",
        "reason": "Couples independent slider down-projections; per-source Wd SVD is mandatory.",
    },
    "weighted_refit": {
        "label": "Weighted refit (without energy-normalized per-branch anchoring)",
        "reason": "Underperforms target-energy-normalized per-branch anchored ridge refit.",
    },
    "extended_affine_refit": {
        "label": "Extended affine refit",
        "reason": "Overfits calibration probes and degrades held-out / rescaled retention.",
    },
    "plain_ls_refit": {
        "label": "Plain unconditioned LS / pinv refit",
        "reason": "Explodes numerically under collinear probes (observed down to -28.6); ridge/TSVD conditioning is mandatory.",
    },
    "vector_alpha": {
        "label": "Vector alpha (per-coordinate output scaling)",
        "reason": "Breaks scalar strength monotonicity and overfits calibration probes; scalar alpha only.",
    },
    "unscaled_fp8": {
        "label": "Unscaled FP8 storage",
        "reason": "Destroys dynamic range and collapses branch retention; scaled float8_e4m3fn + FP32 scales required.",
    },
}

KILLED_ALIASES: dict[str, str] = {
    "naive_weight_averaging": "weight_averaging",
    "naive_averaging": "weight_averaging",
    "perm_averaging": "weight_averaging",
    "ties": "weight_averaging",
    "dare": "weight_averaging",
    "fisher": "weight_averaging",
    "regmean": "weight_averaging",
    "global_only": "global_only_mirage_refit",
    "global_ensemble_only_refit": "global_only_mirage_refit",
    "mirage_merge": "global_only_mirage_refit",
    "shared_wd": "shared_wd_basis",
    "shared_wd_or_affine_refit": "shared_wd_basis",
    "plain_ls": "plain_ls_refit",
    "plain_unconditioned_ls": "plain_ls_refit",
    "unregularized_ls": "plain_ls_refit",
    "pinv_only": "plain_ls_refit",
    "vector_alpha": "vector_alpha",
    "unscaled_fp8": "unscaled_fp8",
}

COFOUNDER_REFERENCE_BOARD: tuple[dict[str, str], ...] = (
    {
        "arm": "Ensemble-sum (uncompressed upper bound)",
        "status": "REFERENCE",
        "n2": "~0.976-0.984",
        "n3": "~0.976-0.984",
        "n4": "~0.976-0.984",
        "n6": "~0.976-0.984",
        "notes": "Upper-bound reference (sum of uncompressed singles, Nx size).",
    },
    {
        "arm": "Jointly trained oracle (same size)",
        "status": "REFERENCE",
        "n2": "0.950",
        "n3": "—",
        "n4": "0.917",
        "n6": "—",
        "notes": "Same-size jointly trained reference oracle.",
    },
    {
        "arm": "Champion v7 reference (17th fresh seed set)",
        "status": "REFERENCE",
        "n2": "—",
        "n3": "—",
        "n4": ">=0.90 / >=0.80 bar",
        "n6": "0.890 / 0.863 worst",
        "notes": "Cofounder frozen target bar (<=2.0x single size, >=+0.20 vs naive).",
    },
    {
        "arm": "Naive weight averaging (KILLED)",
        "status": "KILLED",
        "n2": "0.354",
        "n3": "0.164",
        "n4": "0.086",
        "n6": "0.043",
        "notes": "Permanently killed family; must never re-enter.",
    },
)

LEDGER_START_MARKER = "<!-- LEDGER_ENTRIES_START -->"
LEDGER_END_MARKER = "<!-- LEDGER_ENTRIES_END -->"
FAILURE_START_MARKER = "<!-- FAILURE_CASES_START -->"
FAILURE_END_MARKER = "<!-- FAILURE_CASES_END -->"


class EvidenceError(ValueError):
    """Raised when an on-disk result file is missing, non-finite, or violates lane rules."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", value.strip()).strip("_")
    return cleaned.lower() or "unnamed"


def _sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def _assert_finite_tree(obj: Any, path: str = "$") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise EvidenceError(f"non-finite float {obj!r} at {path}")
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_finite_tree(item, f"{path}[{idx}]")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise EvidenceError(f"non-string key {k!r} at {path}")
            _assert_finite_tree(v, f"{path}.{k}")
        return
    raise EvidenceError(f"unsupported JSON value type {type(obj).__name__} at {path}")


def load_result_json(path: Path) -> tuple[dict[str, Any], str, int]:
    """Strictly load and verify an on-disk JSON result file (forbids NaN/Inf)."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise EvidenceError(
            f"missing result file on disk: {path} (a claim without a result file on disk does not exist)"
        )

    def _reject_constant(token: str) -> Any:
        raise EvidenceError(f"non-finite JSON constant {token!r} in {path}")

    try:
        raw_text = resolved.read_text(encoding="utf-8")
        doc = json.loads(raw_text, parse_constant=_reject_constant)
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceError(f"failed parsing result JSON {path}: {exc}") from exc
    if not isinstance(doc, dict) or not doc:
        raise EvidenceError(f"result JSON {path} must be a non-empty JSON object")
    _assert_finite_tree(doc, path.name)
    digest, nbytes = _sha256_file(resolved)
    return doc, digest, nbytes


def _as_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _as_int(val: Any) -> int | None:
    return int(val) if type(val) is int else None


def _fmt_num(val: float | None, digits: int = 4) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{val:.{digits}f}"


def _fmt_ratio(val: float | None, digits: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{val:.{digits}f}x"


def _first_present(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _deep_get(mapping: Mapping[str, Any], *paths: str) -> Any:
    for path in paths:
        cur: Any = mapping
        ok = True
        for part in path.split("."):
            if isinstance(cur, Mapping) and part in cur:
                cur = cur[part]
            else:
                ok = False
                break
        if ok and cur is not None:
            return cur
    return None


def _check_killed_family(doc: Mapping[str, Any], path: Path) -> None:
    """Forbid killed families from entering as non-control candidates."""
    if bool(doc.get("is_negative_control")) or str(doc.get("role", "")).lower() in ("control", "killed_control"):
        return
    method_candidates = [
        doc.get("method"),
        doc.get("family"),
        doc.get("merge_family"),
        _deep_get(doc, "config.method", "config.family", "candidate.method", "candidate.family"),
    ]
    for raw in method_candidates:
        if not isinstance(raw, str) or not raw.strip():
            continue
        key = raw.strip().lower().replace("-", "_").replace(" ", "_")
        canonical = KILLED_ALIASES.get(key, key)
        if canonical in KILLED_FAMILIES:
            raise EvidenceError(
                f"{path.name}: candidate declares killed family {raw!r} ({canonical}); "
                f"{KILLED_FAMILIES[canonical]['reason']}"
            )
    if _deep_get(doc, "config.vector_alpha") is True:
        raise EvidenceError(f"{path.name}: vector_alpha=True is permanently killed")
    if _deep_get(doc, "config.unscaled_fp8") is True or _deep_get(doc, "config.fp8_mode") == "unscaled":
        raise EvidenceError(f"{path.name}: unscaled_fp8 is permanently killed")
    if _deep_get(doc, "config.anchor_weight") == 0 or _deep_get(doc, "config.global_only") is True:
        raise EvidenceError(f"{path.name}: global ensemble-only mirage refit is permanently killed")


def _extract_iter_id(path: Path, doc: Mapping[str, Any]) -> str:
    explicit = _first_present(doc, "iteration", "iter_id", "iter")
    if isinstance(explicit, int):
        return f"iter{explicit:03d}"
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    match = re.match(r"^(iter\d+)", path.stem, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    return path.stem


def _detect_suite(doc: Mapping[str, Any], path: Path) -> str:
    explicit = " ".join(
        str(x) for x in (_first_present(doc, "suite", "benchmark", "kind"), doc.get("schema")) if x
    ).lower()
    if "anima" in explicit or "real" in explicit or "224" in explicit or "n10" in explicit or "iter210" in explicit:
        return "anima_real"
    if "toy" in explicit or "v7" in explicit:
        return "toy"
    if any(k in doc for k in ("n10_battery", "v42_core", "anima_224", "ranges", "branch_ranges", "n2", "n3")):
        return "anima_real"
    if any(k in doc for k in ("fresh_seeds", "dev_seeds", "seed_sets", "toy", "by_n", "n4", "baselines", "splits")):
        return "toy"
    stem = path.stem.lower()
    if "anima" in stem or "c15" in stem or "iter210" in stem or "n10" in stem:
        return "anima_real"
    return "toy"


@dataclass
class ParsedResult:
    path: Path
    rel_path: str
    sha256: str
    size_bytes: int
    iter_id: str
    suite: str  # "toy" | "anima_real"
    candidate_id: str
    control_id: str
    hypothesis: str
    verdict: str  # KEEP | KILL | REFINE | BASELINE | PASS | FAIL
    wall_seconds: float
    gpu_seconds: float
    gpu_model: str
    doc: dict[str, Any]
    summary_text: str = ""
    failure_cases: list[str] = field(default_factory=list)
    next_hypotheses: list[str] = field(default_factory=list)


def _extract_toy_metrics(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize toy benchmark JSON fields from merging/v7.py or iterN_*.json."""
    # Support nested split layouts: fresh_seeds / fresh / untouched_fresh / dev_seeds / splits.{dev,fresh,replicate17}
    fresh = (
        _deep_get(doc, "fresh_seeds", "fresh", "untouched_fresh", "toy.fresh_seeds", "splits.fresh")
        or doc
    )
    dev = _deep_get(doc, "dev_seeds", "dev", "toy.dev_seeds", "splits.dev") or {}
    multi = (
        _deep_get(
            doc,
            "splits.replicate17",
            "multi_seed_sets",
            "seed_sets_replication",
            "replication_17",
            "seed_sets",
        )
        or {}
    )

    def _pick_n(block: Any, n_val: int) -> Mapping[str, Any]:
        if not isinstance(block, Mapping):
            return {}
        for key in (f"N={n_val}", f"n={n_val}", f"n{n_val}", f"N{n_val}", str(n_val)):
            if isinstance(block.get(key), Mapping):
                return block[key]
        by_n = block.get("by_n") or block.get("per_n")
        if isinstance(by_n, Mapping):
            for key in (f"N={n_val}", f"n={n_val}", f"n{n_val}", str(n_val)):
                if isinstance(by_n.get(key), Mapping):
                    return by_n[key]
        return {}

    def _arm_stats(n_block: Mapping[str, Any], arm_names: Sequence[str]) -> Mapping[str, Any]:
        for name in arm_names:
            val = n_block.get(name)
            if isinstance(val, Mapping):
                return val
        for container_key in ("summary", "arms", "methods", "candidates"):
            arms = n_block.get(container_key)
            if isinstance(arms, Mapping):
                for name in arm_names:
                    val = arms.get(name)
                    if isinstance(val, Mapping):
                        return val
        return n_block if "per_slider_retention_mean" in n_block or "mean_retention" in n_block else {}

    def _per_seed_sd(n_block: Mapping[str, Any]) -> float | None:
        ps = n_block.get("per_seed")
        if not isinstance(ps, list) or len(ps) < 2:
            return None
        vals: list[float] = []
        for row in ps:
            if not isinstance(row, Mapping):
                continue
            cand_row = (
                row.get("candidate")
                if isinstance(row.get("candidate"), Mapping)
                else (
                    row.get("v42")
                    if isinstance(row.get("v42"), Mapping)
                    else _deep_get(row, "methods.candidate", "arms.candidate", "methods.v42", "arms.v42")
                )
            )
            if isinstance(cand_row, Mapping):
                m = _as_float(_first_present(cand_row, "mean_retention", "per_slider_retention_mean", "mean"))
                if m is not None:
                    vals.append(m)
        if len(vals) < 2:
            return None
        mu = sum(vals) / len(vals)
        var = sum((x - mu) ** 2 for x in vals) / (len(vals) - 1)
        return math.sqrt(max(0.0, var))

    rows_by_n: dict[int, dict[str, Any]] = {}
    for n_val in (2, 3, 4, 6, 8):
        nb = _pick_n(fresh, n_val)
        if not nb:
            continue
        v42 = _arm_stats(nb, ("candidate", "v42", "v4.2", "v7", "v42_anchored_ridge", "champion"))
        naive = _arm_stats(nb, ("naive_avg_killed", "naive_avg", "naive_weight_averaging", "naive", "weight_avg"))
        mirage = _arm_stats(nb, ("mirage_global_only_killed", "mirage", "global_only", "global_ensemble_only", "mirage_merge"))
        oracle = _arm_stats(nb, ("joint_oracle", "oracle", "jointly_trained_oracle"))
        ens = _arm_stats(nb, ("ensemble_sum", "ensemble", "uncompressed_sum"))
        sd_val = _as_float(_first_present(v42, "per_slider_retention_sd", "mean_retention_sd", "retention_sd", "sd"))
        if sd_val is None:
            sd_val = _per_seed_sd(nb)
        rows_by_n[n_val] = {
            "mean": _as_float(_first_present(v42, "per_slider_retention_mean", "retention_mean", "mean_retention", "mean")),
            "worst": _as_float(_first_present(v42, "per_slider_retention_worst", "retention_worst", "worst_retention", "worst", "min")),
            "cross_interference": _as_float(_first_present(v42, "cross_interference", "cross_interf")),
            "unrelated_drift": _as_float(_first_present(v42, "unrelated_drift", "drift")),
            "size_vs_single": _as_float(_first_present(v42, "size_vs_single", "merged_size_vs_single", "size_ratio")),
            "oracle_gap": _as_float(_first_present(v42, "oracle_gap")),
            "naive_mean": _as_float(_first_present(naive, "per_slider_retention_mean", "retention_mean", "mean_retention", "mean")),
            "mirage_worst": _as_float(_first_present(mirage, "min_block_retention", "per_slider_retention_worst", "retention_worst", "worst_retention", "worst")),
            "oracle_mean": _as_float(_first_present(oracle, "per_slider_retention_mean", "retention_mean", "mean_retention", "mean")),
            "ensemble_mean": _as_float(_first_present(ens, "per_slider_retention_mean", "retention_mean", "mean_retention", "mean")),
            "sd": sd_val,
            "n_seeds": _as_int(_first_present(v42, "n_seeds", "seeds_total", "num_seeds"))
            or (len(fresh.get("seeds", [])) if isinstance(fresh, Mapping) and isinstance(fresh.get("seeds"), list) else None),
        }

    # Check top-level N=4 summary if not nested under by_n
    n4 = rows_by_n.get(4, {})
    if not n4 and isinstance(doc.get("summary"), Mapping):
        s = doc["summary"]
        n4 = {
            "mean": _as_float(_first_present(s, "n4_mean", "per_slider_retention_mean", "mean_retention")),
            "worst": _as_float(_first_present(s, "n4_worst", "per_slider_retention_worst", "worst_retention")),
            "cross_interference": _as_float(_first_present(s, "cross_interference")),
            "unrelated_drift": _as_float(_first_present(s, "unrelated_drift")),
            "size_vs_single": _as_float(_first_present(s, "size_vs_single", "n4_size_vs_single")),
            "oracle_gap": _as_float(_first_present(s, "oracle_gap")),
            "naive_mean": _as_float(_first_present(s, "n4_naive_mean", "naive_mean")),
            "sd": _as_float(_first_present(s, "sd", "n4_sd")),
            "n_seeds": _as_int(_first_present(s, "n_seeds", "seeds_total")),
        }
        if n4.get("mean") is not None:
            rows_by_n[4] = n4

    # Success bar at N=4: mean >= 0.90, worst >= 0.80, size <= 2.0x, beats naive by >= 0.20
    fresh_n4_block = _pick_n(fresh, 4)
    bar = (
        (fresh_n4_block.get("success_bar") if isinstance(fresh_n4_block, Mapping) else None)
        or _deep_get(doc, "success_bar", "fresh_seeds.success_bar", "splits.fresh.by_n.4.success_bar", "summary.success_bar")
    )
    bar_passed: bool | None = None
    if isinstance(bar, Mapping) and isinstance(bar.get("passed"), bool):
        bar_passed = bar["passed"]
    elif isinstance(bar, bool):
        bar_passed = bar
    elif n4.get("mean") is not None and n4.get("worst") is not None:
        size_ok = n4.get("size_vs_single") is None or n4["size_vs_single"] <= 2.0
        naive_ok = n4.get("naive_mean") is None or (n4["mean"] - n4["naive_mean"]) >= 0.20
        bar_passed = (n4["mean"] >= 0.90) and (n4["worst"] >= 0.80) and size_ok and naive_ok

    seed_sets_count = None
    if isinstance(multi, Mapping):
        seed_sets_count = _as_int(_first_present(multi, "num_seed_sets", "count", "n_seed_sets"))
        if seed_sets_count is None and isinstance(multi.get("seeds"), list):
            seed_sets_count = len(multi["seeds"])
        if seed_sets_count is None and isinstance(multi.get("sets"), list):
            seed_sets_count = len(multi["sets"])
    elif isinstance(multi, list):
        seed_sets_count = len(multi)

    rep_n4_block = _pick_n(multi, 4)
    rep_v42 = _arm_stats(rep_n4_block, ("candidate", "v42", "v4.2", "v7", "champion")) if rep_n4_block else {}
    rep_bar = rep_n4_block.get("success_bar") if isinstance(rep_n4_block, Mapping) else None
    rep_n6_block = _pick_n(multi, 6)
    rep_v42_n6 = _arm_stats(rep_n6_block, ("candidate", "v42", "v4.2", "v7", "champion")) if rep_n6_block else {}

    dev_n4 = _pick_n(dev, 4)
    dev_v42 = _arm_stats(dev_n4, ("candidate", "v42", "v4.2", "v7", "champion")) if dev_n4 else {}
    return {
        "rows_by_n": rows_by_n,
        "n4": n4,
        "dev_n4_mean": _as_float(_first_present(dev_v42, "per_slider_retention_mean", "mean_retention", "mean")),
        "dev_n4_worst": _as_float(_first_present(dev_v42, "per_slider_retention_worst", "worst_retention", "worst")),
        "rep_n4_mean": _as_float(_first_present(rep_v42, "per_slider_retention_mean", "mean_retention", "mean")),
        "rep_n4_worst": _as_float(_first_present(rep_v42, "per_slider_retention_worst", "worst_retention", "worst")),
        "rep_n6_mean": _as_float(_first_present(rep_v42_n6, "per_slider_retention_mean", "mean_retention", "mean")),
        "rep_n6_worst": _as_float(_first_present(rep_v42_n6, "per_slider_retention_worst", "worst_retention", "worst")),
        "rep_n4_passed": rep_bar.get("passed") if isinstance(rep_bar, Mapping) else None,
        "success_bar_passed": bar_passed,
        "seed_sets_count": seed_sets_count,
        "multi_seed_summary": multi if isinstance(multi, Mapping) else {},
    }


def _extract_anima_metrics(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize real 224-branch Anima JSON fields from merging/iter210_v42_assembled.py."""
    core = _deep_get(doc, "v42_core", "core", "anima_core") or doc
    n2 = _deep_get(core, "n2", "n2_moonlit_dusk", "moonlit_dusk") or _deep_get(doc, "n2", "n2_moonlit_dusk") or {}
    n3 = _deep_get(core, "n3", "n3_moonlit_dusk_candlelit", "moonlit_dusk_third") or _deep_get(doc, "n3", "n3_moonlit_dusk_candlelit") or {}
    rescale = _deep_get(doc, "strength_rescaling", "v42_core.strength_rescaling", "rescaling") or {}
    n10 = _deep_get(doc, "n10_battery", "n10", "battery_n10") or {}

    def _unpack_run(block: Any) -> dict[str, Any]:
        if not isinstance(block, Mapping):
            return {}
        cand = block.get("v42") if isinstance(block.get("v42"), Mapping) else block
        controls = block.get("controls") if isinstance(block.get("controls"), Mapping) else {}
        naive = controls.get("naive_avg") or block.get("naive_avg") or {}
        mirage = controls.get("mirage") or controls.get("global_only") or block.get("mirage") or {}
        per_slider = cand.get("block_contribution_retention") or cand.get("per_slider_retention") or {}
        dusk = None
        if isinstance(per_slider, Mapping):
            for k, v in per_slider.items():
                if "dusk" in k.lower():
                    dusk = _as_float(v if not isinstance(v, Mapping) else _first_present(v, "mean", "min", "retention"))
                    break
        dusk = dusk if dusk is not None else _as_float(
            _first_present(cand, "dusk_canary", "dusk_retention", "dusk_contrib", "canary_retention")
        )
        return {
            "ensemble_mean": _as_float(_first_present(cand, "ensemble_retention_mean", "ensemble_retention", "ensemble_mean")),
            "min_branch": _as_float(
                _first_present(cand, "min_branch_retention", "ensemble_retention_min", "min_branch", "final_min_score", "worst_score")
            ),
            "p05_branch": _as_float(_first_present(cand, "p05_branch_retention", "p05")),
            "dusk_canary": dusk,
            "per_slider_min": _as_float(_first_present(cand, "block_contrib_min", "per_slider_min", "min_block_retention")),
            "per_slider_mean": _as_float(_first_present(cand, "block_contrib_mean", "per_slider_mean", "mean_block_retention")),
            "size_vs_summed": _as_float(_first_present(cand, "size_vs_summed_singles", "size_vs_summed")),
            "size_vs_single": _as_float(_first_present(cand, "size_vs_single")),
            "branches_evaluated": _as_int(_first_present(cand, "branches_evaluated", "num_branches", "branch_count")),
            "naive_dusk": _as_float(_first_present(naive, "dusk_canary", "dusk_retention", "canary_retention", "ensemble_retention")) if isinstance(naive, Mapping) else None,
            "mirage_dusk": _as_float(_first_present(mirage, "dusk_canary", "dusk_retention", "canary_retention", "block_contrib_min", "min_block_retention")) if isinstance(mirage, Mapping) else None,
        }

    ranges_raw = (
        _deep_get(n10, "ranges", "by_range", "branch_ranges")
        or _deep_get(doc, "ranges", "branch_ranges")
        or {}
    )
    ranges: dict[str, dict[str, Any]] = {}
    if isinstance(ranges_raw, Mapping):
        for rname, rval in ranges_raw.items():
            if not isinstance(rval, Mapping):
                continue
            base = rval.get("base") or rval.get("v42_base") or rval
            rep = rval.get("repaired") or rval.get("worst_first_repair") or rval
            rep_branches_raw = _first_present(rep, "repaired_branches", "repaired_count")
            rep_count = len(rep_branches_raw) if isinstance(rep_branches_raw, list) else _as_int(rep_branches_raw)
            ranges[str(rname)] = {
                "base_min": _as_float(_first_present(base, "min_branch_retention", "min_branch", "ensemble_retention_min", "initial_min_score")),
                "base_mean": _as_float(_first_present(base, "ensemble_retention_mean", "ensemble_retention", "mean")),
                "repaired_min": _as_float(_first_present(rep, "min_branch_retention", "min_branch", "repaired_min", "final_min_score")),
                "repaired_mean": _as_float(_first_present(rep, "ensemble_retention_mean", "ensemble_retention", "repaired_mean")),
                "below_98": _as_int(_first_present(rep, "branches_below_098", "below_98", "count_below_098", "final_below_floor")),
                "below_90": _as_int(_first_present(rep, "branches_below_090", "below_90", "count_below_090")),
                "repaired_count": rep_count,
                "size_vs_summed": _as_float(_first_present(rep, "size_vs_summed_singles", "size_vs_summed")),
            }

    overall_n10 = n10.get("overall") if isinstance(n10.get("overall"), Mapping) else n10
    repaired_n10 = n10.get("worst_first_repair") if isinstance(n10.get("worst_first_repair"), Mapping) else overall_n10
    fp8 = n10.get("scaled_fp8") if isinstance(n10.get("scaled_fp8"), Mapping) else {}
    fp8_overall = fp8.get("overall") if isinstance(fp8.get("overall"), Mapping) else {}
    fp8_hardest = fp8.get("hardest_range") if isinstance(fp8.get("hardest_range"), Mapping) else {}
    fp8_storage = fp8.get("storage") if isinstance(fp8.get("storage"), Mapping) else {}
    unscaled_fp8 = n10.get("unscaled_fp8") if isinstance(n10.get("unscaled_fp8"), Mapping) else {}
    triple = n10.get("triple_crossings") if isinstance(n10.get("triple_crossings"), Mapping) else {}
    incr = n10.get("incremental_merge_in") if isinstance(n10.get("incremental_merge_in"), Mapping) else {}
    audit = n10.get("audit_draws") if isinstance(n10.get("audit_draws"), Mapping) else {}
    audit_sfp8_overall = _deep_get(audit, "repaired_scaled_fp8.overall") or {}
    shift = n10.get("shift_scale") if isinstance(n10.get("shift_scale"), Mapping) else {}

    n10_rep_raw = _first_present(repaired_n10, "repaired_branches", "repaired_count")
    n10_rep_count = len(n10_rep_raw) if isinstance(n10_rep_raw, list) else _as_int(n10_rep_raw)
    skip_killed = bool(_deep_get(doc, "provenance.skip_killed_controls")) or bool(unscaled_fp8.get("skipped"))

    n2_sfp8_min = _as_float(
        _deep_get(n2, "scaled_fp8.overall.min_combined_branch_retention", "scaled_fp8.min_branch_retention")
    ) if isinstance(n2, Mapping) else None
    n2_audit_min = _as_float(
        _deep_get(n2, "audit_draws.overall.min_combined_branch_retention", "audit_draws.min_branch_retention")
    ) if isinstance(n2, Mapping) else None
    n3_sfp8_min = _as_float(
        _deep_get(n3, "scaled_fp8.overall.min_combined_branch_retention", "scaled_fp8.min_branch_retention")
    ) if isinstance(n3, Mapping) else None

    return {
        "n2": _unpack_run(n2),
        "n3": _unpack_run(n3),
        "n2_sfp8_min": n2_sfp8_min,
        "n2_audit_min": n2_audit_min,
        "n3_sfp8_min": n3_sfp8_min,
        "strength_rescaling_min": _as_float(_first_present(rescale, "min_retention", "worst_retention", "min")) if isinstance(rescale, Mapping) else None,
        "strength_rescaling_mean": _as_float(_first_present(rescale, "mean_retention", "mean")) if isinstance(rescale, Mapping) else None,
        "n10_base_min": _as_float(_first_present(repaired_n10, "initial_min_score")),
        "n10_min_branch": _as_float(_first_present(repaired_n10, "min_branch_retention", "repaired_min_branch", "min_branch", "final_min_score")),
        "n10_mean": _as_float(_first_present(repaired_n10, "ensemble_retention_mean", "ensemble_retention", "mean")),
        "n10_dusk_min": _as_float(_first_present(repaired_n10, "dusk_canary_min", "dusk_canary")),
        "n10_repaired_branches": n10_rep_count,
        "n10_below_98": _as_int(_first_present(repaired_n10, "branches_below_098", "below_98", "final_below_floor")),
        "n10_size_vs_summed": _as_float(_first_present(repaired_n10, "size_vs_summed_singles", "size_vs_summed")),
        "n10_size_vs_single": _as_float(_first_present(repaired_n10, "size_vs_single")),
        "n10_hardest_192_223": ranges.get("192-223") or ranges.get("192_223") or {},
        "ranges": ranges,
        "scaled_fp8_min": _as_float(_first_present(fp8, "min_branch_retention", "min_retention", "min")),
        "scaled_fp8_delta": _as_float(_first_present(fp8, "roundtrip_delta", "max_delta", "delta")),
        "scaled_fp8_below_98": _as_int(_first_present(fp8_overall, "branches_below_0_98_combined", "branches_below_098")),
        "scaled_fp8_hardest_min": _as_float(_first_present(fp8_hardest, "min_combined_branch_retention", "min_branch_retention")),
        "scaled_fp8_compression": _as_float(_first_present(fp8_storage, "compression_vs_fp32", "compression_ratio")),
        "scaled_fp8_bytes": _as_int(_first_present(fp8_storage, "total_fp8_bytes", "fp8_total_bytes")),
        "unscaled_fp8_min": None if unscaled_fp8.get("skipped") else _as_float(_first_present(unscaled_fp8, "min_branch_retention", "min_retention", "min")),
        "triple_crossings_min": _as_float(_first_present(triple, "min_retention", "worst_retention", "min")),
        "incremental_merge_min": _as_float(_first_present(incr, "min_retention", "worst_retention", "min")),
        "audit_draws_min": _as_float(_first_present(audit, "min_branch_retention", "min_retention", "min")),
        "audit_sfp8_min": _as_float(_first_present(audit_sfp8_overall, "min_combined_branch_retention", "min_branch_retention")) if isinstance(audit_sfp8_overall, Mapping) else None,
        "shift_scale_min": _as_float(_first_present(shift, "min_branch_retention", "min_retention", "min")),
        "skip_killed_controls": skip_killed,
    }


def _extract_failure_cases(doc: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    failures: list[str] = []
    hypotheses: list[str] = []
    raw_fc = _first_present(doc, "failure_cases", "failure_diagnostics", "hardest_cases")
    if isinstance(raw_fc, list):
        for item in raw_fc[:12]:
            if isinstance(item, str) and item.strip():
                failures.append(item.strip())
            elif isinstance(item, Mapping):
                label = _first_present(item, "summary", "description", "case", "branch", "id")
                val = _as_float(_first_present(item, "retention", "min_retention", "delta", "score"))
                if label is not None:
                    failures.append(f"{label}" + (f" (retention={val:.4f})" if val is not None else ""))
    elif isinstance(raw_fc, Mapping):
        for key, val in list(raw_fc.items())[:8]:
            if isinstance(val, (str, int, float)):
                failures.append(f"{key}: {val}")
            elif isinstance(val, list) and val:
                failures.append(f"{key}: {json.dumps(val[:3], sort_keys=True)}")

    # Surface worst N=10 scaled-FP8 per-branch outliers (e.g. b217, b123) and top non-killed stress delta
    per_branch = _deep_get(doc, "n10_battery.per_branch")
    if isinstance(per_branch, list):
        fp8_rows = [
            b for b in per_branch
            if isinstance(b, Mapping) and _as_float(b.get("fp8")) is not None and _as_float(b.get("fp8")) < 0.98
        ]
        fp8_rows.sort(key=lambda b: float(b["fp8"]))
        for b in fp8_rows[:2]:
            idx = b.get("idx")
            rng = b.get("range", "?")
            rung = b.get("rung", "?")
            rep_v = _as_float(b.get("rep"))
            fp8_v = _as_float(b.get("fp8"))
            wslider = b.get("worst_slider", "?")
            entry = (
                f"N=10 sFP8 outlier Branch {idx} ({rng}, {rung}, worst={wslider}): "
                f"rep={_fmt_num(rep_v)} -> sFP8={_fmt_num(fp8_v)}"
            )
            if entry not in failures:
                failures.append(entry)

    stress_deltas = _deep_get(doc, "failure_diagnostics.worst_stress_deltas")
    if isinstance(stress_deltas, list):
        non_killed = [
            s for s in stress_deltas
            if isinstance(s, Mapping) and not bool(s.get("killed_family")) and _as_float(s.get("min_combined_delta")) is not None
        ]
        if non_killed:
            top_s = min(non_killed, key=lambda s: float(s["min_combined_delta"]))
            entry = (
                f"Worst non-killed stress delta: {top_s.get('stress', '?')} "
                f"(min_combined_delta={_fmt_delta(_as_float(top_s.get('min_combined_delta')))})"
            )
            if entry not in failures:
                failures.append(entry)

    raw_hyp = _first_present(doc, "next_hypotheses", "follow_up_hypotheses", "hypotheses")
    if isinstance(raw_hyp, list):
        for item in raw_hyp[:10]:
            if isinstance(item, str) and item.strip():
                hypotheses.append(item.strip())
    return failures, hypotheses


def parse_result_file(path: Path, repo_root: Path) -> ParsedResult:
    doc, sha256, size_bytes = load_result_json(path)
    _check_killed_family(doc, path)
    resolved = path.resolve()
    try:
        rel_path = resolved.relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        rel_path = resolved.name

    iter_id = _extract_iter_id(resolved, doc)
    suite = _detect_suite(doc, resolved)
    candidate_id = str(_first_present(doc, "candidate_id", "candidate", "name") or f"cand_merge_{_slugify(iter_id)}")
    control_id = str(
        _first_present(doc, "control_id", "baseline_id")
        or ("naive_weight_averaging" if suite == "toy" else "global_only_mirage_refit")
    )
    hypothesis = str(_first_present(doc, "hypothesis", "description", "title") or f"{iter_id} ({suite})")
    verdict = str(_first_present(doc, "verdict", "status") or "BASELINE").upper()
    if verdict not in {"KEEP", "KILL", "REFINE", "BASELINE", "PASS", "FAIL"}:
        verdict = "BASELINE"

    wall_seconds = (
        _as_float(
            _deep_get(
                doc,
                "total_wall_seconds",
                "wall_seconds",
                "runtime.wall_seconds",
                "cost.wall_seconds",
                "timing.wall_seconds",
            )
        )
        or 0.0
    )
    gpu_seconds = _as_float(_deep_get(doc, "gpu_seconds", "runtime.gpu_seconds", "cost.gpu_seconds", "timing.gpu_seconds")) or 0.0
    gpu_model = str(_deep_get(doc, "gpu_model", "runtime.gpu_model", "hardware.gpu_model", "device") or "cpu")

    if suite == "toy":
        tm = _extract_toy_metrics(doc)
        n4 = tm["n4"]
        parts = []
        if n4.get("mean") is not None:
            parts.append(f"N=4 mean={_fmt_num(n4['mean'])}")
        if n4.get("worst") is not None:
            parts.append(f"worst={_fmt_num(n4['worst'])}")
        if n4.get("size_vs_single") is not None:
            parts.append(f"size={_fmt_ratio(n4['size_vs_single'])}")
        if n4.get("naive_mean") is not None:
            parts.append(f"naive={_fmt_num(n4['naive_mean'])}")
        if tm.get("seed_sets_count"):
            rep_txt = f"{tm['seed_sets_count']} seed sets"
            if tm.get("rep_n4_mean") is not None:
                rep_txt += f" (N=4 {_fmt_num(tm['rep_n4_mean'])}/{_fmt_num(tm.get('rep_n4_worst'))})"
            parts.append(rep_txt)
        summary_text = ", ".join(parts) or "toy run recorded"
    else:
        am = _extract_anima_metrics(doc)
        parts = []
        if am.get("n10_min_branch") is not None:
            base_part = f"{_fmt_num(am['n10_base_min'])}->" if am.get("n10_base_min") is not None else ""
            parts.append(f"N=10 min={base_part}{_fmt_num(am['n10_min_branch'])}")
        if am.get("n10_repaired_branches") is not None:
            parts.append(f"rep={am['n10_repaired_branches']}")
        if am.get("n10_size_vs_summed") is not None:
            parts.append(f"size={_fmt_ratio(am['n10_size_vs_summed'])}")
        if am.get("scaled_fp8_min") is not None:
            parts.append(f"sFP8={_fmt_num(am['scaled_fp8_min'])}")
        if am.get("audit_draws_min") is not None:
            parts.append(f"audit={_fmt_num(am['audit_draws_min'])}")
        if am["n2"].get("dusk_canary") is not None:
            parts.append(f"N=2 dusk={_fmt_num(am['n2']['dusk_canary'])}")
        summary_text = ", ".join(parts) or "real Anima 224-branch run recorded"

    failures, hypotheses = _extract_failure_cases(doc)
    return ParsedResult(
        path=resolved,
        rel_path=rel_path,
        sha256=sha256,
        size_bytes=size_bytes,
        iter_id=iter_id,
        suite=suite,
        candidate_id=candidate_id,
        control_id=control_id,
        hypothesis=hypothesis,
        verdict=verdict,
        wall_seconds=max(0.0, wall_seconds),
        gpu_seconds=max(0.0, gpu_seconds),
        gpu_model=gpu_model,
        doc=doc,
        summary_text=summary_text,
        failure_cases=failures,
        next_hypotheses=hypotheses,
    )


def _git_head_sha(repo_root: Path) -> str:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL, text=True
        ).strip()
        if re.fullmatch(r"[0-9a-f]{7,40}", sha):
            return sha
    except (OSError, subprocess.CalledProcessError):
        pass
    return "0" * 40


def _fmt_delta(val: float | None, digits: int = 4) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{val:+.{digits}f}"


def _anima_rank_key(r: ParsedResult, am: Mapping[str, Any]) -> tuple[Any, ...]:
    """Deterministic higher-is-better ranking across ALL frozen N=2/N=3/N=10 FP32, sFP8, and audit floors."""
    rep_min = am.get("n10_min_branch")
    sfp8_min = am.get("scaled_fp8_min")
    audit_min = am.get("audit_draws_min")
    n2_sfp8 = am.get("n2_sfp8_min")
    n3_sfp8 = am.get("n3_sfp8_min")
    triple_min = am.get("triple_crossings_min")
    incr_min = am.get("incremental_merge_min")
    size_sum = am.get("n10_size_vs_summed")
    rep_cnt = am.get("n10_repaired_branches")
    fp8_ratio = am.get("scaled_fp8_compression")
    not_killed = 0 if r.verdict in ("KILL", "FAIL") else 1
    meets_floor = 1 if (rep_min is not None and rep_min >= 0.978) else 0
    all_scale_vals = [v for v in (rep_min, sfp8_min, audit_min, n2_sfp8, n3_sfp8) if v is not None]
    all_scale_floor = min(all_scale_vals) if all_scale_vals else -1e9
    return (
        not_killed,
        meets_floor,
        round(all_scale_floor, 4),
        round(sfp8_min if sfp8_min is not None else -1e9, 4),
        round(n3_sfp8 if n3_sfp8 is not None else -1e9, 4),
        round(n2_sfp8 if n2_sfp8 is not None else -1e9, 4),
        round(audit_min if audit_min is not None else -1e9, 4),
        round(triple_min if triple_min is not None else -1e9, 4),
        round(incr_min if incr_min is not None else -1e9, 4),
        round(rep_min if rep_min is not None else -1e9, 4),
        -(round(size_sum, 4) if size_sum is not None else 1e9),
        -(rep_cnt if rep_cnt is not None else 10**6),
        -(round(fp8_ratio, 4) if fp8_ratio is not None else 1e9),
    )


def rank_anima_results(anima_results: Sequence[ParsedResult]) -> list[tuple[ParsedResult, dict[str, Any]]]:
    pairs = [(r, _extract_anima_metrics(r.doc)) for r in anima_results]
    return sorted(pairs, key=lambda pair: _anima_rank_key(pair[0], pair[1]), reverse=True)


def evaluate_anima_promotion_gates(
    cand_am: Mapping[str, Any],
    base_am: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate frozen Gate 1 (strict non-regression) and Gate 2 (material win) against baseline."""
    gate1_failures: list[str] = []

    b_rep, c_rep = base_am.get("n10_min_branch"), cand_am.get("n10_min_branch")
    if b_rep is not None and (c_rep is None or c_rep < b_rep - 0.002):
        gate1_failures.append(f"n10_min_branch {c_rep} < {b_rep - 0.002:.6f}")
    c_dusk = cand_am.get("n2", {}).get("dusk_canary") if isinstance(cand_am.get("n2"), Mapping) else None
    if c_dusk is not None and c_dusk < 0.98:
        gate1_failures.append(f"n2.dusk_canary {c_dusk:.6f} < 0.980000")
    c_rescale = cand_am.get("strength_rescaling_min")
    if c_rescale is not None and c_rescale < 0.97:
        gate1_failures.append(f"strength_rescaling_min {c_rescale:.6f} < 0.970000")
    b_n2_fp8, c_n2_fp8 = base_am.get("n2_sfp8_min"), cand_am.get("n2_sfp8_min")
    if b_n2_fp8 is not None and c_n2_fp8 is not None and c_n2_fp8 < b_n2_fp8 - 0.005:
        gate1_failures.append(f"n2_sfp8_min {c_n2_fp8:.6f} < {b_n2_fp8 - 0.005:.6f}")
    b_n3_fp8, c_n3_fp8 = base_am.get("n3_sfp8_min"), cand_am.get("n3_sfp8_min")
    if b_n3_fp8 is not None and c_n3_fp8 is not None and c_n3_fp8 < b_n3_fp8 - 0.005:
        gate1_failures.append(f"n3_sfp8_min {c_n3_fp8:.6f} < {b_n3_fp8 - 0.005:.6f}")
    b_n2_aud, c_n2_aud = base_am.get("n2_audit_min"), cand_am.get("n2_audit_min")
    if b_n2_aud is not None and c_n2_aud is not None and c_n2_aud < b_n2_aud - 0.005:
        gate1_failures.append(f"n2_audit_min {c_n2_aud:.6f} < {b_n2_aud - 0.005:.6f}")
    b_fp8, c_fp8 = base_am.get("scaled_fp8_min"), cand_am.get("scaled_fp8_min")
    if b_fp8 is not None and c_fp8 is not None and c_fp8 < b_fp8 - 0.005:
        gate1_failures.append(f"scaled_fp8_min {c_fp8:.6f} < {b_fp8 - 0.005:.6f}")
    b_audit, c_audit = base_am.get("audit_draws_min"), cand_am.get("audit_draws_min")
    if b_audit is not None and c_audit is not None and c_audit < b_audit - 0.005:
        gate1_failures.append(f"audit_draws_min {c_audit:.6f} < {b_audit - 0.005:.6f}")
    b_triple, c_triple = base_am.get("triple_crossings_min"), cand_am.get("triple_crossings_min")
    if b_triple is not None and c_triple is not None and c_triple < b_triple - 0.005:
        gate1_failures.append(f"triple_crossings_min {c_triple:.6f} < {b_triple - 0.005:.6f}")
    b_size, c_size = base_am.get("n10_size_vs_summed"), cand_am.get("n10_size_vs_summed")
    if b_size is not None and c_size is not None and c_size > b_size + 0.03:
        gate1_failures.append(f"n10_size_vs_summed {c_size:.6f} > {b_size + 0.03:.6f}")

    gate2_wins: list[str] = []
    if b_fp8 is not None and c_fp8 is not None and (c_fp8 - b_fp8) >= 0.005:
        gate2_wins.append(f"scaled FP8 min {b_fp8:.4f} -> {c_fp8:.4f} ({c_fp8 - b_fp8:+.4f})")
    if b_audit is not None and c_audit is not None and (c_audit - b_audit) >= 0.003:
        gate2_wins.append(f"audit min {b_audit:.4f} -> {c_audit:.4f} ({c_audit - b_audit:+.4f})")
    if b_rep is not None and c_rep is not None and (c_rep - b_rep) >= 0.001:
        gate2_wins.append(f"N=10 repaired min {b_rep:.4f} -> {c_rep:.4f} ({c_rep - b_rep:+.4f})")
    b_cnt, c_cnt = base_am.get("n10_repaired_branches"), cand_am.get("n10_repaired_branches")
    if b_cnt is not None and c_cnt is not None and (b_cnt - c_cnt) >= 5:
        gate2_wins.append(f"repaired branches {b_cnt} -> {c_cnt} ({c_cnt - b_cnt:+d})")
    if b_size is not None and c_size is not None and (b_size - c_size) >= 0.01:
        gate2_wins.append(f"N=10 size {b_size:.3f}x -> {c_size:.3f}x ({c_size - b_size:+.3f}x)")

    gate1_ok = not gate1_failures
    gate2_ok = bool(gate2_wins)
    return {
        "gate1_ok": gate1_ok,
        "gate1_failures": gate1_failures,
        "gate2_ok": gate2_ok,
        "gate2_wins": gate2_wins,
        "eligible": gate1_ok and gate2_ok,
    }


def _champion_procedure_label(champ_r: ParsedResult | None, promoted: bool) -> str:
    """Resolve the display procedure name (e.g. 'Procedure v4.3' when promoted, else 'Procedure v4.2')."""
    if champ_r is not None and promoted:
        raw_proc = _first_present(champ_r.doc, "procedure", "procedure_version")
        if isinstance(raw_proc, str) and raw_proc.strip():
            proc = raw_proc.strip()
            return proc if proc.lower().startswith("procedure ") else f"Procedure {proc}"
    return "Procedure v4.2"


def resolve_effective_anima_verdicts(
    anima_results: Sequence[ParsedResult],
) -> dict[Path, str]:
    """Derive objective leaderboard/ledger verdicts for real-Anima runs from Gate 1 + Gate 2.

    Verbatim Colab GPU JSONs emitted without ``--verdict`` carry default ``"REFINE"``.
    A non-killed real-Anima climb candidate (verdict not in ``{"KILL", "FAIL", "BASELINE"}``)
    that objectively passes ALL 10/10 Gate 1 non-regression checks AND >= 1 Gate 2 material
    win against the ``iter210`` baseline automatically derives effective verdict ``"KEEP"``.
    Candidates failing any Gate 1 check or having zero Gate 2 wins keep their recorded verdict
    (e.g. ``"REFINE"``). Explicit ``"KILL"`` and ``"FAIL"`` verdicts are NEVER overridden.
    """
    verdicts: dict[Path, str] = {r.path: r.verdict for r in anima_results}
    if not anima_results:
        return verdicts

    ranked = rank_anima_results(anima_results)
    baseline_pair = next(
        ((r, am) for r, am in ranked if r.verdict == "BASELINE"),
        None,
    ) or next(
        ((r, am) for r, am in ranked if r.iter_id == "iter210" or r.candidate_id in ("v4.2", "v42")),
        None,
    )
    if baseline_pair is None:
        return verdicts

    base_r, base_am = baseline_pair
    for cand_r, cand_am in ranked:
        if cand_r.path == base_r.path or cand_r.verdict in ("KILL", "FAIL", "BASELINE"):
            continue
        gates = evaluate_anima_promotion_gates(cand_am, base_am)
        if gates["eligible"]:
            verdicts[cand_r.path] = "KEEP"
    return verdicts


def select_anima_champion(
    anima_results: Sequence[ParsedResult],
) -> dict[str, Any]:
    """Select the current real-Anima champion; promote non-killed candidates clearing ALL frozen Gate 1 + Gate 2 checks."""
    eff_verdicts = resolve_effective_anima_verdicts(anima_results)
    if not anima_results:
        return {
            "champion": None,
            "champion_metrics": None,
            "baseline": None,
            "baseline_metrics": None,
            "promoted": False,
            "procedure_label": "Procedure v4.2",
            "effective_verdicts": eff_verdicts,
            "reason": "no real Anima results on disk",
        }

    ranked = rank_anima_results(anima_results)
    baseline_pair = next(
        ((r, am) for r, am in ranked if r.verdict == "BASELINE"),
        None,
    ) or next(
        ((r, am) for r, am in ranked if r.iter_id == "iter210" or r.candidate_id in ("v4.2", "v42")),
        None,
    )
    if baseline_pair is None:
        top_r, top_am = ranked[0]
        is_promoted = top_r.verdict in ("KEEP", "PASS")
        return {
            "champion": top_r,
            "champion_metrics": top_am,
            "baseline": None,
            "baseline_metrics": None,
            "promoted": is_promoted,
            "procedure_label": _champion_procedure_label(top_r, is_promoted),
            "effective_verdicts": eff_verdicts,
            "reason": "highest-ranked real Anima candidate",
        }

    base_r, base_am = baseline_pair

    def _beats_baseline(r: ParsedResult, am: Mapping[str, Any]) -> tuple[bool, list[str]]:
        # Never promote KILL, FAIL, or baseline itself; non-killed climb candidates promote
        # strictly by clearing ALL 10/10 Gate 1 non-regression checks AND >= 1 Gate 2 win.
        if r.path == base_r.path or r.verdict in ("KILL", "FAIL"):
            return False, []
        gates = evaluate_anima_promotion_gates(am, base_am)
        return bool(gates["eligible"]), list(gates["gate2_wins"])

    for cand_r, cand_am in ranked:
        ok, win_reasons = _beats_baseline(cand_r, cand_am)
        if ok:
            return {
                "champion": cand_r,
                "champion_metrics": cand_am,
                "baseline": base_r,
                "baseline_metrics": base_am,
                "promoted": True,
                "procedure_label": _champion_procedure_label(cand_r, True),
                "effective_verdicts": eff_verdicts,
                "reason": "; ".join(win_reasons),
            }

    return {
        "champion": base_r,
        "champion_metrics": base_am,
        "baseline": base_r,
        "baseline_metrics": base_am,
        "promoted": False,
        "procedure_label": _champion_procedure_label(base_r, False),
        "effective_verdicts": eff_verdicts,
        "reason": "Procedure v4.2 baseline stands as overall Champion (no non-killed climb candidate beat all frozen N=2/N=3/N=10 FP32+sFP8+audit gates without regression)",
    }


def render_leaderboard_md(results: Sequence[ParsedResult], repo_root: Path, generated_at: str) -> str:
    """Render cofounder's exact Sliders Merge Leaderboard Markdown from verified result files."""
    core_sha = _git_head_sha(repo_root)
    toy_results = [r for r in results if r.suite == "toy"]
    anima_results = [r for r in results if r.suite == "anima_real"]
    ranked_anima = rank_anima_results(anima_results)
    champ_info = select_anima_champion(anima_results)
    champ_r: ParsedResult | None = champ_info["champion"]
    champ_am: dict[str, Any] | None = champ_info["champion_metrics"]
    base_r: ParsedResult | None = champ_info["baseline"]
    base_am: dict[str, Any] | None = champ_info["baseline_metrics"]
    champ_path = champ_r.path if champ_r is not None else None
    eff_verdicts: dict[Path, str] = champ_info.get("effective_verdicts", {})

    def _eff_verdict(res: ParsedResult) -> str:
        return eff_verdicts.get(res.path, res.verdict)

    champ_proc = str(champ_info.get("procedure_label") or _champion_procedure_label(champ_r, bool(champ_info["promoted"])))
    champ_label = (
        f"`{champ_r.iter_id}` (`{champ_r.candidate_id}`, {champ_proc}) — **PROMOTED over v4.2**"
        if (champ_r is not None and champ_info["promoted"])
        else (f"`{champ_r.iter_id}` (`{champ_r.candidate_id}`)" if champ_r is not None else "Procedure v4.2 (`pending real GPU run`)")
    )

    lines: list[str] = [
        "# Sliders Merge Leaderboard",
        "",
        "Generated deterministically by `merging/export_leaderboard.py` strictly from verified on-disk `results/iter*.json` artifacts.",
        "**Evidence rule:** A claim without a result file on disk does not exist.",
        "",
        f"- **Lane:** Particle Slider Merging (`slider_seat` / `merge`)",
        f"- **Current Champion:** {champ_label}",
        f"- **Champion Procedure:** [PROCEDURE.md](PROCEDURE.md) ({champ_proc})",
        f"- **Research Ledger:** [LEDGER.md](LEDGER.md)",
        f"- **Core SHA:** `{core_sha[:12]}` · **Generated:** `{generated_at}` · **Verified Result Files:** `{len(results)}`",
        "",
        "---",
        "",
        f"## 1. Champion {champ_proc} & Current Standing",
        "",
    ]

    if champ_r is not None and champ_am is not None:
        status_note = (
            f"**PROMOTED NEW CHAMPION:** `{champ_r.iter_id}` (`{champ_r.candidate_id}`, sha256 `{champ_r.sha256[:12]}`) — {champ_info['reason']}."
            if champ_info["promoted"]
            else f"**CURRENT CHAMPION:** `{champ_r.iter_id}` (`{champ_r.candidate_id}`, sha256 `{champ_r.sha256[:12]}`) — {champ_info['reason']}."
        )
        lines.extend([status_note, ""])
        if len(ranked_anima) > 1 and not champ_info["promoted"]:
            # Surface Pareto frontier leaders transparently while baseline stands as overall Champion
            best_sfp8 = max(
                ((r, am) for r, am in ranked_anima if am.get("scaled_fp8_min") is not None),
                key=lambda pair: pair[1]["scaled_fp8_min"],
                default=None,
            )
            best_eff = max(
                ((r, am) for r, am in ranked_anima if am.get("n10_size_vs_summed") is not None and (am.get("n10_min_branch") or 0.0) >= 0.978),
                key=lambda pair: (
                    -round(pair[1]["n10_size_vs_summed"], 4),
                    -(pair[1].get("n10_repaired_branches") if pair[1].get("n10_repaired_branches") is not None else 10**6),
                    _anima_rank_key(pair[0], pair[1]),
                ),
                default=None,
            )
            pareto_bits: list[str] = []
            if best_sfp8 is not None:
                br, bam = best_sfp8
                pareto_bits.append(
                    f"Best N=10 Scaled FP8: `{br.iter_id}` (`{br.candidate_id}`) at `{_fmt_num(bam.get('scaled_fp8_min'))}` (audit+sFP8 `{_fmt_num(bam.get('audit_sfp8_min'))}`)"
                )
            if best_eff is not None:
                er, eam = best_eff
                fp8_mb = f", `{eam['scaled_fp8_bytes'] / 1_000_000:.2f} MB` FP8" if eam.get("scaled_fp8_bytes") else ""
                pareto_bits.append(
                    f"Best N=10 Efficiency: `{er.iter_id}` (`{er.candidate_id}`) at `{eam.get('n10_repaired_branches')}` repairs / `{_fmt_ratio(eam.get('n10_size_vs_summed'), 3)}` summed{fp8_mb}"
                )
            if toy_results:
                best_toy = max(
                    ((r, _extract_toy_metrics(r.doc)) for r in toy_results),
                    key=lambda pair: (
                        pair[1]["n4"].get("mean") if pair[1]["n4"].get("mean") is not None else -1e9,
                        pair[1]["n4"].get("worst") if pair[1]["n4"].get("worst") is not None else -1e9,
                    ),
                    default=None,
                )
                if best_toy is not None and best_toy[1]["n4"].get("mean") is not None:
                    tr, ttm = best_toy
                    pareto_bits.append(
                        f"Best Toy N=4: `{tr.iter_id}` (`{tr.candidate_id}`) at `{_fmt_num(ttm['n4'].get('mean'))}` / `{_fmt_num(ttm['n4'].get('worst'))}`"
                    )
            if pareto_bits:
                lines.extend([f"- **Pareto Frontier Leaders:** " + " · ".join(pareto_bits), ""])
        if champ_info["promoted"] and base_r is not None and base_am is not None:
            def _sub(a: float | None, b: float | None) -> float | None:
                return (a - b) if (a is not None and b is not None) else None

            c_cnt, b_cnt = champ_am.get("n10_repaired_branches"), base_am.get("n10_repaired_branches")
            cnt_delta = f"{c_cnt - b_cnt:+d}" if (c_cnt is not None and b_cnt is not None) else "—"
            lines.extend([
                f"| Frozen Metric (224-Branch Anima N=10) | Baseline `{base_r.iter_id}` (`{base_r.candidate_id}`) | Champion `{champ_r.iter_id}` (`{champ_r.candidate_id}`) | Delta |",
                "| :--- | :---: | :---: | :---: |",
                f"| Base Min Branch (pre-repair) | `{_fmt_num(base_am.get('n10_base_min'))}` | `{_fmt_num(champ_am.get('n10_base_min'))}` | `{_fmt_delta(_sub(champ_am.get('n10_base_min'), base_am.get('n10_base_min')))}` |",
                f"| Repaired Min Branch (all 224) | `{_fmt_num(base_am.get('n10_min_branch'))}` | `{_fmt_num(champ_am.get('n10_min_branch'))}` | `{_fmt_delta(_sub(champ_am.get('n10_min_branch'), base_am.get('n10_min_branch')))}` |",
                f"| Repaired Branches Count | `{b_cnt if b_cnt is not None else '—'}` | `{c_cnt if c_cnt is not None else '—'}` | `{cnt_delta}` |",
                f"| Size vs Summed Singles | `{_fmt_ratio(base_am.get('n10_size_vs_summed'), 3)}` | `{_fmt_ratio(champ_am.get('n10_size_vs_summed'), 3)}` | `{_fmt_delta(_sub(champ_am.get('n10_size_vs_summed'), base_am.get('n10_size_vs_summed')), 3)}` |",
                f"| Scaled FP8 Min Branch | `{_fmt_num(base_am.get('scaled_fp8_min'))}` | `{_fmt_num(champ_am.get('scaled_fp8_min'))}` | `{_fmt_delta(_sub(champ_am.get('scaled_fp8_min'), base_am.get('scaled_fp8_min')))}` |",
                f"| Scaled FP8 Hardest `192–223` Min | `{_fmt_num(base_am.get('scaled_fp8_hardest_min'))}` | `{_fmt_num(champ_am.get('scaled_fp8_hardest_min'))}` | `{_fmt_delta(_sub(champ_am.get('scaled_fp8_hardest_min'), base_am.get('scaled_fp8_hardest_min')))}` |",
                f"| Unseen Audit Draws Min | `{_fmt_num(base_am.get('audit_draws_min'))}` | `{_fmt_num(champ_am.get('audit_draws_min'))}` | `{_fmt_delta(_sub(champ_am.get('audit_draws_min'), base_am.get('audit_draws_min')))}` |",
                f"| Unseen Audit + Scaled FP8 Min | `{_fmt_num(base_am.get('audit_sfp8_min'))}` | `{_fmt_num(champ_am.get('audit_sfp8_min'))}` | `{_fmt_delta(_sub(champ_am.get('audit_sfp8_min'), base_am.get('audit_sfp8_min')))}` |",
                "",
            ])

    lines.extend([
        "1. **Block-union** (never weight-average; preserves independent per-slider routing & strength rescaling)",
        "2. **Attention-mass-weighted particle clustering** (`attention_mass` + deterministic weighted Lloyd `weighted_centers`)",
        "3. **Gradient-importance hidden pruning** (1st-order Taylor saliency on `||W_u h||^2`)",
        "4. **Per-source `W_d` rank factorisation** (independent per-source SVD; never shared `W_d` basis)",
        "5. **Per-branch anchored ridge / TSVD refit** (anchor weights normalized by target energy; ridge/TSVD conditioning mandatory — plain LS explodes to `-28.6`)",
        "6. **Scalar alpha check** (checks ensemble + worst-branch retention; vector alpha is killed)",
        "7. **Worst-first repair + optional scaled FP8 storage** (closes 224-branch floor incl. hardest `192–223`; unscaled FP8 is killed)",
    ])
    if champ_info["promoted"] and "v4.3" in champ_proc.lower():
        lines.append(
            "8. **Procedure v4.3 extensions (`particle_slider_merging.v43`):** exact Procedure v4.2 + `per_row` scaled FP8 delegation for `N <= 3` (zero regression on N=2/N=3/rescaling/triples), paired with 3-fold leak-free minimax ridge-CV + cov-weighted `up`-SVD, 3-way leak-free `x_train`-only FP8 gate (`per_row` / `group_32_pure` / OOF-gated `group_32_refit`), and exact full-space (`G_U = up_q^T up_q`) OOF+jitter FP8-guarded worst-first repair for `N >= 4`."
        )
    lines.extend([
        "",
        "---",
        "",
        "## 2. Real Anima 224-Branch Standings (`Moonlit`, `Dusk` Canary, `N=3`)",
        "",
    ])

    if ranked_anima:
        lines.extend([
            "| Rank | Iter | Candidate | GPU | N=2 Ens / Min / Dusk | N=2 sFP8 / Audit | N=3 Ens / Min / Dusk | N=3 sFP8 | Size vs Summed | Rescale x0.5/x1.5 | Result SHA-256 |",
            "| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for rank_idx, (r, am) in enumerate(ranked_anima, start=1):
            n2 = am["n2"]
            n3 = am["n3"]
            n2_txt = f"{_fmt_num(n2.get('ensemble_mean'))} / {_fmt_num(n2.get('min_branch'))} / {_fmt_num(n2.get('dusk_canary'))}"
            n2_sfp8_aud = f"{_fmt_num(am.get('n2_sfp8_min'))} / {_fmt_num(am.get('n2_audit_min'))}"
            n3_txt = f"{_fmt_num(n3.get('ensemble_mean'))} / {_fmt_num(n3.get('min_branch'))} / {_fmt_num(n3.get('dusk_canary'))}"
            n3_sfp8 = _fmt_num(am.get("n3_sfp8_min"))
            sz = _fmt_ratio(n3.get("size_vs_summed") or n2.get("size_vs_summed"), 3)
            rs = _fmt_num(am.get("strength_rescaling_min") or am.get("strength_rescaling_mean"))
            badge = " ★" if champ_path == r.path else ""
            lines.append(
                f"| {rank_idx} | `{r.iter_id}` | `{r.candidate_id}`{badge} | `{r.gpu_model}` | {n2_txt} | {n2_sfp8_aud} | {n3_txt} | {n3_sfp8} | {sz} | {rs} | `{r.sha256[:12]}` |"
            )
    else:
        lines.append("_No real Anima 224-branch `results/iter*.json` artifacts on disk yet._")

    lines.extend([
        "",
        "## 3. Real Anima `N=10` Battery Standings & Hardest Range (`192–223`)",
        "",
    ])
    n10_pairs = [(r, am) for r, am in ranked_anima if am.get("n10_min_branch") is not None or am["ranges"]]
    if n10_pairs:
        lines.extend([
            "### Head-to-Head N=10 Ranking (All 224 Branches)",
            "",
            "| Rank | Iter | Candidate | Verdict | Base Min | Repaired Min | Repaired | Size/Sum | Scaled FP8 Min (Ratio) | Audit Min | Audit+sFP8 | `192–223` Min | Triple | Incr | Shift | SHA-256 |",
            "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for rank_idx, (r, am) in enumerate(n10_pairs, start=1):
            badge = " **CHAMPION**" if champ_path == r.path else ""
            h192 = am.get("n10_hardest_192_223") or {}
            fp8_ratio = f" ({_fmt_ratio(am.get('scaled_fp8_compression'), 3)})" if am.get("scaled_fp8_compression") is not None else ""
            rep_cnt_txt = str(am["n10_repaired_branches"]) if am.get("n10_repaired_branches") is not None else "—"
            lines.append(
                f"| {rank_idx} | `{r.iter_id}` | `{r.candidate_id}` | **{_eff_verdict(r)}**{badge} | "
                f"{_fmt_num(am.get('n10_base_min'))} | **{_fmt_num(am.get('n10_min_branch'))}** | "
                f"{rep_cnt_txt} | {_fmt_ratio(am.get('n10_size_vs_summed'), 3)} | "
                f"**{_fmt_num(am.get('scaled_fp8_min'))}**{fp8_ratio} | "
                f"{_fmt_num(am.get('audit_draws_min'))} | {_fmt_num(am.get('audit_sfp8_min'))} | "
                f"{_fmt_num(h192.get('repaired_min'))} | {_fmt_num(am.get('triple_crossings_min'))} | "
                f"{_fmt_num(am.get('incremental_merge_min'))} | {_fmt_num(am.get('shift_scale_min'))} | "
                f"`{r.sha256[:12]}` |"
            )
        lines.append("")

        for r, am in n10_pairs:
            unscaled_txt = (
                "`skipped (--skip-killed-controls; frozen in iter210)`"
                if am.get("skip_killed_controls") and am.get("unscaled_fp8_min") is None
                else f"`{_fmt_num(am.get('unscaled_fp8_min'))}`"
            )
            lines.extend([
                f"### `{r.iter_id}` · `{r.candidate_id}` (`{r.rel_path}`, sha256 `{r.sha256[:12]}`)",
                "",
                "| N=10 Metric | Measured |",
                "| :--- | :---: |",
                f"| Base Min -> Repaired Min (all 224) | `{_fmt_num(am.get('n10_base_min'))}` -> **`{_fmt_num(am.get('n10_min_branch'))}`** |",
                f"| Repaired Ensemble Mean / Repaired Branches | `{_fmt_num(am.get('n10_mean'))}` / `{am.get('n10_repaired_branches') if am.get('n10_repaired_branches') is not None else '—'}` |",
                f"| Size vs Summed Singles | `{_fmt_ratio(am.get('n10_size_vs_summed'), 3)}` |",
                f"| Scaled FP8 Min Branch (Δ vs FP32 / Ratio) | **`{_fmt_num(am.get('scaled_fp8_min'))}`** (`{_fmt_delta(am.get('scaled_fp8_delta'), 4)}` / `{_fmt_ratio(am.get('scaled_fp8_compression'), 3)}`) |",
                f"| Unscaled FP8 Control Min *(KILLED)* | {unscaled_txt} |",
                f"| Triple Crossings Min | `{_fmt_num(am.get('triple_crossings_min'))}` |",
                f"| Incremental Merge-In Min | `{_fmt_num(am.get('incremental_merge_min'))}` |",
                f"| Unseen Audit Draws Min (Audit + sFP8) | `{_fmt_num(am.get('audit_draws_min'))}` (`{_fmt_num(am.get('audit_sfp8_min'))}`) |",
                f"| Shift/Scale Stress Min | `{_fmt_num(am.get('shift_scale_min'))}` |",
                "",
            ])
            if am["ranges"]:
                lines.extend([
                    "| Branch Range | Base Min | Repaired Min | Repaired Mean | `<0.98` | `<0.90` | Repaired Count | Size vs Summed |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                ])
                for rname, rv in am["ranges"].items():
                    tag = f"**{rname}**" if "192" in rname else rname
                    lines.append(
                        f"| {tag} | {_fmt_num(rv.get('base_min'))} | {_fmt_num(rv.get('repaired_min'))} | "
                        f"{_fmt_num(rv.get('repaired_mean'))} | {rv.get('below_98') if rv.get('below_98') is not None else '—'} | "
                        f"{rv.get('below_90') if rv.get('below_90') is not None else '—'} | "
                        f"{rv.get('repaired_count') if rv.get('repaired_count') is not None else '—'} | "
                        f"{_fmt_ratio(rv.get('size_vs_summed'), 3)} |"
                    )
                lines.append("")
    else:
        lines.append("_No real Anima N=10 battery `results/iter*.json` artifacts on disk yet._")
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 4. CPU Toy Harness Standings (`merging/v7.py`, Untouched Fresh Seeds)",
        "",
        "Success bar at `N=4`: `mean >= 0.90`, `worst >= 0.80`, `size <= 2.0x single`, beats killed naive weight averaging by `>= +0.20`.",
        "",
    ])
    if toy_results:
        lines.extend([
            "| Iter | Candidate | N | Mean Ret | Worst Ret | Cross-Interf | Unrel. Drift | Size vs Single | Oracle Gap | Naive Mean | N=4 Bar | Result SHA-256 |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in toy_results:
            tm = _extract_toy_metrics(r.doc)
            bar_str = "PASS" if tm["success_bar_passed"] is True else ("FAIL" if tm["success_bar_passed"] is False else "—")
            for n_val, row in sorted(tm["rows_by_n"].items()):
                lines.append(
                    f"| `{r.iter_id}` | `{r.candidate_id}` | {n_val} | {_fmt_num(row.get('mean'))} | "
                    f"{_fmt_num(row.get('worst'))} | {_fmt_num(row.get('cross_interference'))} | "
                    f"{_fmt_num(row.get('unrelated_drift'))} | {_fmt_ratio(row.get('size_vs_single'))} | "
                    f"{_fmt_num(row.get('oracle_gap'))} | {_fmt_num(row.get('naive_mean'))} | "
                    f"{bar_str if n_val == 4 else '—'} | `{r.sha256[:12]}` |"
                )

        rep_rows = [(r, _extract_toy_metrics(r.doc)) for r in toy_results if _extract_toy_metrics(r.doc).get("rep_n4_mean") is not None]
        if rep_rows:
            lines.extend([
                "",
                "### Multi-Seed Replication Summary (`17` Untouched Seed Sets)",
                "",
                "| Iter | Candidate | Seed Sets | N=4 Mean / Worst | N=6 Mean / Worst | N=4 Bar | Verdict |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ])
            for r, tm in rep_rows:
                rbar = "PASS" if tm.get("rep_n4_passed") is True else ("FAIL" if tm.get("rep_n4_passed") is False else "—")
                lines.append(
                    f"| `{r.iter_id}` | `{r.candidate_id}` | {tm.get('seed_sets_count') or '—'} | "
                    f"{_fmt_num(tm.get('rep_n4_mean'))} / {_fmt_num(tm.get('rep_n4_worst'))} | "
                    f"{_fmt_num(tm.get('rep_n6_mean'))} / {_fmt_num(tm.get('rep_n6_worst'))} | "
                    f"{rbar} | **{r.verdict}** |"
                )
    else:
        lines.append("_No CPU toy `results/iter*.json` artifacts on disk yet._")

    lines.extend([
        "",
        "---",
        "",
        "## 5. Reference Board (Cofounder Frozen Benchmarks)",
        "",
        "| Reference Arm | Status | N=2 | N=3 | N=4 | N=6 | Notes |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for ref in COFOUNDER_REFERENCE_BOARD:
        lines.append(
            f"| {ref['arm']} | `{ref['status']}` | {ref['n2']} | {ref['n3']} | {ref['n4']} | {ref['n6']} | {ref['notes']} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 6. Climb Iterations Standings",
        "",
        "| Iter | Suite | Candidate | Hypothesis | Frozen Metrics | Verdict | Result File | SHA-256 |",
        "| :--- | :---: | :--- | :--- | :--- | :---: | :--- | :---: |",
    ])
    if results:
        for r in results:
            rv = _eff_verdict(r)
            verdict_txt = f"**{rv}** (CHAMPION)" if (champ_path == r.path and champ_info["promoted"]) else f"**{rv}**"
            lines.append(
                f"| `{r.iter_id}` | `{r.suite}` | `{r.candidate_id}` | {r.hypothesis} | "
                f"{r.summary_text} | {verdict_txt} | `{r.rel_path}` | `{r.sha256[:12]}` |"
            )
    else:
        lines.append("| _pending_ | _—_ | _—_ | _No `results/iter*.json` files yet._ | _—_ | `PENDING` | _—_ | _—_ |")

    lines.extend([
        "",
        "---",
        "",
        "## 7. Permanently Killed Families (Never Re-Enter)",
        "",
        "| Family ID | Killed Approach | Why Killed |",
        "| :--- | :--- | :--- |",
    ])
    for fid, meta in KILLED_FAMILIES.items():
        lines.append(f"| `{fid}` | {meta['label']} | {meta['reason']} |")

    lines.extend([
        "",
        "---",
        "",
        "## 8. Discovered Failure Cases & Next Hypotheses",
        "",
    ])
    all_failures = [(r.iter_id, fc) for r in results for fc in r.failure_cases]
    all_hyps = [(r.iter_id, h) for r in results for h in r.next_hypotheses]
    if all_failures:
        lines.append("### Discovered Failure Cases")
        for iid, fc in all_failures:
            lines.append(f"- **`{iid}`:** {fc}")
        lines.append("")
    if all_hyps:
        lines.append("### Next Climb Hypotheses")
        for iid, hyp in all_hyps:
            lines.append(f"- **`{iid}`:** {hyp}")
        lines.append("")
    if not all_failures and not all_hyps:
        lines.append("_No failure cases or follow-up hypotheses recorded yet._")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def update_ledger_md(ledger_path: Path, results: Sequence[ParsedResult]) -> str:
    """Deterministically refresh the managed tables inside `LEDGER.md`."""
    if not ledger_path.is_file():
        raise EvidenceError(f"LEDGER.md not found at {ledger_path}")
    text = ledger_path.read_text(encoding="utf-8")
    if LEDGER_START_MARKER not in text or LEDGER_END_MARKER not in text:
        raise EvidenceError(f"{ledger_path} missing managed markers {LEDGER_START_MARKER} / {LEDGER_END_MARKER}")

    champ_info = select_anima_champion([r for r in results if r.suite == "anima_real"])
    champ_path = champ_info["champion"].path if (champ_info["champion"] is not None and champ_info["promoted"]) else None
    eff_verdicts: dict[Path, str] = champ_info.get("effective_verdicts", {})

    table_lines = [
        LEDGER_START_MARKER,
        "| Iter | Suite | Candidate | Hypothesis | Result File | SHA-256 | Frozen Metrics Summary | Verdict |",
        "| :--- | :---: | :--- | :--- | :--- | :---: | :--- | :---: |",
    ]
    if results:
        for r in results:
            rv = eff_verdicts.get(r.path, r.verdict)
            verdict_txt = f"**{rv}** (CHAMPION)" if champ_path == r.path else f"**{rv}**"
            table_lines.append(
                f"| `{r.iter_id}` | `{r.suite}` | `{r.candidate_id}` | {r.hypothesis} | "
                f"`{r.rel_path}` | `{r.sha256[:12]}` | {r.summary_text} | {verdict_txt} |"
            )
    else:
        table_lines.append(
            "| _pending_ | _none_ | _none_ | _No `results/iter*.json` artifacts exported yet._ | _—_ | _—_ | _Run `merging/v7.py` / `merging/iter210_v42_assembled.py`, then `merging/export_leaderboard.py`._ | `PENDING` |"
        )
    table_lines.append(LEDGER_END_MARKER)

    before, rest = text.split(LEDGER_START_MARKER, 1)
    _, after = rest.split(LEDGER_END_MARKER, 1)
    updated = before + "\n".join(table_lines) + after

    if FAILURE_START_MARKER in updated and FAILURE_END_MARKER in updated:
        fc_lines = [FAILURE_START_MARKER]
        all_failures = [(r.iter_id, fc) for r in results for fc in r.failure_cases]
        all_hyps = [(r.iter_id, h) for r in results for h in r.next_hypotheses]
        if all_failures:
            fc_lines.append("### Discovered Failure Cases")
            for iid, fc in all_failures:
                fc_lines.append(f"- **`{iid}`:** {fc}")
        if all_hyps:
            if all_failures:
                fc_lines.append("")
            fc_lines.append("### Next Hypotheses")
            for iid, hyp in all_hyps:
                fc_lines.append(f"- **`{iid}`:** {hyp}")
        if not all_failures and not all_hyps:
            fc_lines.append("_Pending initial v4.2 CPU toy and real 224-branch Anima N=10 diagnostic runs._")
        fc_lines.append(FAILURE_END_MARKER)
        f_before, f_rest = updated.split(FAILURE_START_MARKER, 1)
        _, f_after = f_rest.split(FAILURE_END_MARKER, 1)
        updated = f_before + "\n".join(fc_lines) + f_after

    return updated


def _ensure_forge_importable(repo_root: Path) -> None:
    forge_src = repo_root / "packages" / "particle-sliders-forge" / "src"
    if str(forge_src) not in sys.path:
        sys.path.insert(0, str(forge_src))


def emit_forge_evidence(
    results: Sequence[ParsedResult],
    repo_root: Path,
    *,
    generated_at: str,
    evidence_use: str = "confirmatory",
) -> dict[str, Any]:
    """Emit schema-valid Forge `psf-receipt-v1` + `psf-readout-v1` records for each result file."""
    _ensure_forge_importable(repo_root)
    from particle_sliders_forge.promotion import clopper_pearson_ci
    from particle_sliders_forge.schemas import (
        atomic_write_json,
        canonical_bytes,
        format_sha256,
        load_json_strict,
        require_valid_document,
        sha256_canonical,
    )

    defaults = load_json_strict(repo_root / "research" / "selections" / "defaults.json")
    pg = defaults["particlegan"]
    core_sha = _git_head_sha(repo_root)
    pg_release = f"{pg['version']}:{pg['preset']}"
    receipts_dir = repo_root / "research" / "evidence" / "receipts" / "slider_seat" / "merge"
    readouts_dir = repo_root / "research" / "evidence" / "readouts"

    written_receipts: list[str] = []
    written_readouts: list[str] = []

    # Resolve frozen same-cohort real-Anima control baseline (e.g. from iter210_v42_anima_real.json)
    # so climb candidates run with --skip-killed-controls inherit the exact paired control cleanly.
    frozen_anima_ctrl_naive: tuple[float, str] | None = None
    frozen_anima_ctrl_mirage: tuple[float, str] | None = None
    for cand_r in results:
        if cand_r.suite != "anima_real":
            continue
        cand_am = _extract_anima_metrics(cand_r.doc)
        is_base = cand_r.iter_id == "iter210" or cand_r.verdict == "BASELINE"
        if cand_am["n2"].get("naive_dusk") is not None and (frozen_anima_ctrl_naive is None or is_base):
            frozen_anima_ctrl_naive = (cand_am["n2"]["naive_dusk"], cand_r.iter_id)
        if cand_am["n2"].get("mirage_dusk") is not None and (frozen_anima_ctrl_mirage is None or is_base):
            frozen_anima_ctrl_mirage = (cand_am["n2"]["mirage_dusk"], cand_r.iter_id)

    for r in results:
        slug = _slugify(f"{r.iter_id}_{r.suite}_{r.sha256[:8]}")
        attempt_id = f"att_merge_{slug}"
        readout_id = f"rd_merge_{slug}"
        study_id = f"st_merge_{r.suite}_v42"

        if r.suite == "toy":
            tm = _extract_toy_metrics(r.doc)
            n4 = tm["n4"]
            val = n4.get("mean")
            if val is None:
                # Fallback to first available N
                first_row = next(iter(tm["rows_by_n"].values()), {})
                val = first_row.get("mean")
            ctrl = n4.get("naive_mean")
            worst = n4.get("worst")
            sd = n4.get("sd") or 0.0
            seeds_total = max(1, int(n4.get("n_seeds") or tm.get("seed_sets_count") or 5))
            passed = tm["success_bar_passed"] is not False and r.verdict not in ("FAIL", "KILL")
            seeds_passed = seeds_total if passed else 0
            pm_name = "toy_n4_per_slider_retention_mean"
            probe_id = "probe_merge_v42_toy"
            cap_ids = ["cap_multi_slider_per_concept_retention"]
            concept = "v42-toy-multi-slider-merge"
            judge_id = "local:v42_toy_retention_fp64"
            metric_version = "v42-toy-v7-v1"
            model_rev = "routed-particle-toy-v7"
            holdout_disc = (
                f"untouched-fresh-seeds-{seeds_total}"
                + (f"-{tm['seed_sets_count']}sets" if tm.get("seed_sets_count") else "")
            )
            tuning_disc = "tuned-on-dev-seeds-only-validated-on-untouched-fresh-seeds"
            veto_gates = {
                "finite_metrics": "PASS",
                "killed_family_veto": "PASS",
                "n4_success_bar": "PASS" if passed else "FAIL",
                "mirage_merge_veto": "PASS" if (worst is None or worst >= 0.80) else "FAIL",
                "size_budget": "PASS" if (n4.get("size_vs_single") is None or n4["size_vs_single"] <= 2.0) else "FAIL",
            }
            compact_diag = {
                "iter_id": r.iter_id,
                "n4": n4,
                "seed_sets_count": tm.get("seed_sets_count"),
                "dev_n4_mean": tm.get("dev_n4_mean"),
                "dev_n4_worst": tm.get("dev_n4_worst"),
                "result_file": r.rel_path,
                "result_sha256": format_sha256(r.sha256),
            }
        else:
            am = _extract_anima_metrics(r.doc)
            val = am.get("n10_min_branch")
            pm_name = "anima_224_n10_min_branch_retention"
            if val is None:
                val = am["n3"].get("ensemble_mean") or am["n2"].get("ensemble_mean")
                pm_name = "anima_224_ensemble_retention"
            prefer_naive = "naive" in r.control_id.lower()
            inherited_ctrl_from: str | None = None
            if prefer_naive:
                ctrl = am["n2"].get("naive_dusk") if am["n2"].get("naive_dusk") is not None else am["n2"].get("mirage_dusk")
                if ctrl is None and frozen_anima_ctrl_naive is not None:
                    ctrl, inherited_ctrl_from = frozen_anima_ctrl_naive
                elif ctrl is None and frozen_anima_ctrl_mirage is not None:
                    ctrl, inherited_ctrl_from = frozen_anima_ctrl_mirage
            else:
                ctrl = am["n2"].get("mirage_dusk") if am["n2"].get("mirage_dusk") is not None else am["n2"].get("naive_dusk")
                if ctrl is None and frozen_anima_ctrl_mirage is not None:
                    ctrl, inherited_ctrl_from = frozen_anima_ctrl_mirage
                elif ctrl is None and frozen_anima_ctrl_naive is not None:
                    ctrl, inherited_ctrl_from = frozen_anima_ctrl_naive
            sd = 0.0
            seeds_total = 1
            passed = r.verdict not in ("FAIL", "KILL") and (val is not None and val >= 0.90)
            seeds_passed = seeds_total if passed else 0
            probe_id = "probe_merge_v42_anima_224"
            cap_ids = [
                "cap_high_branch_merge_floor_resilience",
                "cap_merged_slider_strength_rescaling",
            ]
            concept = "v42-anima-224branch-merge"
            judge_id = "local:anima_224_block_retention_fp64"
            metric_version = "v42-anima-224-v1"
            model_rev = "anima-turbo-routed-particles-v1"
            holdout_disc = "disjoint-held-and-unseen-audit-draws-224-branches"
            tuning_disc = "procedure-v42-fixed-protocol-worst-first-repair"
            veto_gates = {
                "finite_metrics": "PASS",
                "killed_family_veto": "PASS",
                "dusk_canary_survival": "PASS"
                if (am["n2"].get("dusk_canary") is None or am["n2"]["dusk_canary"] >= 0.90)
                else "FAIL",
                "scaled_fp8_fidelity": "PASS"
                if (am.get("scaled_fp8_min") is None or am["scaled_fp8_min"] >= 0.90)
                else "FAIL",
                "strength_rescaling": "PASS"
                if (am.get("strength_rescaling_min") is None or am["strength_rescaling_min"] >= 0.90)
                else "FAIL",
            }
            compact_diag = {
                "iter_id": r.iter_id,
                "n2": am["n2"],
                "n3": am["n3"],
                "n2_sfp8_min": am.get("n2_sfp8_min"),
                "n2_audit_min": am.get("n2_audit_min"),
                "n3_sfp8_min": am.get("n3_sfp8_min"),
                "n10_base_min": am.get("n10_base_min"),
                "n10_min_branch": am.get("n10_min_branch"),
                "n10_mean": am.get("n10_mean"),
                "n10_repaired_branches": am.get("n10_repaired_branches"),
                "n10_size_vs_summed": am.get("n10_size_vs_summed"),
                "hardest_192_223": am.get("n10_hardest_192_223"),
                "scaled_fp8_min": am.get("scaled_fp8_min"),
                "scaled_fp8_compression": am.get("scaled_fp8_compression"),
                "audit_draws_min": am.get("audit_draws_min"),
                "audit_sfp8_min": am.get("audit_sfp8_min"),
                "strength_rescaling_min": am.get("strength_rescaling_min"),
                "skip_killed_controls": am.get("skip_killed_controls"),
                "inherited_frozen_control_from": inherited_ctrl_from,
                "result_file": r.rel_path,
                "result_sha256": format_sha256(r.sha256),
            }

        paired_delta = round(val - ctrl, 6) if (val is not None and ctrl is not None) else None
        primary_metric: dict[str, Any] | None = None
        if val is not None:
            primary_metric = {
                "name": pm_name,
                "value": round(val, 6),
                "control_value": round(ctrl, 6) if ctrl is not None else None,
                "paired_delta": paired_delta,
                "min_margin": round(abs(paired_delta), 6) if paired_delta is not None else None,
            }

        forge_verdict = "PASS" if (passed and val is not None) else ("UNMEASURED" if val is None else "FAIL")
        unmeasured_cases = 0 if val is not None else 1

        receipt_doc: dict[str, Any] = {
            "schema": "psf-receipt-v1",
            "attempt_id": attempt_id,
            "track": "slider_seat",
            "stage": "merge",
            "evidence_use": evidence_use,
            "study_id": study_id,
            "candidate_id": r.candidate_id,
            "control_id": r.control_id,
            "probe_id": probe_id,
            "theory_ids": ["th_v42_anchored_ridge_merge"],
            "capability_ids": cap_ids,
            "compat_key": format_sha256(
                sha256_canonical({
                    "attempt_id": attempt_id,
                    "result_sha256": r.sha256,
                    "pg": pg_release,
                    "judge_id": judge_id,
                })
            ),
            "provenance": {
                "core_sha": core_sha,
                "judge_id": judge_id,
                "particlegan": {
                    "version": pg["version"],
                    "preset": pg["preset"],
                    "sources_sha256": pg["sources_sha256"],
                },
                "product": {
                    "repo": "HyperGAN/particle-sliders",
                    "commit": core_sha,
                    "model_rev": model_rev,
                },
                "runtime": {
                    "python": f"{sys.version_info.major}.{sys.version_info.minor}",
                    "gpu_model": r.gpu_model,
                    "deterministic_scope": r.suite == "toy",
                },
            },
            "artifacts": {
                "result_json": {
                    "path": r.rel_path,
                    "bytes": r.size_bytes,
                    "sha256": format_sha256(r.sha256),
                },
            },
            "outcome": {
                "exec_status": "completed",
                "verdict": forge_verdict,
                "veto_gates": veto_gates,
                "primary_metric": primary_metric,
                "unmeasured_cases": unmeasured_cases,
                "diagnostics": compact_diag,
            },
            "cost": {
                "wall_seconds": round(r.wall_seconds, 4),
                "gpu_seconds": round(r.gpu_seconds, 4),
                "usd_spent": 0.0,
                "judge_calls": 0,
                "judge_cache_hits": 0,
            },
            "command_argv": [
                "python3",
                "packages/particle-slider-merging/merging/export_leaderboard.py",
                "--result-file",
                r.rel_path,
                "--emit-forge-evidence",
            ],
            "log_sha256": format_sha256(r.sha256),
        }

        require_valid_document(receipt_doc, expected_schema="psf-receipt-v1")
        if len(canonical_bytes(receipt_doc)) >= MAX_FORGE_JSON_BYTES:
            raise EvidenceError(f"emitted receipt {attempt_id} exceeds {MAX_FORGE_JSON_BYTES} byte limit")

        receipt_path = receipts_dir / f"{attempt_id}.json"
        atomic_write_json(receipt_path, receipt_doc)
        written_receipts.append(receipt_path.relative_to(repo_root).as_posix())

        receipt_hash = format_sha256(sha256_canonical(receipt_doc))
        ci_lo, ci_hi = clopper_pearson_ci(seeds_passed, seeds_total, alpha=0.05)
        sign_p = round(2.0 * (0.5 ** seeds_total), 6) if (seeds_total >= 5 and seeds_passed == seeds_total) else 1.0

        readout_doc: dict[str, Any] = {
            "schema": "psf-readout-v1",
            "readout_id": readout_id,
            "study_id": study_id,
            "track": "slider_seat",
            "evidence_use": evidence_use,
            "candidate_id": r.candidate_id,
            "control_id": r.control_id,
            "cohort": {
                "track": "slider_seat",
                "modality": "merge",
                "product": "HyperGAN/particle-sliders",
                "model_rev": model_rev,
                "concept": concept,
                "budget_updates": 0,
                "particlegan_release": pg_release,
                "metric_version": metric_version,
                "judge_id": judge_id,
            },
            "provenance": {
                "core_sha": core_sha,
                "particlegan": {
                    "version": pg["version"],
                    "preset": pg["preset"],
                    "sources_sha256": pg["sources_sha256"],
                },
            },
            "attempt_hashes": {attempt_id: receipt_hash},
            "verdict": forge_verdict,
            "summary": {
                "seeds_total": seeds_total,
                "seeds_passed": seeds_passed,
                "seed_pass_ci_95": [round(ci_lo, 6), round(ci_hi, 6)],
                "unmeasured_cases": unmeasured_cases,
                "primary_metric": (
                    {
                        "name": pm_name,
                        "mean": round(val, 6),
                        "sd": round(sd, 6),
                        "control_mean": round(ctrl, 6) if ctrl is not None else None,
                        "paired_delta_mean": paired_delta if paired_delta is not None else 0.0,
                        "paired_delta_sd": 0.0,
                        "sign_p": sign_p,
                    }
                    if val is not None
                    else None
                ),
                "cost_totals": {
                    "wall_seconds": round(r.wall_seconds, 4),
                    "gpu_seconds": round(r.gpu_seconds, 4),
                    "usd_spent": 0.0,
                },
                "tuning_budget_disclosure": tuning_disc,
                "holdout_disclosure": holdout_disc,
            },
            "theory_ids": ["th_v42_anchored_ridge_merge"],
            "capability_ids": cap_ids,
            "probe_ids": [probe_id],
            "created_at": generated_at,
        }

        require_valid_document(readout_doc, expected_schema="psf-readout-v1")
        if len(canonical_bytes(readout_doc)) >= MAX_FORGE_JSON_BYTES:
            raise EvidenceError(f"emitted readout {readout_id} exceeds {MAX_FORGE_JSON_BYTES} byte limit")

        readout_path = readouts_dir / f"{readout_id}.json"
        atomic_write_json(readout_path, readout_doc)
        written_readouts.append(readout_path.relative_to(repo_root).as_posix())

    return {
        "written_receipts": written_receipts,
        "written_readouts": written_readouts,
    }


def collect_result_paths(results_dir: Path | None, explicit_files: Sequence[Path]) -> list[Path]:
    paths: list[Path] = []
    if explicit_files:
        for fp in explicit_files:
            if not fp.is_file():
                raise EvidenceError(
                    f"missing result file on disk: {fp} (a claim without a result file on disk does not exist)"
                )
            paths.append(fp.resolve())
    elif results_dir is not None and results_dir.is_dir():
        paths.extend(sorted(p.resolve() for p in results_dir.glob("iter*.json") if p.is_file()))
    # Deduplicate preserving deterministic order
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="merging/export_leaderboard.py",
        description="Export verified merging results into LEADERBOARD.md, LEDGER.md, and Forge evidence.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (default: auto-detected).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Directory holding results/iter*.json (default: packages/particle-slider-merging/results).",
    )
    parser.add_argument(
        "--result-file",
        type=Path,
        action="append",
        default=[],
        help="Explicit on-disk result JSON file(s) to ingest (repeatable).",
    )
    parser.add_argument(
        "--leaderboard-out",
        type=Path,
        default=None,
        help="Output path for LEADERBOARD.md (default: packages/particle-slider-merging/LEADERBOARD.md).",
    )
    parser.add_argument(
        "--ledger-out",
        type=Path,
        default=None,
        help="Path to LEDGER.md to update in place (default: packages/particle-slider-merging/LEDGER.md).",
    )
    parser.add_argument(
        "--emit-forge-evidence",
        action="store_true",
        help="Write schema-valid psf-receipt-v1 and psf-readout-v1 records into research/evidence/.",
    )
    parser.add_argument(
        "--compile-forge",
        action="store_true",
        help="Run particle_sliders_forge compile + strict validation after exporting.",
    )
    parser.add_argument(
        "--evidence-use",
        choices=("discovery", "confirmatory"),
        default="confirmatory",
        help="Forge evidence_use label for emitted receipts/readouts (default: confirmatory).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate result JSONs and preview export summary without writing any files.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print structured JSON summary to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    repo_root = args.repo_root.resolve()
    pkg_root = repo_root / "packages" / "particle-slider-merging"
    results_dir = args.results_dir.resolve() if args.results_dir else (pkg_root / "results")
    leaderboard_out = args.leaderboard_out.resolve() if args.leaderboard_out else (pkg_root / "LEADERBOARD.md")
    ledger_out = args.ledger_out.resolve() if args.ledger_out else (pkg_root / "LEDGER.md")

    result_paths = collect_result_paths(results_dir, args.result_file)
    if not result_paths:
        raise EvidenceError(
            f"no results/iter*.json files found in {results_dir} (a claim without a result file on disk does not exist)"
        )

    parsed = [parse_result_file(p, repo_root) for p in result_paths]
    generated_at = _utc_now()
    leaderboard_md = render_leaderboard_md(parsed, repo_root, generated_at)
    ledger_md = update_ledger_md(ledger_out, parsed)
    champ_info = select_anima_champion([r for r in parsed if r.suite == "anima_real"])
    champ_r = champ_info["champion"]
    eff_verdicts: dict[Path, str] = champ_info.get("effective_verdicts", {})

    summary: dict[str, Any] = {
        "ok": True,
        "dry_run": bool(args.dry_run),
        "generated_at": generated_at,
        "result_count": len(parsed),
        "champion": {
            "iter_id": champ_r.iter_id if champ_r is not None else None,
            "candidate_id": champ_r.candidate_id if champ_r is not None else None,
            "procedure": champ_info.get("procedure_label", "Procedure v4.2"),
            "promoted": bool(champ_info["promoted"]),
            "reason": champ_info["reason"],
        },
        "results": [
            {
                "iter_id": r.iter_id,
                "suite": r.suite,
                "candidate_id": r.candidate_id,
                "verdict": eff_verdicts.get(r.path, r.verdict),
                "path": r.rel_path,
                "sha256": r.sha256,
                "summary": r.summary_text,
            }
            for r in parsed
        ],
        "leaderboard_path": str(leaderboard_out),
        "ledger_path": str(ledger_out),
    }

    if not args.dry_run:
        leaderboard_out.parent.mkdir(parents=True, exist_ok=True)
        leaderboard_out.write_text(leaderboard_md, encoding="utf-8")
        ledger_out.write_text(ledger_md, encoding="utf-8")

        if args.emit_forge_evidence:
            forge_res = emit_forge_evidence(
                parsed,
                repo_root,
                generated_at=generated_at,
                evidence_use=args.evidence_use,
            )
            summary["forge_evidence"] = forge_res

        if args.compile_forge:
            _ensure_forge_importable(repo_root)
            from particle_sliders_forge.compiler import compile_repo, validate_repo

            comp = compile_repo(repo_root, check_only=False, rebuild_recall_index=False)
            val = validate_repo(repo_root, strict=True, bloat_check=True)
            chk = compile_repo(repo_root, check_only=True, rebuild_recall_index=False)
            summary["forge_compile"] = comp
            summary["forge_validate"] = val
            summary["forge_compile_check"] = chk
            if not val["ok"] or not chk["ok"]:
                summary["ok"] = False

    if args.as_json:
        print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    else:
        mode = "DRY RUN" if args.dry_run else "EXPORTED"
        print(f"[{mode}] Verified {len(parsed)} result file(s):")
        for r in parsed:
            rv = eff_verdicts.get(r.path, r.verdict)
            print(f"  - {r.iter_id} [{r.suite}] {r.candidate_id}: {r.summary_text} ({rv}, sha256={r.sha256[:12]})")
        print(f"  LEADERBOARD.md -> {leaderboard_out}")
        print(f"  LEDGER.md      -> {ledger_out}")
        if "forge_evidence" in summary:
            fe = summary["forge_evidence"]
            print(f"  Forge receipts -> {len(fe['written_receipts'])}, readouts -> {len(fe['written_readouts'])}")
        if "forge_validate" in summary:
            print(f"  Forge validate -> ok={summary['forge_validate']['ok']} errors={summary['forge_validate']['errors']}")

    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except EvidenceError as exc:
        print(f"EvidenceError: {exc}", file=sys.stderr)
        raise SystemExit(2)
