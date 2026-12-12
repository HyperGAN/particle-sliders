"""Stage B frozen confirmatory promotion, exact Clopper-Pearson 95% CIs, and defaults updates."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schemas import atomic_write_json, load_json_strict, require_valid_document


def _log_binom_pmf(n: int, k: int, p: float) -> float:
    return (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log(1.0 - p)
    )


def _logsumexp(values: list[float]) -> float:
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


def _binom_cdf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    terms = [_log_binom_pmf(n, j, p) for j in range(0, k + 1)]
    return min(1.0, math.exp(_logsumexp(terms)))


def _binom_sf_ge(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0 if k <= 0 else 0.0
    if p >= 1.0:
        return 1.0 if k <= n else 0.0
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    terms = [_log_binom_pmf(n, j, p) for j in range(k, n + 1)]
    return min(1.0, math.exp(_logsumexp(terms)))


def clopper_pearson_ci(successes: int, trials: int, *, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided ``(1 - alpha)`` Clopper-Pearson binomial confidence interval (pure stdlib)."""
    if type(successes) is not int or type(trials) is not int:
        raise TypeError("successes and trials must be integers")
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError(f"invalid binomial counts: successes={successes}, trials={trials}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if trials == 0:
        return (0.0, 1.0)

    half_alpha = alpha / 2.0

    # Lower bound: solve P(X >= k | p) = alpha / 2 (strictly increasing in p)
    if successes == 0:
        lower = 0.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _binom_sf_ge(successes, trials, mid) < half_alpha:
                lo = mid
            else:
                hi = mid
        lower = 0.5 * (lo + hi)

    # Upper bound: solve P(X <= k | p) = alpha / 2 (strictly decreasing in p)
    if successes == trials:
        upper = 1.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _binom_cdf(successes, trials, mid) > half_alpha:
                lo = mid
            else:
                hi = mid
        upper = 0.5 * (lo + hi)

    return (round(lower, 6), round(upper, 6))


def preflight_promotion(
    readout: dict[str, Any],
    *,
    direct_confirmatory: bool = False,
    min_seeds: int | None = None,
    min_recall_ci_low: float = 0.75,
    min_specificity_ci_low: float = 0.75,
    max_unmeasured_cases: int = 1,
    require_additive_interaction: bool = False,
) -> dict[str, Any]:
    """Evaluate Stage B promotion eligibility with exact Clopper-Pearson 95% CIs.

    Supports both calibrated J0/J1 screen preflight AND the explicit
    ``direct_confirmatory`` pathway so ``default_adoption`` never deadlocks.
    """
    require_valid_document(readout, expected_schema="psf-readout-v1")
    track = readout["track"]
    summary = readout["summary"]
    seeds_total = int(summary["seeds_total"])
    seeds_passed = int(summary["seeds_passed"])
    unmeasured = int(summary["unmeasured_cases"])
    required_seeds = min_seeds if min_seeds is not None else (5 if track == "core_architecture" else 3)

    reasons: list[str] = []
    checks: dict[str, Any] = {}

    # 1. Verdict & evidence_use checks
    verdict_ok = readout["verdict"] == "PASS"
    checks["verdict_pass"] = verdict_ok
    if not verdict_ok:
        reasons.append(f"readout verdict is {readout['verdict']!r}, expected 'PASS'")

    evidence_ok = readout["evidence_use"] in ("confirmatory", "upstream_settlement")
    checks["confirmatory_evidence"] = evidence_ok
    if not evidence_ok:
        reasons.append(f"readout evidence_use={readout['evidence_use']!r}; Stage B requires 'confirmatory'")

    # 2. Seed sufficiency & Clopper-Pearson 95% CI on seed win rate
    seed_ci = clopper_pearson_ci(seeds_passed, seeds_total, alpha=0.05)
    seeds_ok = seeds_total >= required_seeds and seeds_passed == seeds_total
    checks["seed_sufficiency"] = {
        "ok": seeds_ok,
        "seeds_passed": seeds_passed,
        "seeds_total": seeds_total,
        "required_seeds": required_seeds,
        "clopper_pearson_95_ci": list(seed_ci),
    }
    if not seeds_ok:
        reasons.append(f"seed bar not met: {seeds_passed}/{seeds_total} passed (need {required_seeds}/{required_seeds})")

    # 3. Unmeasured budget
    unmeasured_ok = unmeasured <= max_unmeasured_cases
    checks["unmeasured_cases"] = {"ok": unmeasured_ok, "count": unmeasured, "limit": max_unmeasured_cases}
    if not unmeasured_ok:
        reasons.append(f"unmeasured_cases={unmeasured} exceeds limit {max_unmeasured_cases}")

    # 4. Interaction verdict (required when composing multiple seats)
    interaction = readout.get("interaction_verdict")
    if require_additive_interaction:
        inter_ok = interaction == "additive"
        checks["interaction_verdict"] = {"ok": inter_ok, "value": interaction}
        if not inter_ok:
            reasons.append(f"interaction_verdict={interaction!r}; expected 'additive'")
    elif interaction == "interfere":
        checks["interaction_verdict"] = {"ok": False, "value": interaction}
        reasons.append("interaction_verdict='interfere' blocks promotion")
    else:
        checks["interaction_verdict"] = {"ok": True, "value": interaction}

    # 5. Calibration screen vs direct_confirmatory pathway
    cal = readout.get("calibration")
    if direct_confirmatory:
        pathway = "direct_confirmatory"
        checks["calibration"] = {
            "ok": True,
            "pathway": pathway,
            "note": "bypassed proxy screen via full Stage B multi-seed confirmatory evaluation",
        }
    elif isinstance(cal, dict) and "tp" in cal and "fn" in cal and "tn" in cal and "fp" in cal:
        pathway = "calibrated_screen"
        tp, fn, tn, fp = int(cal["tp"]), int(cal["fn"]), int(cal["tn"]), int(cal["fp"])
        rec_ci = clopper_pearson_ci(tp, tp + fn, alpha=0.05)
        spec_ci = clopper_pearson_ci(tn, tn + fp, alpha=0.05)
        cal_ok = rec_ci[0] >= min_recall_ci_low and spec_ci[0] >= min_specificity_ci_low
        checks["calibration"] = {
            "ok": cal_ok,
            "pathway": pathway,
            "recall_ci_95": list(rec_ci),
            "specificity_ci_95": list(spec_ci),
            "min_recall_ci_low": min_recall_ci_low,
            "min_specificity_ci_low": min_specificity_ci_low,
        }
        if not cal_ok:
            reasons.append(
                f"calibration screen CIs below floor: recall_low={rec_ci[0]:.3f} (min {min_recall_ci_low}), "
                f"specificity_low={spec_ci[0]:.3f} (min {min_specificity_ci_low})"
            )
    else:
        pathway = "missing_calibration"
        checks["calibration"] = {
            "ok": False,
            "pathway": pathway,
            "note": "supply readout.calibration {tp,fn,tn,fp} or use --direct-confirmatory",
        }
        reasons.append("no calibration confusion counts supplied (pass --direct-confirmatory for direct Stage B)")

    return {
        "readout_id": readout["readout_id"],
        "candidate_id": readout["candidate_id"],
        "track": track,
        "pathway": pathway,
        "eligible": not reasons,
        "reasons": reasons,
        "checks": checks,
    }


def promote_readout(
    repo_root: str | Path,
    readout_path: str | Path,
    *,
    preflight_only: bool = False,
    direct_confirmatory: bool = False,
    modality: str | None = None,
    min_seeds: int | None = None,
) -> dict[str, Any]:
    """Run Stage B preflight and (when eligible and not preflight-only) update ``defaults.json``."""
    root = Path(repo_root).resolve()
    rpath = Path(readout_path)
    if not rpath.is_absolute():
        rpath = (root / rpath).resolve()
    readout = require_valid_document(load_json_strict(rpath), expected_schema="psf-readout-v1")
    report = preflight_promotion(readout, direct_confirmatory=direct_confirmatory, min_seeds=min_seeds)

    if preflight_only or not report["eligible"]:
        return {"promoted": False, "preflight_only": preflight_only, "preflight": report}

    defaults_path = root / "research" / "selections" / "defaults.json"
    defaults = require_valid_document(load_json_strict(defaults_path), expected_schema="psf-defaults-v1")

    now = datetime.now(timezone.utc).isoformat()
    target_mod = modality or readout["cohort"]["modality"]
    if readout["track"] == "core_architecture":
        defaults["default_stamp"] = readout["candidate_id"]
    defaults["modality_defaults"][target_mod] = {
        "candidate_id": readout["candidate_id"],
        "readout_id": readout["readout_id"],
        "track": readout["track"],
        "pathway": report["pathway"],
        "promoted_at": now,
    }
    defaults.setdefault("promotion_history", []).append({
        "readout_id": readout["readout_id"],
        "candidate_id": readout["candidate_id"],
        "modality": target_mod,
        "pathway": report["pathway"],
        "promoted_at": now,
    })
    require_valid_document(defaults, expected_schema="psf-defaults-v1")
    atomic_write_json(defaults_path, defaults)
    return {
        "promoted": True,
        "preflight_only": False,
        "defaults_path": str(defaults_path),
        "preflight": report,
    }
