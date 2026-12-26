"""Strength-matched, non-gameable evaluation for slider isolation.

Pure Python standard-library FP64 implementation (zero third-party or GPU
dependencies). Designed to evaluate any modality (image, video, text, audio)
given named signed effect probes and named non-negative collateral drift
metrics measured against an ordinary constant-dial strength sweep.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import dataclass
from enum import Enum
from itertools import repeat
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any, Mapping, Sequence


_SUMPROD = getattr(math, "sumprod", None)


def _dot_fallback(weights: Sequence[float], values: Sequence[float]) -> float:
    return float(sum(w * v for w, v in zip(weights, values, strict=True)))


_DOT = _SUMPROD if _SUMPROD is not None else _dot_fallback


class ArmCategory(str, Enum):
    """Strict isolation arm taxonomy separating sampling-invariant weights."""

    WEIGHTS_PURE = "weights-pure"
    WEIGHTS_CLOCK_BAKED = "weights-clock-baked"
    TIMING = "timing"
    COMBINED = "combined"
    CONTROL = "control"


_CANONICAL_CATEGORY_ORDER: tuple[ArmCategory, ...] = (
    ArmCategory.WEIGHTS_PURE,
    ArmCategory.WEIGHTS_CLOCK_BAKED,
    ArmCategory.TIMING,
    ArmCategory.COMBINED,
    ArmCategory.CONTROL,
)

_STANDARD_LAB_DIALS: dict[str, float] = {
    "dial050": 0.50,
    "dial075": 0.75,
    "dial090": 0.90,
    "raw": 1.00,
    "dial110": 1.10,
    "dial125": 1.25,
    "dial150": 1.50,
}

_LAB_CLOCK_PREFIXES: tuple[str, ...] = (
    "learn-",
    "polish-",
    "relay-",
    "cancel-",
    "post140",
    "post280",
    "end-diag-",
    "training",
)

_LAB_CLOCK_EXACT: frozenset[str] = frozenset({
    "carrier-base",
    "carrier-cancel",
    "carrier-local",
    "carrier-move",
    "carrier-mute",
    "surg-paired-time",
    "surg-paired-time-clean",
})

_LAB_CLOCK_IMPL_MARKERS: tuple[str, ...] = (
    "clock_gate.",
    "polish.",
    "distill.",
    "switch.install",
    "core.reverse",
    "universal/residual/",
    "universal/relay/",
    "universal/carrier/transport.py",
)


def _coerce_category(category: ArmCategory | str) -> ArmCategory:
    if isinstance(category, ArmCategory):
        return category
    try:
        return ArmCategory(str(category))
    except ValueError as exc:
        valid = [c.value for c in _CANONICAL_CATEGORY_ORDER]
        raise ValueError(f"Unknown ArmCategory {category!r}; expected one of {valid}") from exc


def _finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return out


def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Cannot compute quantile of empty sequence")
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def _ci_bounds(values: Sequence[float], alpha: float) -> tuple[float, float] | None:
    if not values:
        return None
    ordered = sorted(values)
    lo_q = 0.5 * alpha
    hi_q = 1.0 - 0.5 * alpha
    return (_quantile_sorted(ordered, lo_q), _quantile_sorted(ordered, hi_q))


def _row_group_label(row: Mapping[str, Any], index: int) -> str:
    group = row.get("group")
    if group is not None and str(group) != "":
        return str(group)
    return str(index)


def _extract_groups(rows: Sequence[Mapping[str, Any]]) -> tuple[tuple[str, ...], list[list[int]]]:
    by_group: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        g = _row_group_label(row, idx)
        by_group.setdefault(g, []).append(idx)
    names = tuple(sorted(by_group))
    return names, [by_group[name] for name in names]


def _group_means(
    rows: Sequence[Mapping[str, Any]],
    group_indices: Sequence[Sequence[int]],
    columns: Sequence[str],
) -> dict[str, tuple[float, ...]]:
    out: dict[str, tuple[float, ...]] = {}
    for col in columns:
        vals: list[float] = []
        for idxs in group_indices:
            total = 0.0
            for i in idxs:
                total += _finite_float(rows[i][col], f"row[{i}][{col!r}]")
            vals.append(total / len(idxs))
        out[col] = tuple(vals)
    return out


def _resolve_reference_dial(
    dial_rows_by_dial: Mapping[float, Sequence[Mapping[str, Any]]],
    reference_dial: float,
) -> float:
    for dial in dial_rows_by_dial:
        if math.isclose(float(dial), reference_dial, rel_tol=0.0, abs_tol=1e-9):
            return dial
    raise ValueError(
        f"reference_dial={reference_dial} not present in dial_rows_by_dial keys "
        f"{sorted(float(k) for k in dial_rows_by_dial)}"
    )


@dataclass(frozen=True)
class EvalConfig:
    """Configuration for strength-matched, multi-metric isolation scoring."""

    effect_probes: tuple[str, ...] = ("m", "m2")
    drift_metrics: tuple[str, ...] = ("gram", "cls")
    min_mean_strength: float = 0.95
    min_probe_ratio: float = 0.90
    min_trimmed_strength: float = 0.95
    max_lost_frac: float = 1.0 / 12.0
    lost_raw_floor: float = 0.5
    lost_ratio_threshold: float = 0.5
    require_positive_median_delta: bool = False
    bootstrap_draws: int = 20000
    bootstrap_seed: int = 33312
    ci_alpha: float = 0.05
    reference_dial: float = 1.0
    min_denom: float = 1e-12

    def __post_init__(self) -> None:
        if not self.effect_probes or len(set(self.effect_probes)) != len(self.effect_probes):
            raise ValueError("effect_probes must be a non-empty tuple of unique field names")
        if not self.drift_metrics or len(set(self.drift_metrics)) != len(self.drift_metrics):
            raise ValueError("drift_metrics must be a non-empty tuple of unique field names")
        for name in (
            "min_mean_strength",
            "min_probe_ratio",
            "min_trimmed_strength",
            "max_lost_frac",
            "lost_raw_floor",
            "lost_ratio_threshold",
            "ci_alpha",
            "reference_dial",
            "min_denom",
        ):
            _finite_float(getattr(self, name), name)
        if not (0.0 <= self.max_lost_frac <= 1.0):
            raise ValueError("max_lost_frac must be in [0, 1]")
        if not (0.0 < self.ci_alpha < 1.0):
            raise ValueError("ci_alpha must be in (0, 1)")
        if self.bootstrap_draws < 0:
            raise ValueError("bootstrap_draws must be >= 0")
        if self.min_denom <= 0.0:
            raise ValueError("min_denom must be > 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "effect_probes": list(self.effect_probes),
            "drift_metrics": list(self.drift_metrics),
            "min_mean_strength": float(self.min_mean_strength),
            "min_probe_ratio": float(self.min_probe_ratio),
            "min_trimmed_strength": float(self.min_trimmed_strength),
            "max_lost_frac": float(self.max_lost_frac),
            "lost_raw_floor": float(self.lost_raw_floor),
            "lost_ratio_threshold": float(self.lost_ratio_threshold),
            "require_positive_median_delta": bool(self.require_positive_median_delta),
            "bootstrap_draws": int(self.bootstrap_draws),
            "bootstrap_seed": int(self.bootstrap_seed),
            "ci_alpha": float(self.ci_alpha),
            "reference_dial": float(self.reference_dial),
            "min_denom": float(self.min_denom),
        }


@dataclass(frozen=True)
class DialCurveMatch:
    """Result of piecewise-linear interpolation on the ordinary dial curve."""

    bracket_count: int
    matched_dial: float | None
    matched_drifts: dict[str, float | None]
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "bracket_count": int(self.bracket_count),
            "matched_dial": None if self.matched_dial is None else float(self.matched_dial),
            "matched_drifts": {
                k: None if v is None else float(v)
                for k, v in self.matched_drifts.items()
            },
            "status": str(self.status),
        }


@dataclass(frozen=True)
class ConceptScore:
    """Single-concept isolation score with strength-matched ratios and CIs."""

    method_id: str
    category: ArmCategory
    concept: str
    num_rows: int
    num_groups: int
    mean_strength: float
    probe_ratios: dict[str, float]
    trimmed_strength: float
    median_effect_delta: float
    positive_on_all: int
    ref_positive_on_all: int
    lost_count: int
    lost_frac: float
    passes_effect_gate: bool
    passes_strict_median: bool
    raw_drift_ratios: dict[str, float]
    matched_drift_ratios: dict[str, float | None]
    matched_worst_drift: float | None
    conservative_head_drift: float | None
    matched_ci95: dict[str, tuple[float, float] | None]
    worst_drift_ci95: tuple[float, float] | None
    conservative_head_ci95: tuple[float, float] | None
    valid_resamples: int
    bracketed_resamples: int
    monotone_dial_resamples: int
    verified_beat: bool
    joint_counts_v2: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "method_id": self.method_id,
            "category": self.category.value,
            "concept": self.concept,
            "num_rows": int(self.num_rows),
            "num_groups": int(self.num_groups),
            "mean_strength": float(self.mean_strength),
            "probe_ratios": {k: float(v) for k, v in self.probe_ratios.items()},
            "trimmed_strength": float(self.trimmed_strength),
            "median_effect_delta": float(self.median_effect_delta),
            "positive_on_all": int(self.positive_on_all),
            "ref_positive_on_all": int(self.ref_positive_on_all),
            "lost_count": int(self.lost_count),
            "lost_frac": float(self.lost_frac),
            "passes_effect_gate": bool(self.passes_effect_gate),
            "passes_strict_median": bool(self.passes_strict_median),
            "raw_drift_ratios": {k: float(v) for k, v in self.raw_drift_ratios.items()},
            "matched_drift_ratios": {
                k: None if v is None else float(v)
                for k, v in self.matched_drift_ratios.items()
            },
            "matched_worst_drift": (
                None if self.matched_worst_drift is None else float(self.matched_worst_drift)
            ),
            "conservative_head_drift": (
                None
                if self.conservative_head_drift is None
                else float(self.conservative_head_drift)
            ),
            "matched_ci95": {
                k: None if v is None else [float(v[0]), float(v[1])]
                for k, v in self.matched_ci95.items()
            },
            "worst_drift_ci95": (
                None
                if self.worst_drift_ci95 is None
                else [float(self.worst_drift_ci95[0]), float(self.worst_drift_ci95[1])]
            ),
            "conservative_head_ci95": (
                None
                if self.conservative_head_ci95 is None
                else [
                    float(self.conservative_head_ci95[0]),
                    float(self.conservative_head_ci95[1]),
                ]
            ),
            "valid_resamples": int(self.valid_resamples),
            "bracketed_resamples": int(self.bracketed_resamples),
            "monotone_dial_resamples": int(self.monotone_dial_resamples),
            "verified_beat": bool(self.verified_beat),
            "joint_counts_v2": {k: int(v) for k, v in self.joint_counts_v2.items()},
        }


@dataclass(frozen=True)
class SuiteScore:
    """Cross-concept worst-case aggregation across all evaluated concepts."""

    method_id: str
    category: ArmCategory
    concepts: tuple[str, ...]
    concept_scores: dict[str, ConceptScore]
    passes_effect_gate_all: bool
    passes_strict_median_all: bool
    verified_beat_all: bool
    worst_concept_drift: float | None
    worst_concept_conservative_drift: float | None
    worst_concept_ci95_hi: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "method_id": self.method_id,
            "category": self.category.value,
            "concepts": list(self.concepts),
            "concept_scores": {k: v.to_dict() for k, v in self.concept_scores.items()},
            "passes_effect_gate_all": bool(self.passes_effect_gate_all),
            "passes_strict_median_all": bool(self.passes_strict_median_all),
            "verified_beat_all": bool(self.verified_beat_all),
            "worst_concept_drift": (
                None if self.worst_concept_drift is None else float(self.worst_concept_drift)
            ),
            "worst_concept_conservative_drift": (
                None
                if self.worst_concept_conservative_drift is None
                else float(self.worst_concept_conservative_drift)
            ),
            "worst_concept_ci95_hi": (
                None if self.worst_concept_ci95_hi is None else float(self.worst_concept_ci95_hi)
            ),
        }


def match_ordinary_curve(
    target_strength: float,
    dial_strengths: Sequence[tuple[float, float]],
    dial_drifts: Mapping[str, Sequence[float]],
) -> DialCurveMatch:
    """Interpolate ordinary drift values at *target_strength* along a dial sweep.

    Uses half-open parameter intervals ``[0, 1)`` for interior segments
    ``idx < D - 2`` and closed ``[0, 1]`` for the final segment ``idx == D - 2``.
    This eliminates double-matching when ``target_strength`` lands exactly on an
    interior dial knot while still detecting genuine non-monotonic multi-brackets.
    """
    metric_names = tuple(dial_drifts.keys())
    empty_drifts: dict[str, float | None] = {m: None for m in metric_names}

    if isinstance(target_strength, bool) or not isinstance(target_strength, (int, float)):
        return DialCurveMatch(0, None, empty_drifts, "invalid")
    target = float(target_strength)
    if not math.isfinite(target) or len(dial_strengths) < 2:
        return DialCurveMatch(0, None, empty_drifts, "invalid")

    n_dials = len(dial_strengths)
    for m, seq in dial_drifts.items():
        if len(seq) != n_dials:
            raise ValueError(
                f"dial_drifts[{m!r}] length {len(seq)} != dial_strengths length {n_dials}"
            )

    indexed: list[tuple[float, float, int]] = []
    seen_dials: set[float] = set()
    for idx, pair in enumerate(dial_strengths):
        dial = float(pair[0])
        strength = float(pair[1])
        if not (math.isfinite(dial) and math.isfinite(strength)):
            return DialCurveMatch(0, None, empty_drifts, "invalid")
        if dial in seen_dials:
            return DialCurveMatch(0, None, empty_drifts, "invalid")
        seen_dials.add(dial)
        indexed.append((dial, strength, idx))
    indexed.sort(key=lambda item: item[0])

    ordered_drifts: dict[str, list[float]] = {}
    for m, seq in dial_drifts.items():
        vals = [float(seq[orig_idx]) for _, _, orig_idx in indexed]
        if any(not math.isfinite(v) for v in vals):
            return DialCurveMatch(0, None, empty_drifts, "invalid")
        ordered_drifts[m] = vals

    hits: list[tuple[float, dict[str, float]]] = []
    n_seg = n_dials - 1
    for seg_idx in range(n_seg):
        lo_dial, ea, _ = indexed[seg_idx]
        hi_dial, eb, _ = indexed[seg_idx + 1]
        step = eb - ea
        if step == 0.0:
            continue
        t = (target - ea) / step
        in_seg = (0.0 <= t < 1.0) if seg_idx < n_seg - 1 else (0.0 <= t <= 1.0)
        if in_seg:
            matched_dial = lo_dial + t * (hi_dial - lo_dial)
            interp = {
                m: ordered_drifts[m][seg_idx]
                + t * (ordered_drifts[m][seg_idx + 1] - ordered_drifts[m][seg_idx])
                for m in metric_names
            }
            hits.append((matched_dial, interp))

    if len(hits) == 1:
        mdial, mdrifts = hits[0]
        return DialCurveMatch(1, mdial, {m: mdrifts[m] for m in metric_names}, "ok")
    if len(hits) > 1:
        return DialCurveMatch(len(hits), None, empty_drifts, "ambiguous")

    strengths_only = [s for _, s, _ in indexed]
    if target < min(strengths_only):
        return DialCurveMatch(0, None, empty_drifts, "below_range")
    if target > max(strengths_only):
        return DialCurveMatch(0, None, empty_drifts, "above_range")
    return DialCurveMatch(0, None, empty_drifts, "invalid")


def passes_effect_gate(
    cand_rows: Sequence[Mapping[str, Any]],
    raw_rows: Sequence[Mapping[str, Any]],
    *,
    config: EvalConfig = EvalConfig(),
) -> dict[str, Any]:
    """Evaluate multi-probe, outlier-resistant effect criteria against reference."""
    n = len(raw_rows)
    if n == 0 or len(cand_rows) != n:
        raise ValueError(f"cand_rows ({len(cand_rows)}) and raw_rows ({n}) must be non-empty and equal length")

    probes = config.effect_probes
    raw_means: dict[str, float] = {}
    cand_means: dict[str, float] = {}
    probe_ratios: dict[str, float] = {}

    for p in probes:
        r_mean = sum(_finite_float(r[p], f"raw[{p!r}]") for r in raw_rows) / n
        c_mean = sum(_finite_float(c[p], f"cand[{p!r}]") for c in cand_rows) / n
        if r_mean <= config.min_denom:
            raise ValueError(
                f"Inconclusive ordinary reference on probe {p!r}: mean={r_mean!r} <= {config.min_denom}"
            )
        raw_means[p] = r_mean
        cand_means[p] = c_mean
        probe_ratios[p] = c_mean / r_mean

    mean_strength = sum(probe_ratios.values()) / len(probes)

    eff_raw: list[float] = []
    eff_cand: list[float] = []
    deltas: list[float] = []
    positive_on_all = 0
    ref_positive_on_all = 0
    lost_count = 0

    for i in range(n):
        r = raw_rows[i]
        c = cand_rows[i]
        er = sum(float(r[p]) / raw_means[p] for p in probes) / len(probes)
        ec = sum(float(c[p]) / raw_means[p] for p in probes) / len(probes)
        eff_raw.append(er)
        eff_cand.append(ec)
        deltas.append(ec - er)
        if all(float(c[p]) > 0.0 for p in probes):
            positive_on_all += 1
        if all(float(r[p]) > 0.0 for p in probes):
            ref_positive_on_all += 1
        if er > config.lost_raw_floor and ec < config.lost_ratio_threshold * er:
            lost_count += 1

    median_effect_delta = float(statistics.median(deltas))
    lost_frac = lost_count / n

    if n >= 4:
        mid_indices = sorted(range(n), key=lambda idx: (deltas[idx], idx))[1:-1]
        trim_ratios: list[float] = []
        trim_valid = True
        for p in probes:
            tr_raw = sum(float(raw_rows[i][p]) for i in mid_indices) / len(mid_indices)
            tr_cand = sum(float(cand_rows[i][p]) for i in mid_indices) / len(mid_indices)
            if tr_raw <= config.min_denom:
                trim_valid = False
                break
            trim_ratios.append(tr_cand / tr_raw)
        trimmed_strength = (
            sum(trim_ratios) / len(trim_ratios) if trim_valid else float("nan")
        )
    else:
        trimmed_strength = mean_strength

    passes_base = (
        mean_strength >= config.min_mean_strength
        and min(probe_ratios.values()) >= config.min_probe_ratio
        and positive_on_all >= ref_positive_on_all
        and math.isfinite(trimmed_strength)
        and trimmed_strength >= config.min_trimmed_strength
        and lost_frac <= config.max_lost_frac + 1e-12
    )
    passes_strict_median = passes_base and (median_effect_delta >= 0.0)
    passes = passes_strict_median if config.require_positive_median_delta else passes_base

    return {
        "mean_strength": float(mean_strength),
        "probe_ratios": {p: float(probe_ratios[p]) for p in probes},
        "trimmed_strength": float(trimmed_strength),
        "median_effect_delta": float(median_effect_delta),
        "positive_on_all": int(positive_on_all),
        "ref_positive_on_all": int(ref_positive_on_all),
        "lost_count": int(lost_count),
        "lost_frac": float(lost_frac),
        "passes": bool(passes),
        "passes_strict_median": bool(passes_strict_median),
    }


def joint_counts_v2(
    cand_rows: Sequence[Mapping[str, Any]],
    raw_rows: Sequence[Mapping[str, Any]],
    dial_rows_by_dial: Mapping[float, Sequence[Mapping[str, Any]]],
    *,
    config: EvalConfig = EvalConfig(),
) -> dict[str, int]:
    """Per-row dominance requiring positive effect and strict improvement on all drifts."""
    n = len(raw_rows)
    if n == 0 or len(cand_rows) != n:
        raise ValueError(f"cand_rows ({len(cand_rows)}) and raw_rows ({n}) must be non-empty and equal length")
    if not dial_rows_by_dial:
        raise ValueError("dial_rows_by_dial must be non-empty")
    for dial, rows in dial_rows_by_dial.items():
        if len(rows) != n:
            raise ValueError(f"dial {dial!r} row count {len(rows)} != {n}")

    probes = config.effect_probes
    drifts = config.drift_metrics

    def _dom_v2(u: Mapping[str, Any], v: Mapping[str, Any]) -> bool:
        for p in probes:
            up = _finite_float(u[p], f"u[{p!r}]")
            vp = _finite_float(v[p], f"v[{p!r}]")
            if up <= 0.0 or up < vp:
                return False
        for d in drifts:
            ud = _finite_float(u[d], f"u[{d!r}]")
            vd = _finite_float(v[d], f"v[{d!r}]")
            if ud >= vd:
                return False
        return True

    wins = 0
    after = 0
    losses = 0
    beaten = 0
    positive_on_all = 0
    dial_list = list(dial_rows_by_dial.values())

    for i in range(n):
        c = cand_rows[i]
        r = raw_rows[i]
        if all(_finite_float(c[p], f"cand[{i}][{p!r}]") > 0.0 for p in probes):
            positive_on_all += 1
        win_i = _dom_v2(c, r)
        loss_i = _dom_v2(r, c)
        chal_i = any(_dom_v2(d_rows[i], c) for d_rows in dial_list)
        if win_i:
            wins += 1
            if not chal_i:
                after += 1
        if loss_i:
            losses += 1
        if chal_i:
            beaten += 1

    return {
        "wins": wins,
        "after": after,
        "losses": losses,
        "beaten_by_some_dial": beaten,
        "positive_on_all": positive_on_all,
        "num_rows": n,
        "num_dials_screened": len(dial_list),
    }


@dataclass(frozen=True)
class _CurveDrawTable:
    """Precomputed ordinary curve strengths & segment reciprocals per valid draw."""

    effs: tuple[tuple[float, ...], ...]
    inv_spans: tuple[tuple[float, ...], ...]
    monotone: tuple[bool, ...]
    monotone_count: int


@dataclass(frozen=True)
class _ConceptBootstrapCache:
    """Precomputed prompt-grouped bootstrap resamples for one concept's ordinary curve."""

    group_names: tuple[str, ...]
    group_indices: tuple[tuple[int, ...], ...]
    sorted_dials: tuple[float, ...]
    valid_draws: tuple[tuple[int, ...], ...]
    raw_probe_sums: dict[str, tuple[float, ...]]
    raw_drift_sums: dict[str, tuple[float, ...]]
    strength_curve: _CurveDrawTable
    probe_curves: tuple[_CurveDrawTable, ...]
    ord_drifts: tuple[tuple[tuple[float, ...], ...], ...]
    ord_drift_diffs: tuple[tuple[tuple[float, ...], ...], ...]
    valid_resamples: int
    monotone_dial_resamples: int


def _make_curve_draw_table(eff_rows: list[tuple[float, ...]]) -> _CurveDrawTable:
    inv_rows: list[tuple[float, ...]] = []
    mono_flags: list[bool] = []
    mono_count = 0
    for row in eff_rows:
        n_seg = len(row) - 1
        inv: list[float] = []
        is_mono = True
        for k in range(n_seg):
            step = row[k + 1] - row[k]
            if step <= 0.0:
                is_mono = False
            inv.append(0.0 if step == 0.0 else 1.0 / step)
        if is_mono:
            mono_count += 1
        inv_rows.append(tuple(inv))
        mono_flags.append(is_mono)
    return _CurveDrawTable(
        effs=tuple(eff_rows),
        inv_spans=tuple(inv_rows),
        monotone=tuple(mono_flags),
        monotone_count=mono_count,
    )


def _build_bootstrap_cache(
    dial_rows_by_dial: Mapping[float, Sequence[Mapping[str, Any]]],
    ref_dial_key: float,
    config: EvalConfig,
) -> _ConceptBootstrapCache:
    raw_rows = dial_rows_by_dial[ref_dial_key]
    group_names, group_idx_lists = _extract_groups(raw_rows)
    group_indices = tuple(tuple(idxs) for idxs in group_idx_lists)
    n_groups = len(group_names)

    sorted_dials = tuple(sorted(dial_rows_by_dial.keys(), key=float))
    n_dials = len(sorted_dials)
    probes = config.effect_probes
    drifts = config.drift_metrics
    all_cols = probes + drifts

    dial_group_means = {
        dial: _group_means(dial_rows_by_dial[dial], group_indices, all_cols)
        for dial in sorted_dials
    }
    raw_gm = dial_group_means[ref_dial_key]

    draws_count = config.bootstrap_draws
    if draws_count == 0:
        empty_curve = _CurveDrawTable((), (), (), 0)
        return _ConceptBootstrapCache(
            group_names=group_names,
            group_indices=group_indices,
            sorted_dials=sorted_dials,
            valid_draws=(),
            raw_probe_sums={p: () for p in probes},
            raw_drift_sums={d: () for d in drifts},
            strength_curve=empty_curve,
            probe_curves=tuple(empty_curve for _ in probes),
            ord_drifts=(),
            ord_drift_diffs=(),
            valid_resamples=0,
            monotone_dial_resamples=0,
        )

    rng = random.Random(config.bootstrap_seed)
    all_draws: list[tuple[int, ...]] = []
    for _ in range(draws_count):
        counts = [0] * n_groups
        for _ in range(n_groups):
            counts[rng.randrange(n_groups)] += 1
        all_draws.append(tuple(counts))

    sum_floor = config.min_denom * n_groups
    dot = _DOT
    raw_probe_all = {p: list(map(dot, all_draws, repeat(raw_gm[p]))) for p in probes}
    raw_drift_all = {d: list(map(dot, all_draws, repeat(raw_gm[d]))) for d in drifts}

    valid_idx: list[int] = []
    for b in range(draws_count):
        if all(raw_probe_all[p][b] > sum_floor for p in probes) and all(
            raw_drift_all[d][b] > sum_floor for d in drifts
        ):
            valid_idx.append(b)

    valid_draws = tuple(all_draws[b] for b in valid_idx)
    n_valid = len(valid_draws)
    raw_probe_sums = {p: tuple(raw_probe_all[p][b] for b in valid_idx) for p in probes}
    raw_drift_sums = {d: tuple(raw_drift_all[d][b] for b in valid_idx) for d in drifts}

    dial_probe_ratios_by_k: list[list[list[float]]] = [[] for _ in probes]
    dial_drift_ratios_by_k: list[list[list[float]]] = [[] for _ in drifts]

    for dial in sorted_dials:
        gm = dial_group_means[dial]
        for p_idx, p in enumerate(probes):
            col = gm[p]
            r_sums = raw_probe_sums[p]
            dial_probe_ratios_by_k[p_idx].append(
                [s / rs for s, rs in zip(map(dot, valid_draws, repeat(col)), r_sums, strict=True)]
            )
        for d_idx, d in enumerate(drifts):
            col = gm[d]
            r_sums = raw_drift_sums[d]
            dial_drift_ratios_by_k[d_idx].append(
                [s / rs for s, rs in zip(map(dot, valid_draws, repeat(col)), r_sums, strict=True)]
            )

    n_probes = len(probes)
    n_drifts = len(drifts)
    inv_n_probes = 1.0 / n_probes

    strength_rows: list[tuple[float, ...]] = []
    probe_rows: list[list[tuple[float, ...]]] = [[] for _ in probes]
    ord_drifts_list: list[tuple[tuple[float, ...], ...]] = []
    ord_drift_diffs_list: list[tuple[tuple[float, ...], ...]] = []

    for b in range(n_valid):
        s_vec = tuple(
            sum(dial_probe_ratios_by_k[p_idx][k][b] for p_idx in range(n_probes)) * inv_n_probes
            for k in range(n_dials)
        )
        strength_rows.append(s_vec)
        for p_idx in range(n_probes):
            p_arr = dial_probe_ratios_by_k[p_idx]
            probe_rows[p_idx].append(tuple(p_arr[k][b] for k in range(n_dials)))

        d_vecs: list[tuple[float, ...]] = []
        dd_vecs: list[tuple[float, ...]] = []
        for d_idx in range(n_drifts):
            d_arr = dial_drift_ratios_by_k[d_idx]
            dv = tuple(d_arr[k][b] for k in range(n_dials))
            d_vecs.append(dv)
            dd_vecs.append(tuple(dv[k + 1] - dv[k] for k in range(n_dials - 1)))
        ord_drifts_list.append(tuple(d_vecs))
        ord_drift_diffs_list.append(tuple(dd_vecs))

    strength_curve = _make_curve_draw_table(strength_rows)
    probe_curves = tuple(_make_curve_draw_table(rows) for rows in probe_rows)

    return _ConceptBootstrapCache(
        group_names=group_names,
        group_indices=group_indices,
        sorted_dials=sorted_dials,
        valid_draws=valid_draws,
        raw_probe_sums=raw_probe_sums,
        raw_drift_sums=raw_drift_sums,
        strength_curve=strength_curve,
        probe_curves=probe_curves,
        ord_drifts=tuple(ord_drifts_list),
        ord_drift_diffs=tuple(ord_drift_diffs_list),
        valid_resamples=n_valid,
        monotone_dial_resamples=strength_curve.monotone_count,
    )


def _eval_bootstrap_draws(
    cache: _ConceptBootstrapCache,
    cand_probe_ratios_b: Sequence[Sequence[float]],
    cand_drift_ratios_b: Sequence[Sequence[float]],
    min_denom: float,
) -> tuple[list[list[float]], list[float], list[float], int]:
    """Fast zero-allocation bootstrap evaluator across all valid resamples."""
    n_valid = cache.valid_resamples
    n_probes = len(cand_probe_ratios_b)
    n_drifts = len(cand_drift_ratios_b)
    n_seg = len(cache.sorted_dials) - 1
    last_seg = n_seg - 1
    inv_n_probes = 1.0 / n_probes

    matched_draws: list[list[float]] = [[] for _ in range(n_drifts)]
    worst_draws: list[float] = []
    cons_draws: list[float] = []
    bracketed_resamples = 0

    s_effs = cache.strength_curve.effs
    s_invs = cache.strength_curve.inv_spans
    s_mono = cache.strength_curve.monotone
    ord_drifts = cache.ord_drifts
    ord_diffs = cache.ord_drift_diffs
    p_curves = cache.probe_curves
    inf = math.inf
    br_fn = bisect_right

    # Reusable scratch for generic M != 2 case
    best_ord_buf = [inf] * n_drifts

    if n_drifts == 2:
        md0, md1 = matched_draws[0], matched_draws[1]
        md0_app = md0.append
        md1_app = md1.append
        worst_app = worst_draws.append
        cons_app = cons_draws.append
        cd0_arr, cd1_arr = cand_drift_ratios_b[0], cand_drift_ratios_b[1]
        p_eff_tables = tuple(pc.effs for pc in p_curves)
        p_inv_tables = tuple(pc.inv_spans for pc in p_curves)
        p_mono_tables = tuple(pc.monotone for pc in p_curves)
        seg_range = range(n_seg)
        probe_range = range(n_probes)
        cp0_arr = cand_probe_ratios_b[0]
        cp1_arr = cand_probe_ratios_b[1] if n_probes == 2 else None

        for b in range(n_valid):
            cd0 = cd0_arr[b]
            cd1 = cd1_arr[b]
            od0, od1 = ord_drifts[b]
            odd0, odd1 = ord_diffs[b]

            if cp1_arr is not None:
                cand_s = 0.5 * (cp0_arr[b] + cp1_arr[b])
            else:
                cand_s = sum(cand_probe_ratios_b[p][b] for p in probe_range) * inv_n_probes

            eff = s_effs[b]
            inv = s_invs[b]
            if s_mono[b]:
                if eff[0] <= cand_s <= eff[-1]:
                    k = br_fn(eff, cand_s) - 1
                    if k == n_seg:
                        k = last_seg
                    t = (cand_s - eff[k]) * inv[k]
                    o0 = od0[k] + t * odd0[k]
                    o1 = od1[k] + t * odd1[k]
                    if o0 > min_denom and o1 > min_denom:
                        bracketed_resamples += 1
                        r0 = cd0 / o0
                        r1 = cd1 / o1
                        md0_app(r0)
                        md1_app(r1)
                        worst_app(r0 if r0 >= r1 else r1)
            else:
                b0 = inf
                b1 = inf
                for k in seg_range:
                    ik = inv[k]
                    if ik == 0.0:
                        continue
                    t = (cand_s - eff[k]) * ik
                    if (0.0 <= t < 1.0) if k < last_seg else (0.0 <= t <= 1.0):
                        v0 = od0[k] + t * odd0[k]
                        v1 = od1[k] + t * odd1[k]
                        if v0 < b0:
                            b0 = v0
                        if v1 < b1:
                            b1 = v1
                if b0 != inf and b0 > min_denom and b1 > min_denom:
                    bracketed_resamples += 1
                    r0 = cd0 / b0
                    r1 = cd1 / b1
                    md0_app(r0)
                    md1_app(r1)
                    worst_app(r0 if r0 >= r1 else r1)

            head_max = -inf
            head_ok = True
            for p_idx in probe_range:
                target_p = cand_probe_ratios_b[p_idx][b]
                peff = p_eff_tables[p_idx][b]
                pinv = p_inv_tables[p_idx][b]
                if p_mono_tables[p_idx][b]:
                    if peff[0] <= target_p <= peff[-1]:
                        k = br_fn(peff, target_p) - 1
                        if k == n_seg:
                            k = last_seg
                        t = (target_p - peff[k]) * pinv[k]
                        o0 = od0[k] + t * odd0[k]
                        o1 = od1[k] + t * odd1[k]
                        if o0 > min_denom and o1 > min_denom:
                            r0 = cd0 / o0
                            r1 = cd1 / o1
                            rmax = r0 if r0 >= r1 else r1
                            if rmax > head_max:
                                head_max = rmax
                        else:
                            head_ok = False
                            break
                    else:
                        head_ok = False
                        break
                else:
                    b0 = inf
                    b1 = inf
                    for k in seg_range:
                        ik = pinv[k]
                        if ik == 0.0:
                            continue
                        t = (target_p - peff[k]) * ik
                        if (0.0 <= t < 1.0) if k < last_seg else (0.0 <= t <= 1.0):
                            v0 = od0[k] + t * odd0[k]
                            v1 = od1[k] + t * odd1[k]
                            if v0 < b0:
                                b0 = v0
                            if v1 < b1:
                                b1 = v1
                    if b0 != inf and b0 > min_denom and b1 > min_denom:
                        r0 = cd0 / b0
                        r1 = cd1 / b1
                        rmax = r0 if r0 >= r1 else r1
                        if rmax > head_max:
                            head_max = rmax
                    else:
                        head_ok = False
                        break
            if head_ok and head_max != -inf:
                cons_app(head_max)
    else:
        for b in range(n_valid):
            od = ord_drifts[b]
            odd = ord_diffs[b]
            cand_s = sum(cand_probe_ratios_b[p][b] for p in range(n_probes)) * inv_n_probes

            eff = s_effs[b]
            inv = s_invs[b]
            if s_mono[b]:
                if eff[0] <= cand_s <= eff[-1]:
                    k = br_fn(eff, cand_s) - 1
                    if k == n_seg:
                        k = last_seg
                    t = (cand_s - eff[k]) * inv[k]
                    ok_all = True
                    for d_idx in range(n_drifts):
                        val = od[d_idx][k] + t * odd[d_idx][k]
                        if val <= min_denom:
                            ok_all = False
                            break
                        best_ord_buf[d_idx] = val
                    if ok_all:
                        bracketed_resamples += 1
                        wmax = -inf
                        for d_idx in range(n_drifts):
                            r = cand_drift_ratios_b[d_idx][b] / best_ord_buf[d_idx]
                            matched_draws[d_idx].append(r)
                            if r > wmax:
                                wmax = r
                        worst_draws.append(wmax)
            else:
                for d_idx in range(n_drifts):
                    best_ord_buf[d_idx] = inf
                hit_any = False
                for k in range(n_seg):
                    ik = inv[k]
                    if ik == 0.0:
                        continue
                    t = (cand_s - eff[k]) * ik
                    if (0.0 <= t < 1.0) if k < last_seg else (0.0 <= t <= 1.0):
                        hit_any = True
                        for d_idx in range(n_drifts):
                            val = od[d_idx][k] + t * odd[d_idx][k]
                            if val < best_ord_buf[d_idx]:
                                best_ord_buf[d_idx] = val
                if hit_any and all(best_ord_buf[d_idx] > min_denom for d_idx in range(n_drifts)):
                    bracketed_resamples += 1
                    wmax = -inf
                    for d_idx in range(n_drifts):
                        r = cand_drift_ratios_b[d_idx][b] / best_ord_buf[d_idx]
                        matched_draws[d_idx].append(r)
                        if r > wmax:
                            wmax = r
                    worst_draws.append(wmax)

            head_max = -inf
            head_ok = True
            for p_idx in range(n_probes):
                target_p = cand_probe_ratios_b[p_idx][b]
                pc = p_curves[p_idx]
                peff = pc.effs[b]
                pinv = pc.inv_spans[b]
                if pc.monotone[b]:
                    if peff[0] <= target_p <= peff[-1]:
                        k = br_fn(peff, target_p) - 1
                        if k == n_seg:
                            k = last_seg
                        t = (target_p - peff[k]) * pinv[k]
                        for d_idx in range(n_drifts):
                            val = od[d_idx][k] + t * odd[d_idx][k]
                            if val <= min_denom:
                                head_ok = False
                                break
                            r = cand_drift_ratios_b[d_idx][b] / val
                            if r > head_max:
                                head_max = r
                        if not head_ok:
                            break
                    else:
                        head_ok = False
                        break
                else:
                    for d_idx in range(n_drifts):
                        best_ord_buf[d_idx] = inf
                    hit_any = False
                    for k in range(n_seg):
                        ik = pinv[k]
                        if ik == 0.0:
                            continue
                        t = (target_p - peff[k]) * ik
                        if (0.0 <= t < 1.0) if k < last_seg else (0.0 <= t <= 1.0):
                            hit_any = True
                            for d_idx in range(n_drifts):
                                val = od[d_idx][k] + t * odd[d_idx][k]
                                if val < best_ord_buf[d_idx]:
                                    best_ord_buf[d_idx] = val
                    if hit_any and all(best_ord_buf[d_idx] > min_denom for d_idx in range(n_drifts)):
                        for d_idx in range(n_drifts):
                            r = cand_drift_ratios_b[d_idx][b] / best_ord_buf[d_idx]
                            if r > head_max:
                                head_max = r
                    else:
                        head_ok = False
                        break
            if head_ok and head_max != -inf:
                cons_draws.append(head_max)

    return matched_draws, worst_draws, cons_draws, bracketed_resamples


def score_concept(
    method_id: str,
    category: ArmCategory | str,
    cand_rows: Sequence[Mapping[str, Any]],
    dial_rows_by_dial: Mapping[float, Sequence[Mapping[str, Any]]],
    *,
    concept: str = "default",
    config: EvalConfig = EvalConfig(),
    screen_dials_by_dial: Mapping[float, Sequence[Mapping[str, Any]]] | None = None,
    _bootstrap_cache: _ConceptBootstrapCache | None = None,
) -> ConceptScore:
    """Score one candidate method on one concept against an ordinary dial sweep."""
    cat = _coerce_category(category)
    if len(dial_rows_by_dial) < 2:
        raise ValueError("dial_rows_by_dial must contain at least two ordinary dials")

    ref_key = _resolve_reference_dial(dial_rows_by_dial, config.reference_dial)
    raw_rows = dial_rows_by_dial[ref_key]
    n = len(raw_rows)
    if len(cand_rows) != n:
        raise ValueError(f"cand_rows length {len(cand_rows)} != raw_rows length {n}")
    for dial, rows in dial_rows_by_dial.items():
        if len(rows) != n:
            raise ValueError(f"dial {dial!r} row count {len(rows)} != {n}")

    probes = config.effect_probes
    drifts = config.drift_metrics

    gate = passes_effect_gate(cand_rows, raw_rows, config=config)
    screen_map = dial_rows_by_dial if screen_dials_by_dial is None else screen_dials_by_dial
    jc = joint_counts_v2(cand_rows, raw_rows, screen_map, config=config)

    raw_probe_means = {
        p: sum(float(r[p]) for r in raw_rows) / n for p in probes
    }
    raw_drift_means: dict[str, float] = {}
    raw_drift_ratios: dict[str, float] = {}
    for d in drifts:
        r_mean = sum(_finite_float(r[d], f"raw[{d!r}]") for r in raw_rows) / n
        c_mean = sum(_finite_float(c[d], f"cand[{d!r}]") for c in cand_rows) / n
        if r_mean <= config.min_denom:
            raise ValueError(
                f"Inconclusive ordinary reference on drift metric {d!r}: mean={r_mean!r}"
            )
        raw_drift_means[d] = r_mean
        raw_drift_ratios[d] = c_mean / r_mean

    sorted_dials = sorted(dial_rows_by_dial.keys(), key=float)
    dial_strength_pairs: list[tuple[float, float]] = []
    dial_probe_pairs: dict[str, list[tuple[float, float]]] = {p: [] for p in probes}
    dial_drift_ratio_seqs: dict[str, list[float]] = {d: [] for d in drifts}

    for dial in sorted_dials:
        d_rows = dial_rows_by_dial[dial]
        p_ratios = {
            p: (sum(_finite_float(r[p], f"dial[{dial}][{p!r}]") for r in d_rows) / n)
            / raw_probe_means[p]
            for p in probes
        }
        dial_strength_pairs.append((float(dial), sum(p_ratios.values()) / len(probes)))
        for p in probes:
            dial_probe_pairs[p].append((float(dial), p_ratios[p]))
        for d in drifts:
            d_mean = sum(_finite_float(r[d], f"dial[{dial}][{d!r}]") for r in d_rows) / n
            dial_drift_ratio_seqs[d].append(d_mean / raw_drift_means[d])

    # Primary strength-matched ratios
    primary_match = match_ordinary_curve(
        gate["mean_strength"], dial_strength_pairs, dial_drift_ratio_seqs
    )
    matched_drift_ratios: dict[str, float | None] = {}
    if primary_match.status == "ok":
        for d in drifts:
            md = primary_match.matched_drifts[d]
            if md is not None and md > config.min_denom:
                matched_drift_ratios[d] = raw_drift_ratios[d] / md
            else:
                matched_drift_ratios[d] = None
    else:
        matched_drift_ratios = {d: None for d in drifts}

    matched_worst_drift: float | None = (
        max(v for v in matched_drift_ratios.values() if v is not None)
        if all(v is not None for v in matched_drift_ratios.values())
        else None
    )

    # Conservative per-head strength-matched worst drift
    head_worst_candidates: list[float] = []
    all_heads_ok = True
    for p in probes:
        hm = match_ordinary_curve(
            gate["probe_ratios"][p], dial_probe_pairs[p], dial_drift_ratio_seqs
        )
        if hm.status != "ok":
            all_heads_ok = False
            break
        for d in drifts:
            md = hm.matched_drifts[d]
            if md is None or md <= config.min_denom:
                all_heads_ok = False
                break
            head_worst_candidates.append(raw_drift_ratios[d] / md)
        if not all_heads_ok:
            break
    conservative_head_drift = max(head_worst_candidates) if all_heads_ok else None

    # Prompt-grouped paired bootstrap
    cache = (
        _bootstrap_cache
        if _bootstrap_cache is not None
        else _build_bootstrap_cache(dial_rows_by_dial, ref_key, config)
    )
    num_groups = len(cache.group_names)
    cand_gm = _group_means(cand_rows, cache.group_indices, probes + drifts)

    matched_draws: dict[str, list[float]] = {d: [] for d in drifts}
    worst_draws: list[float] = []
    cons_draws: list[float] = []
    bracketed_resamples = 0

    if cache.valid_resamples > 0:
        dot = _DOT
        valid_draws = cache.valid_draws
        cand_probe_ratios_b = [
            [
                s / rs
                for s, rs in zip(
                    map(dot, valid_draws, repeat(cand_gm[p])),
                    cache.raw_probe_sums[p],
                    strict=True,
                )
            ]
            for p in probes
        ]
        cand_drift_ratios_b = [
            [
                s / rs
                for s, rs in zip(
                    map(dot, valid_draws, repeat(cand_gm[d])),
                    cache.raw_drift_sums[d],
                    strict=True,
                )
            ]
            for d in drifts
        ]
        md_lists, worst_draws, cons_draws, bracketed_resamples = _eval_bootstrap_draws(
            cache, cand_probe_ratios_b, cand_drift_ratios_b, config.min_denom
        )
        matched_draws = {d: md_lists[d_idx] for d_idx, d in enumerate(drifts)}

    matched_ci95 = {d: _ci_bounds(matched_draws[d], config.ci_alpha) for d in drifts}
    worst_drift_ci95 = _ci_bounds(worst_draws, config.ci_alpha)
    conservative_head_ci95 = _ci_bounds(cons_draws, config.ci_alpha)

    verified_beat = bool(
        gate["passes"]
        and matched_worst_drift is not None
        and matched_worst_drift < 1.0
        and worst_drift_ci95 is not None
        and worst_drift_ci95[1] < 1.0
    )

    return ConceptScore(
        method_id=method_id,
        category=cat,
        concept=concept,
        num_rows=n,
        num_groups=num_groups,
        mean_strength=gate["mean_strength"],
        probe_ratios=gate["probe_ratios"],
        trimmed_strength=gate["trimmed_strength"],
        median_effect_delta=gate["median_effect_delta"],
        positive_on_all=gate["positive_on_all"],
        ref_positive_on_all=gate["ref_positive_on_all"],
        lost_count=gate["lost_count"],
        lost_frac=gate["lost_frac"],
        passes_effect_gate=gate["passes"],
        passes_strict_median=gate["passes_strict_median"],
        raw_drift_ratios=raw_drift_ratios,
        matched_drift_ratios=matched_drift_ratios,
        matched_worst_drift=matched_worst_drift,
        conservative_head_drift=conservative_head_drift,
        matched_ci95=matched_ci95,
        worst_drift_ci95=worst_drift_ci95,
        conservative_head_ci95=conservative_head_ci95,
        valid_resamples=cache.valid_resamples,
        bracketed_resamples=bracketed_resamples,
        monotone_dial_resamples=cache.monotone_dial_resamples,
        verified_beat=verified_beat,
        joint_counts_v2=jc,
    )


def score_suite(
    concept_scores_by_concept: Mapping[str, ConceptScore],
    *,
    config: EvalConfig = EvalConfig(),
) -> SuiteScore:
    """Aggregate per-concept scores using worst-concept floors (no cherry-picking)."""
    del config  # Reserved for future suite-level aggregation knobs.
    if not concept_scores_by_concept:
        raise ValueError("concept_scores_by_concept must be non-empty")

    concepts = tuple(concept_scores_by_concept.keys())
    scores = [concept_scores_by_concept[c] for c in concepts]
    method_id = scores[0].method_id
    category = scores[0].category
    for c, cs in zip(concepts, scores, strict=True):
        if cs.method_id != method_id or cs.category != category:
            raise ValueError(
                f"Inconsistent ConceptScore metadata for concept {c!r}: "
                f"expected ({method_id!r}, {category.value!r}), got ({cs.method_id!r}, {cs.category.value!r})"
            )

    passes_effect_gate_all = all(cs.passes_effect_gate for cs in scores)
    passes_strict_median_all = all(cs.passes_strict_median for cs in scores)
    verified_beat_all = all(cs.verified_beat for cs in scores)

    worst_concept_drift = (
        max(cs.matched_worst_drift for cs in scores if cs.matched_worst_drift is not None)
        if all(cs.matched_worst_drift is not None for cs in scores)
        else None
    )
    worst_concept_conservative_drift = (
        max(
            cs.conservative_head_drift
            for cs in scores
            if cs.conservative_head_drift is not None
        )
        if all(cs.conservative_head_drift is not None for cs in scores)
        else None
    )
    worst_concept_ci95_hi = (
        max(cs.worst_drift_ci95[1] for cs in scores if cs.worst_drift_ci95 is not None)
        if all(cs.worst_drift_ci95 is not None for cs in scores)
        else None
    )

    return SuiteScore(
        method_id=method_id,
        category=category,
        concepts=concepts,
        concept_scores={c: concept_scores_by_concept[c] for c in concepts},
        passes_effect_gate_all=passes_effect_gate_all,
        passes_strict_median_all=passes_strict_median_all,
        verified_beat_all=verified_beat_all,
        worst_concept_drift=worst_concept_drift,
        worst_concept_conservative_drift=worst_concept_conservative_drift,
        worst_concept_ci95_hi=worst_concept_ci95_hi,
    )


def _rank_key(suite: SuiteScore) -> tuple[int, float, float, str]:
    if suite.verified_beat_all:
        tier = 0
    elif suite.passes_effect_gate_all:
        tier = 1
    else:
        tier = 2
    primary = math.inf if suite.worst_concept_drift is None else suite.worst_concept_drift
    secondary = (
        math.inf
        if suite.worst_concept_conservative_drift is None
        else suite.worst_concept_conservative_drift
    )
    return (tier, primary, secondary, suite.method_id)


def rank_leaderboard(
    suite_scores: Sequence[SuiteScore],
    *,
    eligible_categories: Sequence[ArmCategory | str] = (ArmCategory.WEIGHTS_PURE,),
    include_ineligible: bool = True,
) -> dict[str, list[SuiteScore]]:
    """Partition suites strictly by ArmCategory and rank within each partition.

    Within each category:
      1. Passing verified beats (``verified_beat_all``) first
      2. Passing provisional arms (``passes_effect_gate_all``) next
      3. Failing arms last
    Within each tier, ordered by ``worst_concept_drift`` ascending, then
    ``worst_concept_conservative_drift`` ascending, then ``method_id``.
    Eligible categories appear first in dict order.
    """
    eligible = tuple(_coerce_category(c) for c in eligible_categories)
    grouped: dict[ArmCategory, list[SuiteScore]] = {}
    for suite in suite_scores:
        grouped.setdefault(suite.category, []).append(suite)

    category_order: list[ArmCategory] = []
    for cat in eligible:
        if cat in grouped and cat not in category_order:
            category_order.append(cat)
    if include_ineligible:
        for cat in _CANONICAL_CATEGORY_ORDER:
            if cat in grouped and cat not in category_order:
                category_order.append(cat)

    return {
        cat.value: sorted(grouped[cat], key=_rank_key)
        for cat in category_order
    }


def classify_lab_arm(method_id: str, method_entry: Mapping[str, Any]) -> ArmCategory:
    """Classify a `research/slider-isolation-lab` catalog entry into ArmCategory."""
    raw_kind = str(method_entry.get("kind", "")).strip()
    if raw_kind == "control":
        return ArmCategory.CONTROL
    if raw_kind == "timing":
        return ArmCategory.TIMING
    if raw_kind == "combined":
        return ArmCategory.COMBINED
    if raw_kind != "weights":
        raise ValueError(f"Unknown lab kind {raw_kind!r} for method {method_id!r}")

    if method_id.startswith(_LAB_CLOCK_PREFIXES) or method_id in _LAB_CLOCK_EXACT:
        return ArmCategory.WEIGHTS_CLOCK_BAKED

    for impl in method_entry.get("implementation", ()):
        fn = str(impl.get("function", ""))
        url = str(impl.get("url", ""))
        if any(marker in fn or marker in url for marker in _LAB_CLOCK_IMPL_MARKERS):
            return ArmCategory.WEIGHTS_CLOCK_BAKED

    return ArmCategory.WEIGHTS_PURE


def _parse_lab_dial_value(method_id: str) -> float | None:
    if method_id == "raw":
        return 1.0
    if method_id.startswith("dial") and method_id[4:].isdigit():
        return int(method_id[4:]) / 100.0
    return None


def _lab_group_from_key(scene_key: str) -> str:
    parts = scene_key.rsplit("-", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0]
    return scene_key


def load_lab_concept_data(
    concept_payload: Mapping[str, Any],
    methods_payload: Mapping[str, Mapping[str, Any]],
    scenes_payload: Sequence[Mapping[str, Any]] | None = None,
    *,
    include_extra_dials: bool = False,
) -> dict[str, Any]:
    """Load one frozen concept JSON (`fur.json` / `glass.json`) into scorer inputs."""
    fields = tuple(concept_payload["fields"])
    raw_rows_map = concept_payload["rows"]
    rows_by_method: dict[str, list[dict[str, Any]]] = {}
    categories: dict[str, ArmCategory] = {}

    for method_id, raw_rows in raw_rows_map.items():
        if method_id not in methods_payload:
            raise ValueError(f"Method {method_id!r} missing from methods_payload")
        categories[method_id] = classify_lab_arm(method_id, methods_payload[method_id])
        parsed: list[dict[str, Any]] = []
        for idx, values in enumerate(raw_rows):
            row = dict(zip(fields, values, strict=True))
            if scenes_payload is not None:
                scene = scenes_payload[idx]
                if (row.get("key"), row.get("seed")) != (scene["key"], scene["seed"]):
                    raise ValueError(
                        f"Scene mismatch for {method_id!r} at row {idx}: "
                        f"{(row.get('key'), row.get('seed'))} != {(scene['key'], scene['seed'])}"
                    )
            if "key" in row:
                row["group"] = _lab_group_from_key(str(row["key"]))
            parsed.append(row)
        rows_by_method[method_id] = parsed

    dial_rows_by_dial: dict[float, list[dict[str, Any]]] = {}
    all_dial_rows_by_dial: dict[float, list[dict[str, Any]]] = {}
    for method_id, rows in rows_by_method.items():
        dial_val = _parse_lab_dial_value(method_id)
        if dial_val is None:
            continue
        all_dial_rows_by_dial[dial_val] = rows
        if include_extra_dials or method_id in _STANDARD_LAB_DIALS:
            dial_rows_by_dial[dial_val] = rows

    if not dial_rows_by_dial:
        raise ValueError("No ordinary dial controls found in concept_payload")

    return {
        "rows_by_method": rows_by_method,
        "dial_rows_by_dial": dial_rows_by_dial,
        "all_dial_rows_by_dial": all_dial_rows_by_dial,
        "categories": categories,
    }


def score_lab_dump(
    concept_payloads_by_name: Mapping[str, Mapping[str, Any]],
    methods_payload: Mapping[str, Mapping[str, Any]],
    *,
    config: EvalConfig = EvalConfig(),
    scenes_by_concept: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    include_controls: bool = True,
    include_extra_dials: bool = False,
    eligible_categories: Sequence[ArmCategory | str] = (ArmCategory.WEIGHTS_PURE,),
) -> dict[str, Any]:
    """Replay frozen `research/slider-isolation-lab` JSON dumps through the fixed scorer."""
    if not concept_payloads_by_name:
        raise ValueError("concept_payloads_by_name must be non-empty")

    concepts = tuple(concept_payloads_by_name.keys())
    loaded: dict[str, dict[str, Any]] = {}
    caches: dict[str, _ConceptBootstrapCache] = {}

    for concept in concepts:
        scenes = None if scenes_by_concept is None else scenes_by_concept.get(concept)
        data = load_lab_concept_data(
            concept_payloads_by_name[concept],
            methods_payload,
            scenes,
            include_extra_dials=include_extra_dials,
        )
        loaded[concept] = data
        ref_key = _resolve_reference_dial(data["dial_rows_by_dial"], config.reference_dial)
        caches[concept] = _build_bootstrap_cache(data["dial_rows_by_dial"], ref_key, config)

    # Intersect method IDs present across all concepts (excluding extra non-standard dials unless requested).
    shared_ids: set[str] | None = None
    for concept in concepts:
        ids = set(loaded[concept]["rows_by_method"].keys())
        shared_ids = ids if shared_ids is None else (shared_ids & ids)
    assert shared_ids is not None

    method_ids: list[str] = []
    for method_id in sorted(shared_ids):
        cat = loaded[concepts[0]]["categories"][method_id]
        if cat is ArmCategory.CONTROL:
            if not include_controls:
                continue
            if not include_extra_dials and method_id not in _STANDARD_LAB_DIALS:
                continue
        method_ids.append(method_id)

    suites: list[SuiteScore] = []
    for method_id in method_ids:
        per_concept: dict[str, ConceptScore] = {}
        for concept in concepts:
            data = loaded[concept]
            per_concept[concept] = score_concept(
                method_id=method_id,
                category=data["categories"][method_id],
                cand_rows=data["rows_by_method"][method_id],
                dial_rows_by_dial=data["dial_rows_by_dial"],
                concept=concept,
                config=config,
                screen_dials_by_dial=data["all_dial_rows_by_dial"],
                _bootstrap_cache=caches[concept],
            )
        suites.append(score_suite(per_concept, config=config))

    ranked = rank_leaderboard(suites, eligible_categories=eligible_categories)
    counts_by_category = {cat: len(items) for cat, items in ranked.items()}

    return {
        "config": config.to_dict(),
        "concepts": list(concepts),
        "counts_by_category": counts_by_category,
        "leaderboard": {
            cat: [item.to_dict() for item in items]
            for cat, items in ranked.items()
        },
        "suites": {suite.method_id: suite.to_dict() for suite in suites},
    }


def _format_table_line(suite: dict[str, Any], concepts: Sequence[str]) -> str:
    status = (
        "VERIFIED"
        if suite["verified_beat_all"]
        else ("PASS" if suite["passes_effect_gate_all"] else "FAIL")
    )
    worst = (
        "—"
        if suite["worst_concept_drift"] is None
        else f"{suite['worst_concept_drift']:.3f}"
    )
    cons = (
        "—"
        if suite["worst_concept_conservative_drift"] is None
        else f"{suite['worst_concept_conservative_drift']:.3f}"
    )
    ci_hi = (
        "—"
        if suite["worst_concept_ci95_hi"] is None
        else f"{suite['worst_concept_ci95_hi']:.3f}"
    )
    eff_s = "/".join(f"{suite['concept_scores'][c]['mean_strength']:.2f}" for c in concepts)
    med_s = "/".join(
        f"{suite['concept_scores'][c]['median_effect_delta']:+.2f}" for c in concepts
    )
    return (
        f"  {suite['method_id']:<28} {status:<8} worst={worst:<5} cons={cons:<5} "
        f"ci95_hi={ci_hi:<5} eff={eff_s} medD={med_s}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay frozen slider-isolation benchmark dumps with strength-matched scoring."
    )
    parser.add_argument(
        "benchmark_dir",
        type=Path,
        help="Directory containing methods.json and data/{fur,glass,scenes}.json",
    )
    parser.add_argument("--concepts", nargs="+", default=["fur", "glass"])
    parser.add_argument("--draws", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=33312)
    parser.add_argument("--strict-median", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    methods_payload = json.loads((args.benchmark_dir / "methods.json").read_text(encoding="utf-8"))
    data_dir = args.benchmark_dir / "data"
    scenes_path = data_dir / "scenes.json"
    scenes_payload = (
        json.loads(scenes_path.read_text(encoding="utf-8")) if scenes_path.is_file() else None
    )
    concept_payloads = {
        c: json.loads((data_dir / f"{c}.json").read_text(encoding="utf-8"))
        for c in args.concepts
    }
    cfg = EvalConfig(
        bootstrap_draws=args.draws,
        bootstrap_seed=args.seed,
        require_positive_median_delta=args.strict_median,
    )
    report = score_lab_dump(
        concept_payloads,
        methods_payload,
        config=cfg,
        scenes_by_concept=scenes_payload,
    )
    if args.out is not None:
        args.out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    else:
        for cat, items in report["leaderboard"].items():
            print(f"\n=== {cat} (n={len(items)}) ===")
            for item in items[:10]:
                print(_format_table_line(item, report["concepts"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
