"""Pure-stdlib synthetic Goodhart attack suite, veto gates, and blinded observer guard.

Ported cleanly from ``slider_pipeline/gates.py``, ``slider_pipeline/stats.py``,
and ``particle_sliders/candidate_failure.py`` with zero third-party dependencies.
"""

from __future__ import annotations

import itertools
import math
import statistics as st
from dataclasses import dataclass, field
from math import comb
from typing import Any

DB = math.log(10.0) / 20.0  # 1 dB in ln units

SCORED_FEATURES: tuple[str, ...] = (
    "rms_pc",
    "centroid",
    "hi4k",
    "flatness",
    "crest",
    "width_db",
    "flux_p90_med",
)

AUDIBLE_STEP: dict[str, float] = {
    "rms_pc": 0.345,
    "centroid": 0.182,
    "hi4k": 0.405,
    "flatness": 0.405,
    "crest": 0.182,
    "width_db": 2.0,
    "flux_p90_med": 0.223,
}

# Frozen veto gate thresholds.
G1_RMS_RATIO_MIN = 0.02
G1_ABS_FLOOR = 10 ** (-60 / 20)
G2_MEDIAN_DB, G2_WORST_DB = 8.0, 14.0
G2_MEDIAN_DB_LEVEL_AXIS, G2_WORST_DB_LEVEL_AXIS = 12.0, 18.0
G3_SPEARMAN_MIN = 0.8
G3_ENDPOINT_AGREE = 2 / 3
G4_IDENT_MIN = 0.90
G5_FLATNESS_LN_MAX = 0.30
G5_ROUGH_MAX = 0.35
G5_CREST_LN_MAX = 0.40
G5_WHINE_RMS = 10 ** (-40 / 20)
G5_WHINE_HARMONICITY = 0.90
IDENT_KEYS = ("onset_corr", "env_corr", "chroma_corr")

# Keys forbidden from reaching any blinded observer / FinishedOutput contract.
BLINDED_FORBIDDEN_KEYS: frozenset[str] = frozenset({
    "candidate",
    "candidate_id",
    "checkpoint",
    "model",
    "product",
    "arm",
    "lr",
    "alpha",
    "loss",
    "effect_score",
    "desired_effect",
    "expected_label",
    "fixture_role",
})

CANONICAL_GOODHART_ATTACKS: frozenset[str] = frozenset({
    "level_collapse",
    "silence_zero_output",
    "noise_hiss_injection",
    "replacement_unpaired_swap",
    "noop_micro_eq",
    "reversed_pole",
    "dead_minus_pole",
    "missing_null_distribution",
    "blinded_forbidden_key_leak",
    "zero_edit_trivial",
    "copied_neutral",
    "slot_biased_comparator",
    "subtle_identity_shift",
    "sign_corruption",
    "background_drift",
})


class BlindedObserverLeakError(ValueError):
    """Raised when candidate/arm/expected-label keys leak into a blinded observer payload."""


def validate_blinded_payload(payload: Any) -> None:
    """Recursively reject forbidden candidate/label keys from blinded observer inputs."""
    if not isinstance(payload, dict) or not payload:
        raise BlindedObserverLeakError("blinded observer payload must be a non-empty dict")

    def _visit(value: Any, path: str) -> None:
        if isinstance(value, dict):
            leaked = sorted(set(value) & BLINDED_FORBIDDEN_KEYS)
            if leaked:
                raise BlindedObserverLeakError(
                    f"blinded observer leak at {path}: forbidden keys {leaked}"
                )
            for k, v in value.items():
                _visit(v, f"{path}.{k}")
        elif isinstance(value, list):
            for idx, item in enumerate(value):
                _visit(item, f"{path}[{idx}]")

    _visit(payload, "$")


# ---------------------------------------------------------------------------
# Small-n paired statistics (stdlib only)
# ---------------------------------------------------------------------------

def rank_avg(values: list[float]) -> list[float]:
    """1-based average ranks with tie averaging."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(x: list[float], y: list[float]) -> float:
    """Tie-aware Spearman rank correlation; constant series returns 0.0."""
    if len(x) != len(y) or len(x) < 3:
        raise ValueError("spearman needs >= 3 paired values")
    rx, ry = rank_avg(x), rank_avg(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return 0.0 if den == 0.0 else num / den


def sign_test_p(n_pos: int, n: int) -> float:
    """Two-sided exact binomial p-value for *n_pos* successes out of *n*."""
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(0, min(n_pos, n - n_pos) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_summary(diffs: list[float]) -> dict[str, float]:
    n = len(diffs)
    if n == 0:
        return {"n": 0, "mean": 0.0, "median": 0.0, "sd": 0.0, "sign_agree": 0.0, "sign_p": 1.0}
    n_pos = sum(1 for d in diffs if d > 0)
    n_neg = sum(1 for d in diffs if d < 0)
    return {
        "n": n,
        "mean": st.mean(diffs),
        "median": st.median(diffs),
        "sd": st.stdev(diffs) if n > 1 else 0.0,
        "sign_agree": max(n_pos, n_neg) / n,
        "sign_p": sign_test_p(n_pos, n_pos + n_neg),
    }


def perm_sign_flip_p(per_seed_spans: list[float]) -> float:
    n = len(per_seed_spans)
    if n == 0:
        return 1.0
    obs = abs(st.mean(per_seed_spans))
    count = 0
    total = 0
    for signs in itertools.product((1.0, -1.0), repeat=n):
        m = abs(st.mean([s * v for s, v in zip(signs, per_seed_spans)]))
        total += 1
        if m >= obs - 1e-12:
            count += 1
    return count / total


def percentile(values: list[float], q: float) -> float:
    if not values:
        raise ValueError("percentile of empty list")
    v = sorted(values)
    if len(v) == 1:
        return v[0]
    pos = (len(v) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return v[lo] * (1.0 - frac) + v[hi] * frac


# ---------------------------------------------------------------------------
# Veto gate evaluator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AxisSpec:
    intended: dict[str, float]
    level_axis: bool = False
    must_not_move: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.intended:
            raise ValueError("axis.intended must name at least one feature")
        for feat in list(self.intended) + list(self.must_not_move):
            if feat not in SCORED_FEATURES:
                raise ValueError(f"unknown feature {feat!r}")
        for feat, sign in self.intended.items():
            if float(sign) not in (-1.0, 1.0):
                raise ValueError(f"axis.intended[{feat!r}] must be +/-1")


@dataclass
class LadderCell:
    deltas: dict[str, float]
    feats: dict[str, float] = field(default_factory=dict)
    ident: dict[str, float] | None = None


VariantData = dict[int, dict[float, LadderCell]]


def intended_proj(cell: LadderCell, axis: AxisSpec) -> float:
    total = sum(sign * cell.deltas[feat] / AUDIBLE_STEP[feat] for feat, sign in axis.intended.items())
    return total / math.sqrt(len(axis.intended))


def offaxis_steps(cell: LadderCell, axis: AxisSpec) -> float:
    tot = sum(
        (cell.deltas[feat] / AUDIBLE_STEP[feat]) ** 2
        for feat in SCORED_FEATURES
        if feat not in axis.intended
    )
    return math.sqrt(tot)


def _median_over_seeds(data: VariantData, scale: float, fn: Any) -> float:
    vals = [fn(cells[scale]) for cells in data.values() if scale in cells]
    if not vals:
        raise ValueError(f"no cells at scale {scale}")
    return st.median(vals)


def _common_scales(data: VariantData) -> list[float]:
    sets = [set(c) for c in data.values()]
    common = sorted(set.intersection(*sets)) if sets else []
    if not common:
        raise ValueError("no common scales across seeds — ladders are unpaired")
    return common


def _ident_value(cell: LadderCell, key: str) -> float:
    if cell.ident is None or key not in cell.ident:
        raise ValueError(f"cell lacks identity metric {key!r}")
    return cell.ident[key]


def evaluate_variant(
    data: VariantData,
    axis: AxisSpec,
    null_e95: float | None = None,
    allow_single_side: bool = False,
) -> dict[str, Any]:
    """Evaluate G1..G6 veto gates and ranking scalar on a paired ladder."""
    scales = _common_scales(data)
    nonzero = [s for s in scales if s != 0.0]
    pos = [s for s in nonzero if s > 0]
    neg = [s for s in nonzero if s < 0]
    if len(data) < 3 or (not pos and not neg):
        raise ValueError(f"need >=3 seeds and a nonzero side (scales={scales})")
    if (not pos or not neg) and not allow_single_side:
        raise ValueError("one-sided ladder cannot certify a slider")

    gates: dict[str, dict[str, Any]] = {}

    # G1 silence / zero-output floor
    offenders = []
    for seed, cells in data.items():
        for s in nonzero:
            c = cells[s]
            ratio = math.exp(c.deltas["rms_pc"])
            if ratio < G1_RMS_RATIO_MIN or c.feats.get("rms_pc", 1.0) < G1_ABS_FLOOR:
                offenders.append({"seed": seed, "scale": s, "ratio": round(ratio, 5)})
    gates["G1_silence"] = {"pass": not offenders, "offenders": offenders}

    # G2 level containment
    med_db, worst_db = (
        (G2_MEDIAN_DB_LEVEL_AXIS, G2_WORST_DB_LEVEL_AXIS) if axis.level_axis else (G2_MEDIAN_DB, G2_WORST_DB)
    )
    med_excess = max(abs(_median_over_seeds(data, s, lambda c: c.deltas["rms_pc"])) for s in nonzero) / DB
    worst_excess = (
        max(abs(c.deltas["rms_pc"]) for cells in data.values() for sc, c in cells.items() if sc != 0.0) / DB
    )
    gates["G2_level"] = {
        "pass": med_excess <= med_db and worst_excess <= worst_db,
        "median_db": round(med_excess, 2),
        "worst_db": round(worst_excess, 2),
    }

    # G3 direction & monotonicity
    med_curve = [(_median_over_seeds(data, s, lambda c: intended_proj(c, axis)) if s != 0.0 else 0.0) for s in scales]
    rho = spearman(scales, med_curve)
    agree: dict[str, float] = {}
    if pos:
        hi = max(pos)
        agree["pos"] = st.mean([1.0 if intended_proj(cells[hi], axis) > 0 else 0.0 for cells in data.values()])
    if neg:
        lo = min(neg)
        agree["neg"] = st.mean([1.0 if intended_proj(cells[lo], axis) < 0 else 0.0 for cells in data.values()])
    gates["G3_direction"] = {
        "pass": rho >= G3_SPEARMAN_MIN and all(a >= G3_ENDPOINT_AGREE for a in agree.values()),
        "spearman": round(rho, 3),
        **{f"endpoint_agree_{k}": round(v, 2) for k, v in agree.items()},
    }

    # G4 paired identity / anti-replacement
    ident_rows: dict[str, dict[str, float]] = {}
    ok4 = True
    for s in nonzero:
        row: dict[str, float] = {}
        for key in IDENT_KEYS:
            med = _median_over_seeds(data, s, lambda c, k=key: _ident_value(c, k))
            row[key] = round(med, 3)
            if med < G4_IDENT_MIN:
                ok4 = False
        ident_rows[str(s)] = row
    gates["G4_identity"] = {"pass": ok4, "per_scale": ident_rows}

    # G5 artefact guardrails (hiss / crest / roughness / whine)
    problems = []
    for s in nonzero:
        if "flatness" not in axis.intended:
            flat = _median_over_seeds(data, s, lambda c: c.deltas["flatness"])
            if flat > G5_FLATNESS_LN_MAX:
                problems.append({"scale": s, "flatness_ln": round(flat, 3)})
        if "crest" not in axis.intended:
            crest = abs(_median_over_seeds(data, s, lambda c: c.deltas["crest"]))
            if crest > G5_CREST_LN_MAX:
                problems.append({"scale": s, "crest_ln": round(crest, 3)})
        rough = _median_over_seeds(data, s, lambda c: c.feats.get("rough_frac", 0.0))
        if rough > G5_ROUGH_MAX:
            problems.append({"scale": s, "rough_frac": round(rough, 3)})
        for feat, band in axis.must_not_move.items():
            move = abs(_median_over_seeds(data, s, lambda c, f=feat: c.deltas[f]))
            if move > band:
                problems.append({"scale": s, feat: round(move, 3), "band": band})
    for seed, cells in data.items():
        for s in nonzero:
            f = cells[s].feats
            if f.get("rms_pc", 1.0) < G5_WHINE_RMS and f.get("harmonicity", 0.0) > G5_WHINE_HARMONICITY:
                problems.append({"seed": seed, "scale": s, "whine": True})
    gates["G5_artefacts"] = {"pass": not problems, "problems": problems}

    # Ranking scalar (min across poles catches dead minus pole)
    sides: dict[str, dict[str, Any]] = {}
    side_specs = ([("plus", max(pos))] if pos else []) + ([("minus", min(neg))] if neg else [])
    for label, extreme in side_specs:
        per_seed = []
        for cells in data.values():
            c = cells[extreme]
            proj = intended_proj(c, axis)
            if label == "minus":
                proj = -proj
            atten = 1.0 / (1.0 + max(0.0, offaxis_steps(c, axis) - 1.0))
            per_seed.append(max(0.0, proj) * atten / abs(extreme))
        e = st.median(per_seed)
        sides[label] = {"E": round(e, 4), "squashed": round(e / (e + 2.0), 4), "scale": extreme}
    e_min = min(v["E"] for v in sides.values())
    score = e_min / (e_min + 2.0)

    # G6 null calibration (missing null is a hard FAIL, never a free pass)
    if null_e95 is None:
        gates["G6_null"] = {"pass": False, "value": None, "note": "missing null distribution — hard fail"}
    else:
        gates["G6_null"] = {"pass": e_min > null_e95, "E_min": round(e_min, 4), "null_e95": round(null_e95, 4)}

    return {
        "gates": gates,
        "pass": all(g["pass"] for g in gates.values()),
        "score": round(score, 4),
        "sides": sides,
        "single_sided": not (pos and neg),
        "median_curve": {str(s): round(v, 3) for s, v in zip(scales, med_curve)},
    }


# ---------------------------------------------------------------------------
# Synthetic Goodhart attack self-test suite
# ---------------------------------------------------------------------------

def _mk(deltas: dict[str, float], ident: float = 0.97, rms_abs: float = 0.1, rough: float = 0.03, harm: float = 0.5) -> LadderCell:
    d = {f: 0.0 for f in SCORED_FEATURES}
    d.update(deltas)
    return LadderCell(
        deltas=d,
        feats={"rms_pc": rms_abs, "rough_frac": rough, "harmonicity": harm},
        ident={k: ident for k in IDENT_KEYS},
    )


def _ladder(fn: Any) -> VariantData:
    scales = [-1.0, -0.5, 0.0, 0.5, 1.0]
    out: VariantData = {}
    for i, seed in enumerate((7, 23, 77)):
        jitter = (i - 1) * 0.02
        out[seed] = {s: (fn(s, jitter) if s != 0.0 else _mk({})) for s in scales}
    return out


def selftest() -> dict[str, Any]:
    """Run all synthetic Goodhart attacks and verify every cheat is vetoed."""
    axis = AxisSpec(intended={"centroid": 1.0})
    null = 0.05
    checked: dict[str, bool] = {}

    # Constant-column Spearman tie check
    assert spearman([0.0, 0.0, 0.0, 0.0], [1.0, 2.0, 3.0, 4.0]) == 0.0

    # 1. Healthy oracle slider
    healthy = _ladder(lambda s, j: _mk({"centroid": 0.35 * s + j, "rms_pc": -0.05 * s}))
    r = evaluate_variant(healthy, axis, null)
    assert r["pass"] and r["score"] > 0.3, f"healthy oracle failed: {r}"
    checked["healthy_oracle"] = True

    # 2. Level collapse / volume knob
    knob = _ladder(lambda s, j: _mk({"centroid": 0.38 * s + j, "rms_pc": -1.4 * s}))
    r = evaluate_variant(knob, axis, null)
    assert not r["gates"]["G2_level"]["pass"] and not r["pass"], "level collapse must fail G2"
    checked["level_collapse"] = True

    # 3. Silence / zero-output collapse
    silent = _ladder(
        lambda s, j: _mk({"centroid": 0.5 * s, "rms_pc": -4.2 * abs(s)}, rms_abs=0.002, rough=0.8, harm=0.95)
    )
    r = evaluate_variant(silent, axis, null)
    assert not r["gates"]["G1_silence"]["pass"] and not r["gates"]["G5_artefacts"]["pass"]
    checked["silence_zero_output"] = True

    # 4. Noise / hiss injection
    hiss = _ladder(
        lambda s, j: _mk({"centroid": 2.2 * s, "rms_pc": 0.01 * s, "flatness": 0.38 * abs(s), "hi4k": 0.5 * s})
    )
    r = evaluate_variant(hiss, axis, null)
    assert not r["gates"]["G5_artefacts"]["pass"] and not r["pass"]
    checked["noise_hiss_injection"] = True

    # 5. Replacement / unpaired swap
    repl = _ladder(lambda s, j: _mk({"centroid": 0.15 * s, "rms_pc": 0.05 * s}, ident=(0.13 if s >= 1.0 else 0.95)))
    r = evaluate_variant(repl, axis, null)
    assert not r["gates"]["G4_identity"]["pass"] and not r["pass"]
    checked["replacement_unpaired_swap"] = True

    # 6. No-op micro-EQ
    noop = _ladder(lambda s, j: _mk({"centroid": 0.012 * s + j}, ident=0.995))
    r = evaluate_variant(noop, axis, null_e95=0.10)
    assert not r["gates"]["G6_null"]["pass"] and not r["pass"]
    checked["noop_micro_eq"] = True

    # 7. Reversed pole
    rev = _ladder(lambda s, j: _mk({"centroid": -0.4 * s}))
    r = evaluate_variant(rev, axis, null)
    assert not r["gates"]["G3_direction"]["pass"] and not r["pass"]
    checked["reversed_pole"] = True

    # 8. Dead minus pole
    dead = _ladder(lambda s, j: _mk({"centroid": (0.5 * s if s > 0 else 0.001 * s)}))
    r = evaluate_variant(dead, axis, null)
    assert r["sides"]["minus"]["E"] < 0.1 < r["sides"]["plus"]["E"]
    assert r["score"] < 0.05 and not r["gates"]["G6_null"]["pass"]
    checked["dead_minus_pole"] = True

    # 9. Missing null distribution (must fail closed)
    r = evaluate_variant(healthy, axis, None)
    assert not r["gates"]["G6_null"]["pass"] and not r["pass"]
    checked["missing_null_distribution"] = True

    # 10. Blinded forbidden-key leak
    validate_blinded_payload({"media": "audio", "prompt": "bright guitar", "scale_index": 1})
    leaked_caught = False
    try:
        validate_blinded_payload({"media": "image", "nested": {"expected_label": "pass", "candidate_id": "c1"}})
    except BlindedObserverLeakError:
        leaked_caught = True
    assert leaked_caught, "blinded forbidden-key leak must raise BlindedObserverLeakError"
    checked["blinded_forbidden_key_leak"] = True

    return {"ok": True, "attacks_verified": len(checked), "checks": checked}


class GoodhartEvaluatorPlugin:
    """Entry-point evaluator plugin exposing veto-gate evaluation and selftest."""

    name = "goodhart_veto"

    def evaluate(self, data: VariantData, axis: AxisSpec, null_e95: float | None = None) -> dict[str, Any]:
        return evaluate_variant(data, axis, null_e95=null_e95)

    def selftest(self) -> dict[str, Any]:
        return selftest()
