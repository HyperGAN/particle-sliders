"""CPU-only pure-Python tests for particle_sliders.isolation_eval."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import re

import pytest

from particle_sliders import isolation_eval as ie
from particle_sliders.isolation_eval import (
    ArmCategory,
    DialCurveMatch,
    EvalConfig,
    classify_lab_arm,
    joint_counts_v2,
    load_lab_concept_data,
    match_ordinary_curve,
    passes_effect_gate,
    rank_leaderboard,
    score_concept,
    score_lab_dump,
    score_suite,
)


def _make_dial_sweep(
    n: int = 12,
    *,
    dials: tuple[float, ...] = (0.50, 0.75, 0.90, 1.00, 1.10, 1.25, 1.50),
    effect_probes: tuple[str, ...] = ("m", "m2"),
    drift_metrics: tuple[str, ...] = ("gram", "cls"),
    base_eff: float = 2.0,
    base_drift: float = 0.40,
    seed_spread: float = 0.15,
    groups: list[str] | None = None,
) -> dict[float, list[dict[str, float | str]]]:
    """Build a clean, strictly monotone synthetic ordinary dial sweep."""
    out: dict[float, list[dict[str, float | str]]] = {}
    for d in dials:
        rows: list[dict[str, float | str]] = []
        for i in range(n):
            factor = 1.0 + seed_spread * ((i - (n - 1) / 2.0) / max(n, 1))
            row: dict[str, float | str] = {}
            if groups is not None:
                row["group"] = groups[i]
            for p_idx, p in enumerate(effect_probes):
                row[p] = base_eff * (1.0 + 0.05 * p_idx) * d * factor
            for m_idx, m in enumerate(drift_metrics):
                # Drift grows monotonically with dial (slightly sublinear/superlinear).
                scale = (d ** (0.85 + 0.15 * m_idx))
                row[m] = base_drift * (1.0 + 0.1 * m_idx) * scale * factor
            rows.append(row)
        out[d] = rows
    return out


def _scale_rows(
    rows: list[dict[str, float | str]],
    *,
    probe_scales: dict[str, float] | None = None,
    drift_scales: dict[str, float] | None = None,
) -> list[dict[str, float | str]]:
    probe_scales = probe_scales or {}
    drift_scales = drift_scales or {}
    out: list[dict[str, float | str]] = []
    for r in rows:
        copy = dict(r)
        for k, s in probe_scales.items():
            copy[k] = float(copy[k]) * s
        for k, s in drift_scales.items():
            copy[k] = float(copy[k]) * s
        out.append(copy)
    return out


# ---------------------------------------------------------------------------
# 1. Exact-knot matching & curve edge cases
# ---------------------------------------------------------------------------


def test_match_ordinary_curve_exact_knots_not_ambiguous():
    dial_strengths = [
        (0.50, 0.58),
        (0.75, 0.76),
        (0.90, 0.96),
        (1.00, 1.00),
        (1.10, 1.20),
        (1.25, 1.52),
        (1.50, 1.96),
    ]
    dial_drifts = {
        "gram": [0.68, 0.86, 0.96, 1.00, 1.08, 1.18, 1.29],
        "cls": [0.55, 0.84, 0.96, 1.00, 1.29, 1.53, 1.96],
    }

    # Exact interior knot (e.g. raw / where-gain at 1.0000) matches ONCE.
    m_mid = match_ordinary_curve(1.00, dial_strengths, dial_drifts)
    assert isinstance(m_mid, DialCurveMatch)
    assert m_mid.status == "ok"
    assert m_mid.bracket_count == 1
    assert math.isclose(m_mid.matched_dial, 1.00, abs_tol=1e-12)
    assert math.isclose(m_mid.matched_drifts["gram"], 1.00, abs_tol=1e-12)
    assert math.isclose(m_mid.matched_drifts["cls"], 1.00, abs_tol=1e-12)

    # Exact bottom & top knots each match once.
    m_lo = match_ordinary_curve(0.58, dial_strengths, dial_drifts)
    assert m_lo.status == "ok" and m_lo.bracket_count == 1
    assert math.isclose(m_lo.matched_dial, 0.50, abs_tol=1e-12)
    assert math.isclose(m_lo.matched_drifts["gram"], 0.68, abs_tol=1e-12)

    m_hi = match_ordinary_curve(1.96, dial_strengths, dial_drifts)
    assert m_hi.status == "ok" and m_hi.bracket_count == 1
    assert math.isclose(m_hi.matched_dial, 1.50, abs_tol=1e-12)
    assert math.isclose(m_hi.matched_drifts["cls"], 1.96, abs_tol=1e-12)

    # Unsorted dial input gives identical result.
    rev_strengths = list(reversed(dial_strengths))
    rev_drifts = {k: list(reversed(v)) for k, v in dial_drifts.items()}
    m_rev = match_ordinary_curve(1.00, rev_strengths, rev_drifts)
    assert m_rev == m_mid


def test_match_ordinary_curve_nonmonotonic_and_out_of_range():
    # Genuine non-monotonic curve doubling back across target=1.0
    nonmono_strengths = [(0.5, 0.5), (1.0, 1.2), (1.5, 0.8)]
    nonmono_drifts = {"gram": [0.6, 1.0, 1.3]}
    m_amb = match_ordinary_curve(1.0, nonmono_strengths, nonmono_drifts)
    assert m_amb.status == "ambiguous"
    assert m_amb.bracket_count == 2
    assert m_amb.matched_dial is None
    assert m_amb.matched_drifts == {"gram": None}

    # Out of range
    m_below = match_ordinary_curve(0.3, nonmono_strengths, nonmono_drifts)
    assert m_below.status == "below_range" and m_below.bracket_count == 0
    m_above = match_ordinary_curve(1.4, nonmono_strengths, nonmono_drifts)
    assert m_above.status == "above_range" and m_above.bracket_count == 0

    # Invalid inputs
    assert match_ordinary_curve(float("nan"), nonmono_strengths, nonmono_drifts).status == "invalid"
    assert match_ordinary_curve(1.0, [(1.0, 1.0)], {"gram": [1.0]}).status == "invalid"
    with pytest.raises(ValueError):
        match_ordinary_curve(1.0, nonmono_strengths, {"gram": [0.6, 1.0]})


# ---------------------------------------------------------------------------
# 2. Anti-Goodharting tests
# ---------------------------------------------------------------------------


def test_anti_goodhart_negative_change_win_blocked():
    """Negative candidate effect cannot claim a win even when raw is more negative."""
    dials = _make_dial_sweep(n=12)
    raw = dials[1.00]
    # Simulate fur/alpaca-1: raw is negative on row 0
    raw[0]["m"] = -0.35
    raw[0]["m2"] = -0.86
    # Dead candidate (like rotate): tiny effect, still negative m on row 0, tiny gram/cls
    cand = _scale_rows(raw, probe_scales={"m": 0.1, "m2": 0.1}, drift_scales={"gram": 0.3, "cls": 0.3})
    cand[0]["m"] = -0.18
    cand[0]["m2"] = 0.53
    cand[0]["gram"] = float(raw[0]["gram"]) * 0.25
    cand[0]["cls"] = float(raw[0]["cls"]) * 0.25

    cfg = EvalConfig(bootstrap_draws=200)
    jc = joint_counts_v2(cand, raw, dials, config=cfg)
    assert jc["wins"] == 0, "negative m on candidate must NOT count as a win"
    assert jc["after"] == 0
    gate = passes_effect_gate(cand, raw, config=cfg)
    assert not gate["passes"]


def test_anti_goodhart_turning_dial_down_blocked():
    """A 0.9x dial with reduced drift cannot pass the effect gate."""
    dials = _make_dial_sweep(n=12)
    raw = dials[1.00]
    dial090 = dials[0.90]
    # Even if dial090 happens to edge out raw on 3 noisy rows, mean effect is ~0.90 < 0.95.
    gate = passes_effect_gate(dial090, raw, config=EvalConfig(bootstrap_draws=200))
    assert gate["mean_strength"] == pytest.approx(0.90, abs=1e-6)
    assert not gate["passes"]


def test_anti_goodhart_gram_gaming_wrecking_cls_demoted():
    """Gaming gram while exploding cls (relay-mute-140 pattern) is demoted behind balanced isolation."""
    dials = _make_dial_sweep(n=12)
    raw = dials[1.00]
    cfg = EvalConfig(bootstrap_draws=500, bootstrap_seed=42)

    # Gamer: cuts gram by 15%, explodes cls by +35% at 1.15x effect
    gamer = _scale_rows(
        raw,
        probe_scales={"m": 1.15, "m2": 1.15},
        drift_scales={"gram": 0.85, "cls": 1.45},
    )
    # Balanced (surg-paired pattern): 1.25x effect, better than ordinary on BOTH gram and cls
    balanced = _scale_rows(
        raw,
        probe_scales={"m": 1.25, "m2": 1.25},
        drift_scales={"gram": 1.05, "cls": 0.98},
    )

    # Per-row joint_counts_v2 blocks gamer because cls >= raw_cls
    jc_gamer = joint_counts_v2(gamer, raw, dials, config=cfg)
    assert jc_gamer["wins"] == 0

    sc_gamer = score_concept("gamer", ArmCategory.WEIGHTS_CLOCK_BAKED, gamer, dials, concept="fur", config=cfg)
    sc_bal = score_concept("balanced", ArmCategory.WEIGHTS_PURE, balanced, dials, concept="fur", config=cfg)

    assert sc_gamer.matched_drift_ratios["gram"] < 1.0
    assert sc_gamer.matched_drift_ratios["cls"] > 1.0
    assert sc_gamer.matched_worst_drift > 1.0
    assert not sc_gamer.verified_beat

    assert sc_bal.matched_worst_drift is not None and sc_bal.matched_worst_drift < 1.0
    assert sc_bal.matched_worst_drift < sc_gamer.matched_worst_drift


def test_anti_goodhart_single_seed_outlier_caught():
    """One massive positive outlier masking weak median (delay3/fur pattern) is caught."""
    dials = _make_dial_sweep(n=12)
    raw = dials[1.00]
    # 11 of 12 rows are 0.82x raw (weaker!), while row 0 is +3.5x raw -> mean_strength > 1.04!
    cand = _scale_rows(raw, probe_scales={"m": 0.82, "m2": 0.82}, drift_scales={"gram": 0.5, "cls": 0.7})
    cand[0]["m"] = float(raw[0]["m"]) * 3.8
    cand[0]["m2"] = float(raw[0]["m2"]) * 3.8

    gate = passes_effect_gate(cand, raw, config=EvalConfig(bootstrap_draws=100))
    assert gate["mean_strength"] > 1.0
    assert gate["trimmed_strength"] < 0.90
    assert gate["median_effect_delta"] < 0.0
    assert not gate["passes"]
    assert not gate["passes_strict_median"]

    # Even if trimmed_strength barely clears 0.95 (7 rows at 0.94, 4 rows at 1.05, 1 outlier),
    # require_positive_median_delta=True catches negative median delta.
    cand2 = [dict(r) for r in raw]
    for i in range(7):
        cand2[i]["m"] = float(raw[i]["m"]) * 0.94
        cand2[i]["m2"] = float(raw[i]["m2"]) * 0.94
    for i in range(7, 11):
        cand2[i]["m"] = float(raw[i]["m"]) * 1.04
        cand2[i]["m2"] = float(raw[i]["m2"]) * 1.04
    cand2[11]["m"] = float(raw[11]["m"]) * 1.50
    cand2[11]["m2"] = float(raw[11]["m2"]) * 1.50

    gate_relaxed = passes_effect_gate(cand2, raw, config=EvalConfig(require_positive_median_delta=False))
    gate_strict = passes_effect_gate(cand2, raw, config=EvalConfig(require_positive_median_delta=True))
    assert gate_relaxed["passes"]
    assert gate_relaxed["median_effect_delta"] < 0.0
    assert not gate_relaxed["passes_strict_median"]
    assert not gate_strict["passes"]


def test_anti_goodhart_early_muting_caught_by_worst_concept_suite_floor():
    """Early-muting wins texture (`fur`) but breaks structural framing (`close-up`) -> caught by score_suite."""
    fur_dials = _make_dial_sweep(n=12)
    closeup_dials = _make_dial_sweep(n=12)
    cfg = EvalConfig(bootstrap_draws=400, bootstrap_seed=7)

    # Timed early-muter: crushes fur drift (0.50), but kills close-up effect (0.55)
    muter_fur = _scale_rows(fur_dials[1.00], probe_scales={"m": 1.05, "m2": 1.05}, drift_scales={"gram": 0.50, "cls": 0.65})
    muter_cu = _scale_rows(closeup_dials[1.00], probe_scales={"m": 0.55, "m2": 0.55}, drift_scales={"gram": 0.45, "cls": 0.50})

    # Sampling-invariant pure weights: consistent 0.90 matched drift on BOTH fur and close-up
    pure_fur = _scale_rows(fur_dials[1.00], probe_scales={"m": 1.15, "m2": 1.15}, drift_scales={"gram": 0.98, "cls": 0.95})
    pure_cu = _scale_rows(closeup_dials[1.00], probe_scales={"m": 1.15, "m2": 1.15}, drift_scales={"gram": 0.98, "cls": 0.95})

    suite_muter = score_suite(
        {
            "fur": score_concept("early-mute", ArmCategory.TIMING, muter_fur, fur_dials, concept="fur", config=cfg),
            "close-up": score_concept("early-mute", ArmCategory.TIMING, muter_cu, closeup_dials, concept="close-up", config=cfg),
        },
        config=cfg,
    )
    suite_pure = score_suite(
        {
            "fur": score_concept("pure-iso", ArmCategory.WEIGHTS_PURE, pure_fur, fur_dials, concept="fur", config=cfg),
            "close-up": score_concept("pure-iso", ArmCategory.WEIGHTS_PURE, pure_cu, closeup_dials, concept="close-up", config=cfg),
        },
        config=cfg,
    )

    assert suite_muter.concept_scores["fur"].passes_effect_gate
    assert not suite_muter.concept_scores["close-up"].passes_effect_gate
    assert not suite_muter.passes_effect_gate_all
    assert not suite_muter.verified_beat_all

    assert suite_pure.passes_effect_gate_all
    assert suite_pure.verified_beat_all
    assert suite_pure.worst_concept_drift is not None and suite_pure.worst_concept_drift < 1.0


# ---------------------------------------------------------------------------
# 3. Prompt-grouped bootstrap determinism, cache parity & monotonicity
# ---------------------------------------------------------------------------


def test_prompt_grouped_bootstrap_determinism_and_monotone_detection():
    groups = [f"prompt_{i // 2}" for i in range(12)]  # 6 prompts x 2 seeds each
    dials = _make_dial_sweep(n=12, groups=groups)
    cand = _scale_rows(dials[1.00], probe_scales={"m": 1.15, "m2": 1.15}, drift_scales={"gram": 0.95, "cls": 0.92})
    cfg = EvalConfig(bootstrap_draws=1000, bootstrap_seed=12345)

    r1 = score_concept("cand", ArmCategory.WEIGHTS_PURE, cand, dials, concept="c1", config=cfg)
    r2 = score_concept("cand", ArmCategory.WEIGHTS_PURE, cand, dials, concept="c1", config=cfg)
    assert r1.to_dict() == r2.to_dict()
    assert r1.num_rows == 12
    assert r1.num_groups == 6
    assert r1.monotone_dial_resamples == r1.valid_resamples == 1000
    assert r1.verified_beat

    # Cache vs non-cache bit-for-bit parity
    cache = ie._build_bootstrap_cache(dials, 1.00, cfg)
    r_cached = score_concept(
        "cand", ArmCategory.WEIGHTS_PURE, cand, dials, concept="c1", config=cfg, _bootstrap_cache=cache
    )
    assert r_cached.to_dict() == r1.to_dict()

    # Noisy dial sweep where dial 0.90 beats 1.00 on half the prompts -> non-monotonic bootstrap draws detected
    noisy = _make_dial_sweep(n=12, groups=groups)
    for i in range(6):
        noisy[0.90][i]["m"] = float(noisy[1.00][i]["m"]) * 1.25
        noisy[0.90][i]["m2"] = float(noisy[1.00][i]["m2"]) * 1.25
    r_noisy = score_concept("cand", ArmCategory.WEIGHTS_PURE, cand, noisy, concept="c1", config=cfg)
    assert 0 < r_noisy.monotone_dial_resamples < r_noisy.valid_resamples

    # bootstrap_draws=0 disables CIs cleanly
    r_zero = score_concept(
        "cand", ArmCategory.WEIGHTS_PURE, cand, dials, concept="c1", config=EvalConfig(bootstrap_draws=0)
    )
    assert r_zero.valid_resamples == 0
    assert r_zero.worst_drift_ci95 is None
    assert not r_zero.verified_beat


# ---------------------------------------------------------------------------
# 4. Strict ArmCategory partitioning, ranking & lab arm classification
# ---------------------------------------------------------------------------


def test_rank_leaderboard_strict_partitioning_and_tier_order():
    dials = _make_dial_sweep(n=12)
    cfg = EvalConfig(bootstrap_draws=300, bootstrap_seed=99)

    def _mk_suite(mid: str, cat: ArmCategory, p_scale: float, d_scale: float, noisy_row: bool = False):
        cand = _scale_rows(dials[1.00], probe_scales={"m": p_scale, "m2": p_scale}, drift_scales={"gram": d_scale, "cls": d_scale})
        if noisy_row:
            # Make drift close to ordinary with high variance so CI crosses 1.0 (provisional)
            for i in range(12):
                cand[i]["gram"] = float(dials[1.00][i]["gram"]) * (0.75 if i % 2 == 0 else 1.20)
                cand[i]["cls"] = float(dials[1.00][i]["cls"]) * (0.75 if i % 2 == 0 else 1.20)
        cs = score_concept(mid, cat, cand, dials, concept="fur", config=cfg)
        return score_suite({"fur": cs}, config=cfg)

    s_ver = _mk_suite("pure-verified", ArmCategory.WEIGHTS_PURE, 1.15, 0.90)
    s_prov = _mk_suite("pure-provisional", ArmCategory.WEIGHTS_PURE, 1.00, 0.98, noisy_row=True)
    s_fail = _mk_suite("pure-fail", ArmCategory.WEIGHTS_PURE, 0.70, 0.60)
    s_clock = _mk_suite("clock-baked", ArmCategory.WEIGHTS_CLOCK_BAKED, 1.15, 0.85)
    s_time = _mk_suite("timed-arm", ArmCategory.TIMING, 1.15, 0.60)
    s_comb = _mk_suite("comb-arm", ArmCategory.COMBINED, 1.15, 0.55)
    s_ctrl = _mk_suite("raw", ArmCategory.CONTROL, 1.00, 1.00)

    assert s_ver.verified_beat_all
    assert s_prov.passes_effect_gate_all and not s_prov.verified_beat_all
    assert not s_fail.passes_effect_gate_all

    lb = rank_leaderboard([s_fail, s_time, s_ctrl, s_prov, s_clock, s_comb, s_ver])
    assert list(lb.keys()) == [
        "weights-pure",
        "weights-clock-baked",
        "timing",
        "combined",
        "control",
    ]
    assert [s.method_id for s in lb["weights-pure"]] == [
        "pure-verified",
        "pure-provisional",
        "pure-fail",
    ]
    assert [s.method_id for s in lb["timing"]] == ["timed-arm"]
    assert [s.method_id for s in lb["weights-clock-baked"]] == ["clock-baked"]

    lb_elig_only = rank_leaderboard(
        [s_fail, s_time, s_ver],
        eligible_categories=(ArmCategory.WEIGHTS_PURE,),
        include_ineligible=False,
    )
    assert list(lb_elig_only.keys()) == ["weights-pure"]


def test_classify_lab_arm_all_families():
    assert classify_lab_arm("raw", {"kind": "control"}) is ArmCategory.CONTROL
    assert classify_lab_arm("dial090", {"kind": "control"}) is ArmCategory.CONTROL
    assert classify_lab_arm("delay3", {"kind": "timing"}) is ArmCategory.TIMING
    assert classify_lab_arm("surg-paired-push-wait3", {"kind": "combined"}) is ArmCategory.COMBINED

    for pure_id in ("surg-paired", "surg-paired-half", "surg-paired-push", "pair-fixed", "frame-climb", "cohort", "where", "rotate", "paired-x115", "carrier-plain"):
        assert classify_lab_arm(pure_id, {"kind": "weights", "implementation": []}) is ArmCategory.WEIGHTS_PURE

    for baked_id in (
        "learn-high-x103",
        "polish-hybrid",
        "relay-mute-140",
        "cancel-60",
        "post280",
        "end-diag-7",
        "training-x160",
        "carrier-base",
        "carrier-move",
        "surg-paired-time",
        "surg-paired-time-clean",
    ):
        assert classify_lab_arm(baked_id, {"kind": "weights", "implementation": []}) is ArmCategory.WEIGHTS_CLOCK_BAKED

    assert (
        classify_lab_arm(
            "paired",
            {
                "kind": "weights",
                "implementation": [
                    {"function": "anima.fit", "url": ""},
                    {"function": "train.ChangedPairs", "url": ""},
                ],
            },
        )
        is ArmCategory.WEIGHTS_PURE
    )
    # Fallback by implementation metadata even for a novel ID
    assert (
        classify_lab_arm(
            "custom-clock-experiment",
            {"kind": "weights", "implementation": [{"function": "clock_gate.compile_gate", "url": ""}]},
        )
        is ArmCategory.WEIGHTS_CLOCK_BAKED
    )


# ---------------------------------------------------------------------------
# 5. Multi-modal generic test & frozen-lab loader / CLI
# ---------------------------------------------------------------------------


def test_multimodal_generic_llm_audio_probes_and_json_roundtrip():
    """Proves modality independence using custom LLM/audio probe & drift names."""
    cfg = EvalConfig(
        effect_probes=("target_logit",),
        drift_metrics=("kl_div", "speaker_drift"),
        bootstrap_draws=400,
        bootstrap_seed=77,
    )
    dials = _make_dial_sweep(
        n=10,
        effect_probes=("target_logit",),
        drift_metrics=("kl_div", "speaker_drift"),
        base_eff=3.5,
        base_drift=0.12,
    )
    cand = _scale_rows(
        dials[1.00],
        probe_scales={"target_logit": 1.20},
        drift_scales={"kl_div": 0.90, "speaker_drift": 0.85},
    )
    cs = score_concept("llm-audio-pure", ArmCategory.WEIGHTS_PURE, cand, dials, concept="tone", config=cfg)
    suite = score_suite({"tone": cs}, config=cfg)
    assert suite.passes_effect_gate_all
    assert suite.verified_beat_all
    assert set(cs.matched_drift_ratios.keys()) == {"kl_div", "speaker_drift"}
    assert cs.matched_worst_drift is not None and cs.matched_worst_drift < 0.85

    # Must serialize strictly with allow_nan=False
    serialized = json.dumps(suite.to_dict(), allow_nan=False)
    decoded = json.loads(serialized)
    assert decoded["method_id"] == "llm-audio-pure"
    assert decoded["category"] == "weights-pure"


def test_load_and_score_lab_dump_and_cli(tmp_path: Path):
    """Test load_lab_concept_data, score_lab_dump, scene mismatch check, and CLI."""
    dials = _make_dial_sweep(n=8)
    fields = ["key", "seed", "sha", "m", "m2", "gram", "cls"]
    scenes = [{"key": f"item{i}-1", "seed": 100 + i} for i in range(8)]

    def _pack(rows: list[dict[str, float | str]]) -> list[list[object]]:
        return [
            [scenes[i]["key"], scenes[i]["seed"], "0" * 64, r["m"], r["m2"], r["gram"], r["cls"]]
            for i, r in enumerate(rows)
        ]

    cand_pure = _scale_rows(dials[1.00], probe_scales={"m": 1.15, "m2": 1.15}, drift_scales={"gram": 0.92, "cls": 0.88})
    cand_baked = _scale_rows(dials[1.00], probe_scales={"m": 1.15, "m2": 1.15}, drift_scales={"gram": 0.88, "cls": 1.30})
    dial_name_map = {
        0.50: "dial050",
        0.75: "dial075",
        0.90: "dial090",
        1.00: "raw",
        1.10: "dial110",
        1.25: "dial125",
        1.50: "dial150",
    }
    concept_rows = {dial_name_map[d]: _pack(rows) for d, rows in dials.items()}
    concept_rows["surg-paired"] = _pack(cand_pure)
    concept_rows["relay-mute-140"] = _pack(cand_baked)
    concept_payload = {"fields": fields, "rows": concept_rows}

    methods_payload = {
        **{name: {"kind": "control", "label": name} for name in dial_name_map.values()},
        "surg-paired": {"kind": "weights", "label": "Paired"},
        "relay-mute-140": {"kind": "weights", "label": "Muted 140"},
    }

    loaded = load_lab_concept_data(concept_payload, methods_payload, scenes)
    assert loaded["categories"]["surg-paired"] is ArmCategory.WEIGHTS_PURE
    assert loaded["categories"]["relay-mute-140"] is ArmCategory.WEIGHTS_CLOCK_BAKED
    assert loaded["rows_by_method"]["surg-paired"][0]["group"] == "item0"

    # Scene mismatch raises ValueError
    bad_scenes = list(scenes)
    bad_scenes[0] = {"key": "wrong-1", "seed": 999}
    with pytest.raises(ValueError):
        load_lab_concept_data(concept_payload, methods_payload, bad_scenes)

    rep = score_lab_dump(
        {"fur": concept_payload, "glass": concept_payload},
        methods_payload,
        config=EvalConfig(bootstrap_draws=200, bootstrap_seed=11),
        scenes_by_concept={"fur": scenes, "glass": scenes},
    )
    assert rep["counts_by_category"]["weights-pure"] == 1
    assert rep["counts_by_category"]["weights-clock-baked"] == 1
    assert rep["leaderboard"]["weights-pure"][0]["method_id"] == "surg-paired"
    assert rep["leaderboard"]["weights-pure"][0]["verified_beat_all"] is True
    assert rep["leaderboard"]["weights-clock-baked"][0]["verified_beat_all"] is False

    # CLI test
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (tmp_path / "methods.json").write_text(json.dumps(methods_payload), encoding="utf-8")
    (data_dir / "scenes.json").write_text(json.dumps({"fur": scenes, "glass": scenes}), encoding="utf-8")
    (data_dir / "fur.json").write_text(json.dumps(concept_payload), encoding="utf-8")
    (data_dir / "glass.json").write_text(json.dumps(concept_payload), encoding="utf-8")
    out_file = tmp_path / "report.json"
    rc = ie.main([str(tmp_path), "--draws", "100", "--out", str(out_file)])
    assert rc == 0
    cli_report = json.loads(out_file.read_text(encoding="utf-8"))
    assert cli_report["leaderboard"]["weights-pure"][0]["method_id"] == "surg-paired"


# ---------------------------------------------------------------------------
# 6. Pure-stdlib & CI boundary hygiene test
# ---------------------------------------------------------------------------


def test_isolation_eval_is_pure_stdlib_and_guard_clean():
    source_path = Path(ie.__file__)
    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    allowed_stdlib = {
        "__future__",
        "argparse",
        "bisect",
        "dataclasses",
        "enum",
        "itertools",
        "json",
        "math",
        "pathlib",
        "random",
        "statistics",
        "typing",
    }
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    assert imported <= allowed_stdlib, f"Unexpected non-stdlib imports: {imported - allowed_stdlib}"
    for forbidden in ("torch", "numpy", "particlegan", "hypergan", "eps =", "clip_grad", "max_norm", "PCGrad", "CAGrad", "ema_decay"):
        assert forbidden not in source, f"Forbidden token {forbidden!r} found in isolation_eval.py"
    guard_match = re.search(
        r"(clip_grad|max_norm|PCGrad|CAGrad|eps *=|ema_decay *= *[0-9])",
        source,
    )
    assert guard_match is None, f"Formulation Guard regex matched {guard_match.group(0)!r} in isolation_eval.py"
