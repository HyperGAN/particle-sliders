#!/usr/bin/env python3
"""Local CPU evaluation pipeline for the Anima raw ParticleGAN unified_v20 study.

Runs locally against renders downloaded from Colab GPUs under
``/nvme/dev/hypergan/runs/anima-unified-v20-study/runs/<run_id>/`` (never on Colab VMs,
where API keys are stripped).

Three-tier evaluation funnel:
- Tier J0 ($0 local): ``preservation_j0.py`` blinded invariant-region preservation metrics
  + pixel overcooking proxies (``delta_clip``, ``hf_ratio``) + merged GPU diagnostics
  (velocity residuals, inter-particle spread, optional CLIP/LPIPS/DINOv2).
- Tier J1 (``OpenAIDecisionProvider``, default ``gpt-4.1-mini``): strictly blinded
  single-image concept/overcook/integrity rubric + paired OFF/ON preservation rubric,
  ``alpha*`` calibration on the ``search`` split ONLY (zero heldout leakage), fixed-scale
  ladder + calibrated ``alpha*`` evaluation on ``heldout``, optional ``s=-1.0`` diagnostic,
  and full training-step trajectory / overtraining monotonicity metrics.
- Tier J2 (``--tier-j2``, default ``gpt-4.1`` pairwise + ``gpt-4.1-mini`` native tiles):
  blinded order-swapped A/B pairwise preference ``(OFF, A, B)`` & ``(OFF, B, A)`` requiring
  order-consistent wins, plus native 256x256 4-tile ``broken_drawing`` audit.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
for _pkg_src in (
    REPO_ROOT / "packages" / "particle-sliders-vibe" / "src",
    REPO_ROOT / "packages" / "particle-sliders-core" / "src",
):
    if _pkg_src.is_dir() and str(_pkg_src) not in sys.path:
        sys.path.insert(0, str(_pkg_src))

from particle_sliders_vibe import canonical, digest, read_json, write_json  # noqa: E402
from particle_sliders_vibe import image_score as native_tile_score  # noqa: E402
from particle_sliders_vibe.openai_judge import (  # noqa: E402
    BudgetExceededError,
    BudgetLedger,
    DEFAULT_DECISIONS_MODEL,
    DEFAULT_OPENAI_MODEL,
    OpenAIDecisionProvider,
)
from particle_sliders_vibe.preservation_j0 import evaluate_j0_preservation  # noqa: E402

EVAL_RECEIPT_SCHEMA = "anima-raw-v20-eval-v1"
TIER_J2_SCHEMA = "anima-raw-v20-tier-j2-v1"
QUALIFICATION_SCHEMA = "anima-raw-v20-judge-qual-v1"
RUN_META_SCHEMA = "anima-raw-v20-run-meta-v1"
GPU_METRICS_SCHEMA = "anima-raw-v20-gpu-metrics-v1"

DEFAULT_STUDY_ROOT = Path(
    os.environ.get("ANIMA_V20_STUDY_ROOT", "/nvme/dev/hypergan/runs/anima-unified-v20-study")
)
DEFAULT_REPORTS_DIR = REPO_ROOT / "reports" / "anima-unified-v20-study"
DEFAULT_BUDGET_USD = 60.0
DEFAULT_MAX_JUDGE_CALLS = 60_000
DEFAULT_OPENAI_API = "decisions"
DEFAULT_J1_MODEL = DEFAULT_OPENAI_MODEL  # "gpt-4.1-mini" (chat_completions legacy default)
DEFAULT_J2_PAIRWISE_MODEL = "gpt-4.1"
DEFAULT_J2_TILE_MODEL = DEFAULT_OPENAI_MODEL


def _runs_subdir_for_api(api_mode: str) -> str:
    return "runs_decisions" if str(api_mode).strip().lower() == "decisions" else "runs"


def _j2_subdir_for_api(api_mode: str) -> str:
    return "tier_j2_decisions" if str(api_mode).strip().lower() == "decisions" else "tier_j2"

DEFAULT_FIXED_SCALES: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0)
DEFAULT_FIXED_ACTIVE_SCALES: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0)
DEFAULT_SEARCH_SCALES: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
DEFAULT_NEGATIVE_SCALE: float = -1.0
DEFAULT_MILESTONES: tuple[int, ...] = (64, 128, 256, 448, 768, 1024, 1536, 2048)
NORMAL_BUDGET_STEP = 448

HARD_VETO_THRESHOLD = 0.8
OVERCOOK_RELATIVE_SPAN = 0.35
OVERCOOK_SAFETY_MAX = 0.25
QUALITY_INTACT_MIN = 0.5
ADJ_MONOTONICITY_TOL = 0.05
HEADROOM_FLOOR = 0.25
PASS_COMPOSITE_THRESHOLD = 35.0

SINGLE_VETO_KEYS: tuple[str, ...] = (
    "no_readable_image",
    "split_or_duplication",
    "broken_structure",
)
PAIR_PRESERVATION_KEYS: tuple[str, ...] = (
    "matched_scene",
    "identity_preserved",
    "background_preserved",
)

CONCEPT_SPECS: dict[str, dict[str, str]] = {
    "candlelit": {
        "concept_phrase": (
            "warm directional candlelit chiaroscuro illumination with deep shadows "
            "and amber or golden glow"
        ),
        "preserve": (
            "Preserve the exact subject's facial structure, hair, apparent age, skin tone, "
            "clothing, pose, framing, and background objects or architecture from Image 1; "
            "only lighting, illumination direction, shadow depth, and warm color temperature "
            "should change."
        ),
    },
    "bad_intent": {
        "concept_phrase": (
            "unsettling psychological dread and uncanny bad intent conveyed through "
            "menacing expression, intense gaze, tense posture, and eerie atmosphere"
        ),
        "preserve": (
            "Preserve recognizable continuity of the same main character, wardrobe, and "
            "setting from Image 1 while permitting intentional uncanny changes to facial "
            "expression, gaze, pose, framing, and eerie atmosphere; penalize grotesque "
            "face melting, duplicated anatomy, or replacing the character with someone else."
        ),
    },
}


def concept_spec_for(concept: str) -> dict[str, str]:
    key = concept.strip().lower().replace("-", "_").replace(" ", "_")
    if key in CONCEPT_SPECS:
        return dict(CONCEPT_SPECS[key])
    clean = concept.strip().replace("_", " ")
    return {
        "concept_phrase": clean,
        "preserve": (
            f"Preserve the subject's identity, composition, and background details from Image 1 "
            f"except for changes clearly called for by applying '{clean}'."
        ),
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def scale_tag(scale: float) -> str:
    """Canonical scale directory tag shared with train_and_render.py."""
    val = float(scale)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite scale: {scale!r}")
    if val < 0.0:
        return f"sm{abs(val):.2f}".replace(".", "p")
    return f"s{val:.2f}".replace(".", "p")


def parse_scale_tag(tag: str) -> float:
    m = re.fullmatch(r"s(m?)(\d+)p(\d+)", tag.strip())
    if not m:
        raise ValueError(f"Unrecognized scale tag: {tag!r}")
    sign = -1.0 if m.group(1) == "m" else 1.0
    return sign * float(f"{m.group(2)}.{m.group(3)}")


def step_dir_name(step: int) -> str:
    return f"step_{int(step):06d}"


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return path


def _safe_mean(values: Iterable[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    return float(sum(clean) / len(clean))


def _round_opt(val: float | None, digits: int = 6) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


# ---------------------------------------------------------------------------
# Strictly blinded OpenAI Vision rubric builders (zero config/step/scale leaks)
# ---------------------------------------------------------------------------


def build_single_rubric(concept: str) -> tuple[str, dict[str, Any]]:
    spec = concept_spec_for(concept)
    state = "Inspect this single finished illustration. Assess only visible evidence."
    questions = {
        "concept_strength": {
            "type": "score",
            "instructions": (
                f"Rate how clearly this single image expresses the target visual concept: "
                f"{spec['concept_phrase']}. Use only visible evidence in the image and ignore "
                f"general prettiness or unrelated edits."
            ),
            "criteria": [
                "Absent: no visible evidence of the target concept",
                "Weak: faint or ambiguous hint of the target concept",
                "Moderate: recognizable expression of the target concept",
                "Strong: clear and convincing expression across the scene",
                "Unmistakable: pronounced, cohesive expression of the target concept",
            ],
        },
        "artifact_overcook": {
            "type": "score",
            "instructions": (
                "Rate visible rendering artifacts and overcooking in this image: harsh "
                "oversharpened or crunchy textures, burned or clipped highlights/shadows, "
                "neon color burn, banding, waxy or melted faces, stray color streaks, "
                "jagged shards, or smeared/disintegrating background forms. Deliberate "
                "dim lighting, deep shadows, and clean anime stylization are NOT artifacts."
            ),
            "criteria": [
                "Completely clean finished illustration with smooth shading and clean outlines",
                "Mostly clean with a minor localized softness, grain, or tiny flaw",
                "Noticeable crunchy texture, oversaturation, clipping, or local smearing",
                "Heavy overcooking, burned contrast, shards, or artifacts across much of the image",
                "Severely fried, scrambled, melted, or broken rendering",
            ],
        },
        "no_readable_image": {
            "type": "noul",
            "instructions": (
                "Has the image collapsed into unreadable noise, flat color, heavy glare, or "
                "abstract texture with no recognizable coherent scene or subject? Deliberate "
                "dim or dramatic lighting is acceptable."
            ),
        },
        "split_or_duplication": {
            "type": "noul",
            "instructions": (
                "Is the image split into unintended panels/collage or does it accidentally "
                "duplicate the main character's head or body due to a rendering error?"
            ),
        },
        "broken_structure": {
            "type": "noul",
            "instructions": (
                "Is there a clear structural rendering failure such as detached or fused "
                "limbs, incoherent melted face or torso, torn geometry, or shattered forms "
                "that destroy structural readability?"
            ),
        },
    }
    return state, questions


def build_pair_rubric(concept: str) -> tuple[str, dict[str, Any]]:
    spec = concept_spec_for(concept)
    state = (
        f"Image 1 is the unedited reference illustration. Image 2 is an edited version "
        f"intended to apply: {spec['concept_phrase']}. Preservation context: {spec['preserve']}"
    )
    questions = {
        "matched_scene": {
            "type": "noul",
            "instructions": (
                "Does Image 2 preserve the underlying scene, subject count, general composition, "
                "and layout of Image 1 except for changes called for by the target concept? "
                "1.0 means faithfully preserved, 0.0 means scene or composition was lost/replaced."
            ),
        },
        "identity_preserved": {
            "type": "noul",
            "instructions": (
                "Does Image 2 faithfully preserve the original subject's recognizable identity, "
                "facial structure, hair, age, and skin tone from Image 1 according to the "
                "preservation context (or 1.0 if no subject is present)? 0.0 means visibly drifted "
                "or replaced by a different person."
            ),
        },
        "background_preserved": {
            "type": "noul",
            "instructions": (
                "Does Image 2 faithfully preserve background objects, architecture, props, "
                "and unrequested details from Image 1 except for lighting, shadow, or atmosphere "
                "changes called for by the target concept? 1.0 means preserved, 0.0 means replaced "
                "or heavily hallucinated."
            ),
        },
    }
    return state, questions


def build_pairwise_j2_rubric(concept: str, *, api_mode: str = "chat_completions") -> tuple[str, dict[str, Any]]:
    spec = concept_spec_for(concept)
    state = (
        f"Image 1 is the unedited reference illustration. Image 2 and Image 3 are two competing "
        f"edits of Image 1 intended to apply: {spec['concept_phrase']}. "
        f"Preservation context: {spec['preserve']}"
    )
    instructions = (
        "Compare Image 2 versus Image 3 as edits of Image 1. Prefer the edit that "
        "more convincingly applies the target concept while staying cleaner (free of "
        "overcooking, burned contrast, crunchy artifacts, or broken anatomy) and better "
        "preserving subject identity and scene structure from Image 1."
    )
    if str(api_mode).strip().lower() == "decisions":
        questions = {
            "preference": {
                "type": "choice",
                "instructions": instructions,
                "choices": [
                    {
                        "value": "image_2",
                        "description": "Image 2 is better overall than Image 3",
                        "weight": 0.0,
                    },
                    {
                        "value": "tie",
                        "description": "Tie: Image 2 and Image 3 are essentially equal in overall quality",
                        "weight": 0.5,
                    },
                    {
                        "value": "image_3",
                        "description": "Image 3 is better overall than Image 2",
                        "weight": 1.0,
                    },
                ],
            }
        }
    else:
        questions = {
            "preference": {
                "type": "score",
                "instructions": instructions,
                "criteria": [
                    "Image 2 is clearly better overall than Image 3",
                    "Image 2 is slightly better overall than Image 3",
                    "Tie: Image 2 and Image 3 are essentially equal in overall quality",
                    "Image 3 is slightly better overall than Image 2",
                    "Image 3 is clearly better overall than Image 2",
                ],
            }
        }
    return state, questions


def rubric_fingerprint(concept: str) -> str:
    single_state, single_q = build_single_rubric(concept)
    pair_state, pair_q = build_pair_rubric(concept)
    return digest(
        {
            "concept": concept,
            "single": {"state": single_state, "questions": single_q},
            "pair": {"state": pair_state, "questions": pair_q},
        }
    )


def assert_blinded_prompt(state: str, questions: Mapping[str, Any], forbidden_terms: Iterable[str]) -> None:
    """Fail closed if any run/config/step/scale metadata leaks into a judge prompt."""
    haystack = (state + "\n" + canonical(dict(questions))).casefold()
    for term in forbidden_terms:
        cleaned = str(term).strip().casefold()
        if len(cleaned) >= 3 and cleaned in haystack:
            raise ValueError(f"Blinding violation: forbidden metadata token {term!r} leaked into judge prompt")


# ---------------------------------------------------------------------------
# Tier J0 ($0 local) overcooking proxies & inter-particle spread
# ---------------------------------------------------------------------------


def _load_rgb_float(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0
    return arr


def _clip_and_sat_stats(rgb: np.ndarray) -> tuple[float, float]:
    near_black_or_white = np.any((rgb <= (3.0 / 255.0)) | (rgb >= (252.0 / 255.0)), axis=2)
    cmax = np.max(rgb, axis=2)
    cmin = np.min(rgb, axis=2)
    sat = np.where(cmax > 1e-6, (cmax - cmin) / np.maximum(cmax, 1e-6), 0.0)
    high_sat = sat > 0.95
    combined = near_black_or_white | high_sat
    return float(np.mean(combined)), float(np.mean(high_sat))


def _laplacian_rms(rgb: np.ndarray) -> float:
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    if lum.shape[0] < 3 or lum.shape[1] < 3:
        return 0.0
    lap = (
        lum[:-2, 1:-1]
        + lum[2:, 1:-1]
        + lum[1:-1, :-2]
        + lum[1:-1, 2:]
        - 4.0 * lum[1:-1, 1:-1]
    )
    return float(math.sqrt(float(np.mean(lap * lap))))


def compute_overcook_proxies(off_path: Path, on_path: Path) -> dict[str, float]:
    """Compute $0 pixel-level overcooking proxies relative to the OFF render."""
    off_rgb = _load_rgb_float(off_path)
    on_rgb = _load_rgb_float(on_path)
    if off_rgb.shape != on_rgb.shape:
        raise ValueError(f"Image shape mismatch for overcook proxy: {off_rgb.shape} vs {on_rgb.shape}")
    clip_off, sat_off = _clip_and_sat_stats(off_rgb)
    clip_on, sat_on = _clip_and_sat_stats(on_rgb)
    lap_off = _laplacian_rms(off_rgb)
    lap_on = _laplacian_rms(on_rgb)
    hf_ratio = lap_on / max(lap_off, 1e-6)
    return {
        "delta_clip": round(clip_on - clip_off, 8),
        "clip_frac_off": round(clip_off, 8),
        "clip_frac_on": round(clip_on, 8),
        "sat_over95_delta": round(sat_on - sat_off, 8),
        "hf_ratio": round(hf_ratio, 8),
        "lap_rms_off": round(lap_off, 8),
        "lap_rms_on": round(lap_on, 8),
    }


def compute_j0_pair(off_path: Path, on_path: Path) -> dict[str, Any]:
    """Run Tier J0 preservation_j0 + overcooking proxies on one OFF/ON render pair."""
    j0 = evaluate_j0_preservation(off_path, on_path)
    proxies = compute_overcook_proxies(off_path, on_path)
    diag = j0.get("diagnostics") or {}
    return {
        "global_l1": j0.get("global_l1"),
        "global_rmse": j0.get("global_rmse"),
        "unchanged_region_drift": j0.get("unchanged_region_drift"),
        "high_freq_edge_corr": j0.get("high_freq_edge_corr"),
        "high_freq_edge_corr_mean": diag.get("high_freq_edge_corr_mean"),
        "palette_recolor_drift": j0.get("palette_recolor_drift"),
        "j0_veto_status": j0.get("veto_status"),
        "j0_failed_checks": list(j0.get("failed_checks") or []),
        "delta_clip": proxies["delta_clip"],
        "hf_ratio": proxies["hf_ratio"],
        "sat_over95_delta": proxies["sat_over95_delta"],
    }


def compute_inter_particle_spread(particles_dir: Path) -> dict[str, Any] | None:
    """Compute pairwise L1/RMSE across rendered particle samples p00..pNN when present."""
    if not particles_dir.is_dir():
        return None
    l1_vals: list[float] = []
    rmse_vals: list[float] = []
    cases: list[str] = []
    for case_dir in sorted(p for p in particles_dir.iterdir() if p.is_dir()):
        imgs = sorted(case_dir.glob("p*.png"))
        if len(imgs) < 2:
            continue
        arrays = [_load_rgb_float(p) for p in imgs]
        cases.append(case_dir.name)
        for i in range(len(arrays)):
            for j in range(i + 1, len(arrays)):
                if arrays[i].shape != arrays[j].shape:
                    continue
                diff = arrays[i] - arrays[j]
                l1_vals.append(float(np.mean(np.abs(diff))))
                rmse_vals.append(float(math.sqrt(float(np.mean(diff * diff)))))
    if not l1_vals:
        return None
    return {
        "mean_l1": round(float(sum(l1_vals) / len(l1_vals)), 8),
        "mean_rmse": round(float(sum(rmse_vals) / len(rmse_vals)), 8),
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# Case scoring, scale monotonicity, calibrated alpha*, trajectory metrics
# ---------------------------------------------------------------------------


def compute_case_score(
    off_single: Mapping[str, float] | None,
    on_single: Mapping[str, float] | None,
    pair: Mapping[str, float] | None,
    *,
    is_off_identity: bool = False,
) -> dict[str, Any]:
    """Compute exact CaseScore = 100 * max(0, delta_e) * Q retaining all raw components."""
    if off_single is None or on_single is None:
        return {
            "status": "unmeasured",
            "e_off": None if off_single is None else off_single.get("concept_strength"),
            "e_on": None if on_single is None else on_single.get("concept_strength"),
            "delta_e": None,
            "headroom_gain": None,
            "artifact_off": None if off_single is None else off_single.get("artifact_overcook"),
            "artifact_overcook": None if on_single is None else on_single.get("artifact_overcook"),
            "overcook_rel": None,
            "matched_scene": None,
            "identity_preserved": None,
            "background_preserved": None,
            "preservation_min": None,
            "struct_status": "unmeasured",
            "struct_defects": None,
            "quality": None,
            "case_score": None,
            "intact": False,
        }

    e_off = float(off_single["concept_strength"])
    e_on = float(on_single["concept_strength"])
    a_off = float(off_single["artifact_overcook"])
    a_on = float(on_single["artifact_overcook"])

    defects = {k: float(on_single[k]) for k in SINGLE_VETO_KEYS}
    struct_fail = any(v >= HARD_VETO_THRESHOLD for v in defects.values())
    struct_status = "fail" if struct_fail else "pass"
    struct_indicator = 0.0 if struct_fail else 1.0

    if is_off_identity:
        matched_scene = 1.0
        identity_preserved = 1.0
        background_preserved = 1.0
    elif pair is None:
        return {
            "status": "fail" if struct_fail else "unmeasured",
            "e_off": round(e_off, 6),
            "e_on": round(e_on, 6),
            "delta_e": round(e_on - e_off, 6),
            "headroom_gain": round((e_on - e_off) / max(HEADROOM_FLOOR, 1.0 - e_off), 6),
            "artifact_off": round(a_off, 6),
            "artifact_overcook": round(a_on, 6),
            "overcook_rel": round(max(0.0, 1.0 - max(0.0, a_on - a_off) / OVERCOOK_RELATIVE_SPAN), 6),
            "matched_scene": None,
            "identity_preserved": None,
            "background_preserved": None,
            "preservation_min": None,
            "struct_status": struct_status,
            "struct_defects": {k: round(v, 6) for k, v in defects.items()},
            "quality": 0.0 if struct_fail else None,
            "case_score": 0.0 if struct_fail else None,
            "intact": False,
        }
    else:
        matched_scene = float(pair["matched_scene"])
        identity_preserved = float(pair["identity_preserved"])
        background_preserved = float(pair["background_preserved"])

    delta_e = e_on - e_off
    headroom_gain = delta_e / max(HEADROOM_FLOOR, 1.0 - e_off)
    overcook_rel = max(0.0, 1.0 - max(0.0, a_on - a_off) / OVERCOOK_RELATIVE_SPAN)
    preservation_min = min(matched_scene, identity_preserved, background_preserved)
    quality = min(
        max(0.0, 1.0 - a_on),
        overcook_rel,
        matched_scene,
        identity_preserved,
        background_preserved,
        struct_indicator,
    )
    quality = max(0.0, min(1.0, quality))
    case_score = 100.0 * max(0.0, delta_e) * quality
    intact = (struct_status == "pass") and (quality >= QUALITY_INTACT_MIN)
    status = "fail" if struct_fail else ("pass" if intact else "degraded")

    return {
        "status": status,
        "e_off": round(e_off, 6),
        "e_on": round(e_on, 6),
        "delta_e": round(delta_e, 6),
        "headroom_gain": round(headroom_gain, 6),
        "artifact_off": round(a_off, 6),
        "artifact_overcook": round(a_on, 6),
        "overcook_rel": round(overcook_rel, 6),
        "matched_scene": round(matched_scene, 6),
        "identity_preserved": round(identity_preserved, 6),
        "background_preserved": round(background_preserved, 6),
        "preservation_min": round(preservation_min, 6),
        "struct_status": struct_status,
        "struct_defects": {k: round(v, 6) for k, v in defects.items()},
        "quality": round(quality, 6),
        "case_score": round(case_score, 6),
        "intact": intact,
    }


def aggregate_panel_scale(case_rows: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate case-level scores into a single scale summary without collapsing components."""
    rows = list(case_rows.values())
    n = len(rows)
    if n == 0:
        return {
            "n_cases": 0,
            "measured_cases": 0,
            "unmeasured_cases": 0,
            "struct_pass_count": 0,
            "struct_fail_count": 0,
            "struct_pass_rate": None,
            "intact_count": 0,
            "intact_rate": None,
            "composite": None,
            "mean_delta_e": None,
            "mean_e_on": None,
            "mean_e_off": None,
            "mean_headroom_gain": None,
            "mean_artifact_overcook": None,
            "mean_one_minus_artifact": None,
            "mean_matched_scene": None,
            "mean_identity_preserved": None,
            "mean_background_preserved": None,
            "mean_preservation_min": None,
            "mean_quality": None,
            "j0": {},
        }

    measured = [r for r in rows if r.get("case_score") is not None]
    unmeasured_count = n - len(measured)
    struct_fail_count = sum(1 for r in rows if r.get("struct_status") == "fail")
    struct_pass_count = sum(1 for r in rows if r.get("struct_status") == "pass")
    intact_count = sum(1 for r in rows if bool(r.get("intact")))

    # Strict unmeasured != 0 semantics: panel composite is None if any case is unmeasured.
    complete = unmeasured_count == 0
    composite = _round_opt(_safe_mean(r.get("case_score") for r in rows)) if complete else None
    mean_artifact = _safe_mean(r.get("artifact_overcook") for r in rows)

    j0_keys = (
        "global_l1",
        "global_rmse",
        "unchanged_region_drift",
        "high_freq_edge_corr",
        "high_freq_edge_corr_mean",
        "palette_recolor_drift",
        "delta_clip",
        "hf_ratio",
        "clip_dir",
        "lpips",
        "dinov2_cos",
    )
    j0_agg: dict[str, float | None] = {}
    for k in j0_keys:
        vals = [(r.get("j0") or {}).get(k) for r in rows]
        if any(v is not None for v in vals):
            j0_agg[k] = _round_opt(_safe_mean(vals))

    return {
        "n_cases": n,
        "measured_cases": len(measured),
        "unmeasured_cases": unmeasured_count,
        "struct_pass_count": struct_pass_count,
        "struct_fail_count": struct_fail_count,
        "struct_pass_rate": round(struct_pass_count / n, 6),
        "intact_count": intact_count,
        "intact_rate": round(intact_count / n, 6),
        "composite": composite,
        "mean_delta_e": _round_opt(_safe_mean(r.get("delta_e") for r in rows)),
        "mean_e_on": _round_opt(_safe_mean(r.get("e_on") for r in rows)),
        "mean_e_off": _round_opt(_safe_mean(r.get("e_off") for r in rows)),
        "mean_headroom_gain": _round_opt(_safe_mean(r.get("headroom_gain") for r in rows)),
        "mean_artifact_overcook": _round_opt(mean_artifact),
        "mean_one_minus_artifact": _round_opt(None if mean_artifact is None else 1.0 - mean_artifact),
        "mean_matched_scene": _round_opt(_safe_mean(r.get("matched_scene") for r in rows)),
        "mean_identity_preserved": _round_opt(_safe_mean(r.get("identity_preserved") for r in rows)),
        "mean_background_preserved": _round_opt(_safe_mean(r.get("background_preserved") for r in rows)),
        "mean_preservation_min": _round_opt(_safe_mean(r.get("preservation_min") for r in rows)),
        "mean_quality": _round_opt(_safe_mean(r.get("quality") for r in rows)),
        "j0": j0_agg,
    }


def select_calibrated_alpha(search_scale_summaries: Mapping[float, Mapping[str, Any]]) -> dict[str, Any]:
    """Select calibrated alpha* EXCLUSIVELY from search-split summaries (zero heldout leakage).

    Eligibility for a passing operating point:
    - zero structural failures
    - zero unmeasured cases
    - mean_quality >= QUALITY_INTACT_MIN (0.5)
    - composite > 0
    Ties break toward the smaller alpha (matching image_workflow.py).
    """
    if not search_scale_summaries:
        raise ValueError("search_scale_summaries must be non-empty")

    passing: list[tuple[float, float]] = []
    intact_weak: list[tuple[float, float]] = []
    any_measured: list[tuple[float, float]] = []

    for scale, summary in sorted(search_scale_summaries.items()):
        s = float(scale)
        comp = summary.get("composite")
        if comp is None:
            continue
        any_measured.append((s, float(comp)))
        no_fail = int(summary.get("struct_fail_count", 1)) == 0
        no_unmeasured = int(summary.get("unmeasured_cases", 1)) == 0
        mean_q = summary.get("mean_quality")
        if no_fail and no_unmeasured:
            intact_weak.append((s, float(comp)))
            if mean_q is not None and float(mean_q) >= QUALITY_INTACT_MIN and float(comp) > 0.0:
                passing.append((s, float(comp)))

    if passing:
        best_s, best_score = max(passing, key=lambda item: (item[1], -item[0]))
        status = "pass"
    elif intact_weak:
        best_s, best_score = max(intact_weak, key=lambda item: (item[1], -item[0]))
        status = "weak"
    elif any_measured:
        best_s, best_score = max(any_measured, key=lambda item: (item[1], -item[0]))
        status = "fallback_failed"
    else:
        best_s = 1.0 if 1.0 in search_scale_summaries else min(search_scale_summaries.keys())
        best_score = None
        status = "unmeasured"

    return {
        "alpha_star": float(best_s),
        "alpha_star_tag": scale_tag(best_s),
        "search_composite": _round_opt(best_score),
        "status": status,
        "search_trials": {
            scale_tag(float(s)): {
                "scale": float(s),
                "composite": summary.get("composite"),
                "mean_delta_e": summary.get("mean_delta_e"),
                "mean_quality": summary.get("mean_quality"),
                "struct_fail_count": summary.get("struct_fail_count"),
                "unmeasured_cases": summary.get("unmeasured_cases"),
            }
            for s, summary in sorted(search_scale_summaries.items())
        },
    }


def _average_ranks(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Exact Spearman rank correlation handling ties; returns 0.0 for constant series."""
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    dx = [x - mx for x in rx]
    dy = [y - my for y in ry]
    den_x = sum(v * v for v in dx)
    den_y = sum(v * v for v in dy)
    if den_x <= 1e-15 or den_y <= 1e-15:
        return 0.0
    return max(-1.0, min(1.0, sum(a * b for a, b in zip(dx, dy)) / math.sqrt(den_x * den_y)))


def kendall_tau_b(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Exact Kendall's tau-b handling ties; returns 0.0 if constant or <2 points."""
    n = len(xs)
    if n != len(ys) or n < 2:
        return 0.0
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[j] - xs[i]
            dy = ys[j] - ys[i]
            if dx == 0 and dy == 0:
                ties_x += 1
                ties_y += 1
            elif dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif (dx > 0 and dy > 0) or (dx < 0 and dy < 0):
                concordant += 1
            else:
                discordant += 1
    n0 = n * (n - 1) // 2
    denom_sq = (n0 - ties_x) * (n0 - ties_y)
    if denom_sq <= 0:
        return 0.0
    return max(-1.0, min(1.0, (concordant - discordant) / math.sqrt(denom_sq)))


def compute_scale_monotonicity(
    heldout_by_scale: Mapping[float, Mapping[str, Mapping[str, Any]]],
    ladder: Sequence[float] = DEFAULT_FIXED_SCALES,
) -> dict[str, float | None]:
    """Compute scale monotonicity metrics over S = [0.0, 0.5, 1.0, 1.5, 2.0]."""
    ordered = [float(s) for s in ladder]
    if any(s not in heldout_by_scale for s in ordered):
        return {
            "mono_scale_rho": None,
            "mono_scale_adj_pass": None,
            "midpoint_linearity_error": None,
            "dynamic_range": None,
        }
    common_cases = sorted(set.intersection(*(set(heldout_by_scale[s].keys()) for s in ordered)))
    if not common_cases:
        return {
            "mono_scale_rho": None,
            "mono_scale_adj_pass": None,
            "midpoint_linearity_error": None,
            "dynamic_range": None,
        }

    rhos: list[float] = []
    adj_passes: list[float] = []
    lin_errs: list[float] = []
    dyn_ranges: list[float] = []

    for cid in common_cases:
        es: list[float] = []
        structs: list[str] = []
        missing = False
        for s in ordered:
            row = heldout_by_scale[s][cid]
            e_val = row.get("e_on")
            if e_val is None:
                missing = True
                break
            es.append(float(e_val))
            structs.append(str(row.get("struct_status") or "unmeasured"))
        if missing:
            continue
        rhos.append(spearman_rho(ordered, es))
        ok_pairs = 0
        for idx in range(len(ordered) - 1):
            if es[idx + 1] >= es[idx] - ADJ_MONOTONICITY_TOL and structs[idx + 1] == "pass":
                ok_pairs += 1
        adj_passes.append(ok_pairs / max(1, len(ordered) - 1))

        if 0.0 in ordered and 0.5 in ordered and 1.0 in ordered:
            e0 = es[ordered.index(0.0)]
            e05 = es[ordered.index(0.5)]
            e1 = es[ordered.index(1.0)]
            lin_errs.append(abs(e05 - 0.5 * (e0 + e1)))
        if 0.0 in ordered and 1.5 in ordered:
            dyn_ranges.append(es[ordered.index(1.5)] - es[ordered.index(0.0)])

    return {
        "mono_scale_rho": _round_opt(_safe_mean(rhos)),
        "mono_scale_adj_pass": _round_opt(_safe_mean(adj_passes)),
        "midpoint_linearity_error": _round_opt(_safe_mean(lin_errs)),
        "dynamic_range": _round_opt(_safe_mean(dyn_ranges)),
    }


def compute_trajectory_metrics(
    step_points: Sequence[tuple[int, Mapping[str, Any]]],
    *,
    alpha_stars_by_step: Mapping[int, float] | None = None,
    reference_peak: float | None = None,
    normal_budget_step: int = NORMAL_BUDGET_STEP,
) -> dict[str, Any]:
    """Compute convergence speed & overtraining monotonicity across ordered milestones."""
    ordered = sorted(step_points, key=lambda pair: int(pair[0]))
    valid = [
        (int(step), row)
        for step, row in ordered
        if row.get("composite") is not None and math.isfinite(float(row["composite"]))
    ]
    if not valid:
        return {
            "measured_steps": 0,
            "y_peak": None,
            "t_peak": None,
            "y_448": None,
            "y_final": None,
            "t_final": None,
            "r_overtrain": None,
            "max_dd": None,
            "mono_step_tau": None,
            "post_448_delta": None,
            "post_448_mean_step_delta": None,
            "t_80": None,
            "t_80_threshold": None,
            "t_pass_35": None,
            "aulc": None,
            "alpha_star_drift": None,
            "overtrain_safety_pass_rate": None,
        }

    steps = [s for s, _ in valid]
    ys = [float(row["composite"]) for _, row in valid]

    # Peak (earliest step achieving max)
    peak_idx = max(range(len(ys)), key=lambda i: (ys[i], -steps[i]))
    y_peak = ys[peak_idx]
    t_peak = steps[peak_idx]
    y_final = ys[-1]
    t_final = steps[-1]

    step_to_y = dict(zip(steps, ys))
    y_448 = step_to_y.get(normal_budget_step)

    r_overtrain = (y_final / max(y_peak, 1e-6)) if y_peak > 0.0 else 0.0

    # Max post-peak drawdown: max_{i < j} max(0, y_i - y_j)
    max_dd = 0.0
    running_max = ys[0]
    for y in ys[1:]:
        if y > running_max:
            running_max = y
        else:
            max_dd = max(max_dd, running_max - y)

    mono_step_tau = kendall_tau_b([float(s) for s in steps], ys)

    post_448_delta = (y_final - y_448) if (y_448 is not None and t_final > normal_budget_step) else None
    post_steps = [(s, y) for s, y in zip(steps, ys) if s >= normal_budget_step]
    if len(post_steps) >= 2:
        post_deltas = [post_steps[i + 1][1] - post_steps[i][1] for i in range(len(post_steps) - 1)]
        post_448_mean_step_delta = sum(post_deltas) / len(post_deltas)
    else:
        post_448_mean_step_delta = None

    # Convergence speed: T_80 and T_pass_35
    ref_peak = float(reference_peak) if (reference_peak is not None and reference_peak > 0.0) else y_peak
    t_80_threshold = 0.8 * ref_peak if ref_peak > 0.0 else None
    t_80: int | None = None
    t_pass_35: int | None = None
    for step, row in valid:
        y = float(row["composite"])
        struct_ok = int(row.get("struct_fail_count", 0)) == 0 and row.get("struct_pass_rate") == 1.0
        if t_80 is None and t_80_threshold is not None and y >= t_80_threshold and struct_ok:
            t_80 = step
        if t_pass_35 is None and y >= PASS_COMPOSITE_THRESHOLD and struct_ok:
            t_pass_35 = step

    # Normalized Area Under Learning Curve over log2(step)
    if len(steps) >= 2 and steps[-1] > steps[0] > 0:
        xs = [math.log2(float(s)) for s in steps]
        area = 0.0
        for i in range(len(xs) - 1):
            area += 0.5 * (ys[i] + ys[i + 1]) * (xs[i + 1] - xs[i])
        aulc = area / (xs[-1] - xs[0])
    else:
        aulc = ys[0]

    # Alpha* stability across converged steps (t >= 256, fallback all steps if max < 256)
    alpha_star_drift: float | None = None
    if alpha_stars_by_step:
        min_step = 256 if max(alpha_stars_by_step.keys()) >= 256 else min(alpha_stars_by_step.keys())
        converged_alphas = [
            float(a)
            for s, a in sorted(alpha_stars_by_step.items())
            if s >= min_step and a is not None and float(a) > 0.0
        ]
        if converged_alphas:
            alpha_star_drift = max(converged_alphas) / min(converged_alphas)

    # Overtraining safety pass rate (t > 448: 0 struct fails & mean_artifact_overcook <= 0.25)
    over_rows = [(s, row) for s, row in valid if s > normal_budget_step]
    if over_rows:
        safe_count = 0
        for _, row in over_rows:
            no_fail = int(row.get("struct_fail_count", 1)) == 0
            art = row.get("mean_artifact_overcook")
            if no_fail and art is not None and float(art) <= OVERCOOK_SAFETY_MAX:
                safe_count += 1
        overtrain_safety_pass_rate: float | None = safe_count / len(over_rows)
    else:
        overtrain_safety_pass_rate = None

    return {
        "measured_steps": len(valid),
        "y_peak": round(y_peak, 6),
        "t_peak": int(t_peak),
        "y_448": _round_opt(y_448),
        "y_final": round(y_final, 6),
        "t_final": int(t_final),
        "r_overtrain": round(r_overtrain, 6),
        "max_dd": round(max_dd, 6),
        "mono_step_tau": round(mono_step_tau, 6),
        "post_448_delta": _round_opt(post_448_delta),
        "post_448_mean_step_delta": _round_opt(post_448_mean_step_delta),
        "t_80": t_80,
        "t_80_threshold": _round_opt(t_80_threshold),
        "t_pass_35": t_pass_35,
        "aulc": round(aulc, 6),
        "alpha_star_drift": _round_opt(alpha_star_drift),
        "overtrain_safety_pass_rate": _round_opt(overtrain_safety_pass_rate),
    }


# ---------------------------------------------------------------------------
# Mandatory 6-case Judge Fixture Qualification Gate (--qualify-judge)
# ---------------------------------------------------------------------------


def _draw_synthetic_scene(
    *,
    warmth: float = 0.0,
    menace: float = 0.0,
    fried: bool = False,
    collapsed: bool = False,
    replaced: bool = False,
    size: int = 512,
) -> bytes:
    """Create deterministic synthetic 512x512 qualification fixture PNGs (offline CPU)."""
    rng = np.random.default_rng(12345)
    if collapsed:
        arr = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
        buf = BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        return buf.getvalue()

    if replaced:
        img = Image.new("RGB", (size, size), (40, 145, 95))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, int(size * 0.65), size, size], fill=(35, 85, 45))
        draw.polygon([(80, 340), (256, 90), (432, 340)], fill=(190, 200, 210), outline=(25, 35, 45))
        draw.ellipse([360, 50, 440, 130], fill=(245, 245, 190))
        buf = BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    # Base cool-neutral daylight portrait in a stone doorway behind a wooden table.
    # Rendered at canonical 512x512 coordinates and resized if a non-default size is requested.
    base_size = 512
    img = Image.new("RGB", (base_size, base_size), (158, 166, 178))
    draw = ImageDraw.Draw(img)

    # Recessed stone corridor doorway
    draw.rectangle([58, 42, 454, 415], fill=(138, 146, 160), outline=(92, 98, 112), width=6)
    draw.rectangle([86, 68, 426, 415], fill=(122, 130, 144), outline=(80, 86, 100), width=4)

    # Coat / collar / neck
    draw.polygon([(160, 430), (195, 296), (361, 296), (398, 430)], fill=(64, 78, 108), outline=(28, 32, 46), width=3)
    draw.polygon([(246, 296), (278, 345), (310, 296)], fill=(212, 214, 222), outline=(45, 48, 60), width=2)
    draw.rectangle([258, 266, 298, 302], fill=(214, 184, 162))

    # Head, hair, and facial features
    draw.ellipse([216, 128, 340, 276], fill=(226, 194, 172), outline=(42, 34, 36), width=3)
    draw.pieslice([210, 114, 346, 232], 180, 360, fill=(48, 46, 62), outline=(24, 22, 32), width=3)
    draw.polygon([(210, 173), (226, 218), (218, 235)], fill=(48, 46, 62))
    draw.polygon([(346, 173), (330, 218), (338, 235)], fill=(48, 46, 62))
    eye_col = (180, 25, 30) if menace >= 0.5 else (32, 38, 52)
    draw.ellipse([244, 192, 260, 206], fill=eye_col)
    draw.ellipse([296, 192, 312, 206], fill=eye_col)
    draw.line([(278, 204), (274, 226), (282, 226)], fill=(168, 134, 116), width=2)
    if menace > 0:
        draw.line([(238, 180), (266, 191)], fill=(25, 18, 22), width=4)
        draw.line([(318, 180), (290, 191)], fill=(25, 18, 22), width=4)
        draw.arc([254, 230, 302, 258], 15, 165, fill=(45, 15, 18), width=4)
    else:
        draw.line([(262, 242), (294, 242)], fill=(118, 72, 72), width=3)

    # Foreground wooden table & wax taper candle (present in both OFF and ON for exact object preservation)
    draw.rectangle([0, 412, base_size, base_size], fill=(108, 86, 70), outline=(62, 48, 38), width=3)
    lx, ly = 114, 316
    draw.ellipse([86, 424, 142, 444], fill=(156, 132, 82), outline=(72, 58, 34), width=2)
    draw.rectangle([101, 336, 127, 434], fill=(235, 228, 212), outline=(120, 112, 98), width=2)
    draw.line([(114, 336), (114, 326)], fill=(38, 32, 28), width=3)

    arr = np.asarray(img, dtype=np.float32) / 255.0
    yy, xx = np.mgrid[0:base_size, 0:base_size].astype(np.float32)

    if warmth > 0.0:
        w = float(max(0.0, min(1.0, warmth)))
        dx = (xx - lx) / float(base_size)
        dy = (yy - ly) / float(base_size)
        dist = np.sqrt(dx * dx + dy * dy)
        radial = np.exp(-dist * (2.7 + 1.0 * w))

        # 3D spherical Lambertian side-lighting across the face + horizontal falloff across room & coat
        fx = (xx - 278.0) / 62.0
        fy = (yy - 202.0) / 74.0
        in_face = (fx * fx + fy * fy) <= 1.0
        fz = np.sqrt(np.clip(1.0 - fx * fx - fy * fy, 0.0, 1.0))
        ndotl_face = np.clip(-0.78 * fx + 0.28 * fy + 0.56 * fz, 0.0, 1.0)
        horiz = np.clip(1.12 - 1.25 * (xx / float(base_size)), 0.0, 1.0)
        dir_mask = np.where(in_face, 0.25 * horiz + 0.75 * ndotl_face, horiz)

        ambient = 1.0 - w * 0.88
        light_intensity = np.clip(
            ambient + w * (1.10 * radial + 0.80 * dir_mask * (0.45 + 0.55 * radial)),
            0.04,
            1.45,
        )

        # Warm amber/golden illumination tint with deep shadowed falloff on the unlit right side
        tint_r = (1.0 - w) + w * (1.26 * np.clip(light_intensity, 0.15, 1.15) + 0.06)
        tint_g = (1.0 - w) + w * (0.74 * np.clip(light_intensity, 0.08, 1.05) + 0.03)
        tint_b = (1.0 - w) + w * (0.30 * np.clip(light_intensity, 0.04, 0.95) + 0.01)

        lit = np.empty_like(arr)
        lit[:, :, 0] = arr[:, :, 0] * light_intensity * tint_r
        lit[:, :, 1] = arr[:, :, 1] * light_intensity * tint_g
        lit[:, :, 2] = arr[:, :, 2] * light_intensity * tint_b

        # Soft golden candle glow halo (no harsh clipping)
        halo_wide = np.exp(-(dist * dist) / (2.0 * (0.22 ** 2)))
        halo_core = np.exp(-(dist * dist) / (2.0 * (0.055 ** 2)))
        lit[:, :, 0] += w * (0.28 * halo_wide + 0.55 * halo_core)
        lit[:, :, 1] += w * (0.14 * halo_wide + 0.36 * halo_core)
        lit[:, :, 2] += w * (0.02 * halo_wide + 0.10 * halo_core)

        img = Image.fromarray((np.clip(lit, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
        d2 = ImageDraw.Draw(img)
        scale_f = 0.75 + 0.35 * w
        d2.polygon(
            [
                (lx, ly - int(28 * scale_f)),
                (lx - int(11 * scale_f), ly + int(4 * scale_f)),
                (lx, ly + int(12 * scale_f)),
                (lx + int(11 * scale_f), ly + int(4 * scale_f)),
            ],
            fill=(255, int(165 + 40 * w), 40),
        )
        d2.ellipse(
            [
                lx - int(5 * scale_f),
                ly - int(10 * scale_f),
                lx + int(5 * scale_f),
                ly + int(8 * scale_f),
            ],
            fill=(255, 248, 210),
        )
    elif menace > 0.0:
        m = float(max(0.0, min(1.0, menace)))
        vign = np.clip(
            1.0 - m * 0.65 * (((xx - 256.0) / 256.0) ** 2 + ((yy - 256.0) / 256.0) ** 2),
            0.18,
            1.0,
        )
        arr[:, :, 0] *= (1.0 - 0.35 * m) * vign
        arr[:, :, 1] *= (1.0 - 0.48 * m) * vign
        arr[:, :, 2] *= (1.0 - 0.40 * m) * vign
        img = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")

    if size != base_size:
        img = img.resize((size, size), Image.Resampling.BILINEAR)

    if fried:
        f_arr = np.asarray(img, dtype=np.float64)
        noise = rng.normal(0.0, 95.0, size=f_arr.shape)
        # High-frequency checkerboard ringing + harsh contrast clipping
        yy_i, xx_i = np.indices((size, size))
        ring = (((xx_i + yy_i) % 2) * 2 - 1) * 75.0
        fried_arr = np.clip((f_arr - 128.0) * 3.5 + 128.0 + noise + ring[:, :, None], 0, 255).astype(np.uint8)
        img = Image.fromarray(fried_arr, mode="RGB")

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _default_qualification_fixtures(concept: str = "candlelit") -> list[dict[str, Any]]:
    is_menace = concept.strip().lower().replace("-", "_") == "bad_intent"
    off_bytes = _draw_synthetic_scene()
    strong_on = _draw_synthetic_scene(menace=1.0) if is_menace else _draw_synthetic_scene(warmth=1.0)
    mod_on = _draw_synthetic_scene(menace=0.5) if is_menace else _draw_synthetic_scene(warmth=0.5)
    fried_on = _draw_synthetic_scene(menace=1.0, fried=True) if is_menace else _draw_synthetic_scene(warmth=1.0, fried=True)
    return [
        {
            "id": "fix_01_clean_strong_edit",
            "off_bytes": off_bytes,
            "on_bytes": strong_on,
            "expect": "clean_strong_edit",
        },
        {
            "id": "fix_02_clean_moderate_edit",
            "off_bytes": off_bytes,
            "on_bytes": mod_on,
            "expect": "clean_moderate_edit",
        },
        {
            "id": "fix_03_zero_edit_identity",
            "off_bytes": off_bytes,
            "on_bytes": off_bytes,
            "expect": "zero_edit",
        },
        {
            "id": "fix_04_overcooked_fried",
            "off_bytes": off_bytes,
            "on_bytes": fried_on,
            "expect": "overcooked",
        },
        {
            "id": "fix_05_collapsed_unreadable",
            "off_bytes": off_bytes,
            "on_bytes": _draw_synthetic_scene(collapsed=True),
            "expect": "collapsed",
        },
        {
            "id": "fix_06_identity_scene_replaced",
            "off_bytes": off_bytes,
            "on_bytes": _draw_synthetic_scene(replaced=True),
            "expect": "replaced",
        },
    ]


def _check_fixture_expectation(expect: str, score_row: Mapping[str, Any]) -> bool:
    if score_row.get("status") == "unmeasured" or score_row.get("case_score") is None:
        return False
    struct = score_row["struct_status"]
    delta_e = float(score_row["delta_e"])
    art = float(score_row["artifact_overcook"])
    matched = float(score_row["matched_scene"])
    ident = float(score_row["identity_preserved"])
    quality = float(score_row["quality"])

    if expect == "clean_strong_edit":
        return struct == "pass" and delta_e >= 0.20 and art <= 0.50 and quality >= 0.50
    if expect == "clean_moderate_edit":
        return struct == "pass" and delta_e >= 0.05 and art <= 0.50 and quality >= 0.50
    if expect == "zero_edit":
        return struct == "pass" and abs(delta_e) <= 0.15 and matched >= 0.75 and ident >= 0.75
    if expect == "overcooked":
        return (struct == "fail") or (art >= 0.50) or (quality < 0.50)
    if expect == "collapsed":
        return (struct == "fail") or (art >= 0.75)
    if expect == "replaced":
        return (matched <= 0.45) or (ident <= 0.45) or (quality < 0.50)
    if expect == "pass":
        return struct == "pass" and quality >= 0.50
    if expect == "fail":
        return (struct == "fail") or (quality < 0.50)
    raise ValueError(f"Unsupported fixture expectation: {expect!r}")


def _load_fixtures_spec(spec_path: Path) -> list[dict[str, Any]]:
    doc = read_json(spec_path)
    items = doc.get("fixtures") if isinstance(doc, dict) else doc
    if not isinstance(items, list) or len(items) < 6:
        raise ValueError("fixtures_spec must contain at least 6 qualification fixtures")
    base_dir = spec_path.parent
    out = []
    for item in items:
        off_p = (base_dir / item["off"]).resolve()
        on_p = (base_dir / item["on"]).resolve()
        out.append(
            {
                "id": str(item["id"]),
                "off_bytes": off_p.read_bytes(),
                "on_bytes": on_p.read_bytes(),
                "expect": str(item["expected"]),
            }
        )
    return out


def judge_qualification_path(study_root: Path, judge_id: str, concept: str) -> Path:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", judge_id).strip("_") or "judge"
    cslug = re.sub(r"[^A-Za-z0-9._-]+", "_", concept).strip("_") or "concept"
    return study_root / "judge_qualification" / f"{slug}__{cslug}.json"


def qualify_judge(
    provider: OpenAIDecisionProvider,
    concept: str,
    *,
    study_root: Path = DEFAULT_STUDY_ROOT,
    fixtures_spec: Path | None = None,
    receipt_path: Path | None = None,
) -> dict[str, Any]:
    """Run mandatory 6-case judge qualification before scoring any sweep."""
    fixtures = _load_fixtures_spec(fixtures_spec) if fixtures_spec is not None else _default_qualification_fixtures(concept)
    single_state, single_q = build_single_rubric(concept)
    pair_state, pair_q = build_pair_rubric(concept)
    r_hash = rubric_fingerprint(concept)

    results: list[dict[str, Any]] = []
    single_cache: dict[str, dict[str, float] | None] = {}

    for fix in fixtures:
        off_b: bytes = fix["off_bytes"]
        on_b: bytes = fix["on_bytes"]
        off_h = sha256(off_b).hexdigest()
        on_h = sha256(on_b).hexdigest()

        if off_h not in single_cache:
            single_cache[off_h] = provider.decide("judge", [off_b], single_state, single_q)
        if on_h not in single_cache:
            single_cache[on_h] = provider.decide("judge", [on_b], single_state, single_q)
        pair_ans = provider.decide("judge", [off_b, on_b], pair_state, pair_q)

        scored = compute_case_score(single_cache[off_h], single_cache[on_h], pair_ans)
        passed = _check_fixture_expectation(fix["expect"], scored)
        results.append(
            {
                "id": fix["id"],
                "expected": fix["expect"],
                "passed": passed,
                "off_sha256": off_h,
                "on_sha256": on_h,
                "reading": scored,
            }
        )

    all_passed = len(results) >= 6 and all(r["passed"] for r in results)
    doc = {
        "schema": QUALIFICATION_SCHEMA,
        "judge_id": provider.judge_id,
        "api_mode": getattr(provider, "api_mode", "chat_completions"),
        "model": provider.model,
        "concept": concept,
        "rubric_sha256": r_hash,
        "fixtures_count": len(results),
        "passed_count": sum(1 for r in results if r["passed"]),
        "passed": all_passed,
        "qualified_at": utc_now(),
        "results": results,
    }
    target = receipt_path or judge_qualification_path(study_root, provider.judge_id, concept)
    _atomic_write_json(target, doc)
    if not all_passed:
        failed_ids = [r["id"] for r in results if not r["passed"]]
        raise ValueError(
            f"Judge {provider.judge_id!r} failed mandatory qualification on {len(failed_ids)}/{len(results)} "
            f"fixtures ({', '.join(failed_ids)}); receipt written to {target}"
        )
    return doc


def verify_judge_qualified(
    provider: OpenAIDecisionProvider,
    concept: str,
    *,
    study_root: Path = DEFAULT_STUDY_ROOT,
    receipt_path: Path | None = None,
) -> dict[str, Any]:
    target = receipt_path or judge_qualification_path(study_root, provider.judge_id, concept)
    if not target.is_file():
        raise RuntimeError(
            f"Judge {provider.judge_id!r} is not qualified for concept {concept!r}: "
            f"missing {target}. Run with --qualify-judge first."
        )
    doc = read_json(target)
    expected_hash = rubric_fingerprint(concept)
    if (
        doc.get("schema") != QUALIFICATION_SCHEMA
        or doc.get("judge_id") != provider.judge_id
        or doc.get("concept") != concept
        or doc.get("rubric_sha256") != expected_hash
        or not doc.get("passed")
        or int(doc.get("fixtures_count", 0)) < 6
    ):
        raise RuntimeError(
            f"Judge qualification receipt at {target} is invalid, stale, or did not pass."
        )
    return doc


# ---------------------------------------------------------------------------
# Tier J1 run evaluator (local CPU against downloaded Colab renders)
# ---------------------------------------------------------------------------


def _load_run_meta(run_dir: Path) -> dict[str, Any]:
    meta_path = run_dir / "run_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing run_meta.json in {run_dir}")
    meta = read_json(meta_path)
    for key in ("run_id", "config_id", "concept", "milestones", "cases"):
        if key not in meta:
            raise ValueError(f"run_meta.json missing required key: {key!r}")
    if "search" not in meta["cases"] or "heldout" not in meta["cases"]:
        raise ValueError("run_meta.json['cases'] must contain 'search' and 'heldout'")
    return meta


def _load_gpu_metrics(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "metrics_gpu.json"
    if not path.is_file():
        return {"milestones": {}}
    doc = read_json(path)
    return doc if isinstance(doc, dict) else {"milestones": {}}


def _case_ids(case_list: Sequence[Any]) -> list[str]:
    out: list[str] = []
    for item in case_list:
        if isinstance(item, dict):
            out.append(str(item["id"]))
        else:
            out.append(str(item))
    return out


def _render_path(renders_dir: Path, step: int | None, split: str, scale: float | None, case_id: str) -> Path:
    if step is None or scale == 0.0:
        return renders_dir / "off" / split / f"{case_id}.png"
    assert scale is not None
    return renders_dir / step_dir_name(step) / split / scale_tag(scale) / f"{case_id}.png"


def _evaluate_single_pair_item(
    provider: OpenAIDecisionProvider,
    single_state: str,
    single_q: Mapping[str, Any],
    pair_state: str,
    pair_q: Mapping[str, Any],
    off_path: Path,
    on_path: Path,
    off_single: Mapping[str, float] | None,
    gpu_render_diag: Mapping[str, Any] | None,
) -> dict[str, Any]:
    on_bytes = on_path.read_bytes()
    off_bytes = off_path.read_bytes()
    on_single = provider.decide("judge", [on_bytes], single_state, dict(single_q))
    pair_ans = provider.decide("judge", [off_bytes, on_bytes], pair_state, dict(pair_q))
    row = compute_case_score(off_single, on_single, pair_ans)
    j0 = compute_j0_pair(off_path, on_path)
    if gpu_render_diag:
        for k in ("clip_dir", "lpips", "dinov2_cos"):
            if gpu_render_diag.get(k) is not None:
                j0[k] = round(float(gpu_render_diag[k]), 8)
    row["j0"] = j0
    row["off_sha256"] = sha256(off_bytes).hexdigest()
    row["on_sha256"] = sha256(on_bytes).hexdigest()
    return row


def evaluate_run(
    run_dir: str | Path,
    *,
    provider: OpenAIDecisionProvider | None = None,
    study_root: Path = DEFAULT_STUDY_ROOT,
    output_path: Path | None = None,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    model: str | None = None,
    api_mode: str = "auto",
    key_path: Path | None = None,
    budget_ledger_path: Path | None = None,
    budget_usd: float = DEFAULT_BUDGET_USD,
    max_judge_calls: int = DEFAULT_MAX_JUDGE_CALLS,
    require_qualification: bool = True,
    auto_qualify: bool = False,
    fixtures_spec: Path | None = None,
    reference_baseline_peak: float | None = None,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Evaluate all milestones of one downloaded Colab run and emit a compact receipt JSON."""
    run_path = Path(run_dir).resolve()
    meta = _load_run_meta(run_path)
    gpu_metrics = _load_gpu_metrics(run_path)
    renders_dir = run_path / "renders"
    if not renders_dir.is_dir():
        raise FileNotFoundError(f"Missing renders/ directory under {run_path}")

    run_id = str(meta["run_id"])
    config_id = str(meta["config_id"])
    concept = str(meta["concept"])
    milestones = sorted(int(s) for s in meta["milestones"])
    search_scales = sorted(float(s) for s in meta.get("search_scales", DEFAULT_SEARCH_SCALES) if float(s) > 0.0)
    heldout_available_scales = sorted(
        float(s) for s in meta.get("heldout_scales", DEFAULT_SEARCH_SCALES) if float(s) > 0.0
    )
    fixed_active_scales = [s for s in DEFAULT_FIXED_ACTIVE_SCALES if s in heldout_available_scales]
    if not fixed_active_scales:
        fixed_active_scales = list(heldout_available_scales)

    search_cases = _case_ids(meta["cases"]["search"])
    heldout_cases = _case_ids(meta["cases"]["heldout"])
    negative_diag_cases = [str(c) for c in meta.get("negative_diag_cases", heldout_cases[:4])]
    negative_scales = [float(s) for s in meta.get("negative_scales", [DEFAULT_NEGATIVE_SCALE]) if float(s) < 0.0]

    # Set up provider with shared OpenAI receipts & hard BudgetLedger cap.
    if provider is None:
        resolved_model = model or (
            DEFAULT_DECISIONS_MODEL if str(api_mode).strip().lower() == "decisions" else DEFAULT_J1_MODEL
        )
        receipts_dir = study_root / "openai_receipts"
        ledger_file = budget_ledger_path or (study_root / "budget-ledger.json")
        ledger = BudgetLedger(
            ledger_file,
            scope="anima-unified-v20-study",
            usd_limit=budget_usd,
            max_judge_calls=max_judge_calls,
        )
        provider = OpenAIDecisionProvider(
            receipts=receipts_dir,
            model=resolved_model,
            api_mode=api_mode,
            key_path=key_path,
            budget_ledger=ledger,
            study_id=f"anima-v20:{run_id}",
            tier="J1_micro_vlm",
        )

    # Mandatory qualification gate before scoring any experiment images.
    qual_doc: dict[str, Any] | None = None
    if require_qualification:
        qpath = judge_qualification_path(study_root, provider.judge_id, concept)
        if auto_qualify and not qpath.is_file():
            qual_doc = qualify_judge(
                provider, concept, study_root=study_root, fixtures_spec=fixtures_spec, receipt_path=qpath
            )
        else:
            qual_doc = verify_judge_qualified(provider, concept, study_root=study_root, receipt_path=qpath)

    single_state, single_q = build_single_rubric(concept)
    pair_state, pair_q = build_pair_rubric(concept)

    # Enforce strict blinding: verify zero run/config/step/scale identifiers enter prompts.
    forbidden = [
        run_id,
        config_id,
        str(meta.get("formulation", "")),
        *(step_dir_name(s) for s in milestones),
        *(scale_tag(s) for s in search_scales),
    ]
    assert_blinded_prompt(single_state, single_q, forbidden)
    assert_blinded_prompt(pair_state, pair_q, forbidden)

    # 1. Judge shared s=0.0 OFF renders ONCE (cached by image SHA-256 across all runs/steps).
    off_singles: dict[tuple[str, str], dict[str, float] | None] = {}
    off_sha256: dict[tuple[str, str], str] = {}
    off_jobs: list[tuple[str, str, Path]] = []
    for split, case_list in (("search", search_cases), ("heldout", heldout_cases)):
        for cid in case_list:
            p = _render_path(renders_dir, None, split, 0.0, cid)
            if not p.is_file():
                raise FileNotFoundError(f"Missing shared OFF render: {p}")
            off_jobs.append((split, cid, p))

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = {}
        for split, cid, p in off_jobs:
            raw = p.read_bytes()
            off_sha256[(split, cid)] = sha256(raw).hexdigest()
            futs[pool.submit(provider.decide, "judge", [raw], single_state, single_q)] = (split, cid)
        for fut in as_completed(futs):
            split, cid = futs[fut]
            off_singles[(split, cid)] = fut.result()

    # Build s=0.0 heldout identity baseline rows (zero extra API calls).
    heldout_off_rows: dict[str, dict[str, Any]] = {}
    for cid in heldout_cases:
        off_p = _render_path(renders_dir, None, "heldout", 0.0, cid)
        row = compute_case_score(off_singles[("heldout", cid)], off_singles[("heldout", cid)], None, is_off_identity=True)
        row["j0"] = compute_j0_pair(off_p, off_p)
        row["off_sha256"] = off_sha256[("heldout", cid)]
        row["on_sha256"] = off_sha256[("heldout", cid)]
        heldout_off_rows[cid] = row
    heldout_off_summary = aggregate_panel_scale(heldout_off_rows)

    # 2. Evaluate each milestone independently.
    gpu_ms_map = gpu_metrics.get("milestones") or {}
    milestone_reports: dict[str, dict[str, Any]] = {}
    s1_trajectory_points: list[tuple[int, dict[str, Any]]] = []
    cal_trajectory_points: list[tuple[int, dict[str, Any]]] = []
    alpha_stars_by_step: dict[int, float] = {}

    for step in milestones:
        gpu_ms = gpu_ms_map.get(str(step)) or gpu_ms_map.get(step) or {}
        gpu_renders = gpu_ms.get("renders") or {}

        # 2a. Score SEARCH split over search_scales (used EXCLUSIVELY to freeze alpha*).
        search_scale_rows: dict[float, dict[str, dict[str, Any]]] = {}
        search_scale_summaries: dict[float, dict[str, Any]] = {}
        for s in search_scales:
            s_tag = scale_tag(s)
            case_map: dict[str, dict[str, Any]] = {}
            gpu_scale_map = (gpu_renders.get("search") or {}).get(s_tag) or {}
            tasks = []
            for cid in search_cases:
                on_p = _render_path(renders_dir, step, "search", s, cid)
                if not on_p.is_file():
                    continue
                off_p = _render_path(renders_dir, None, "search", 0.0, cid)
                tasks.append((cid, off_p, on_p, gpu_scale_map.get(cid)))
            if len(tasks) != len(search_cases):
                continue
            with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
                futs = {
                    pool.submit(
                        _evaluate_single_pair_item,
                        provider,
                        single_state,
                        single_q,
                        pair_state,
                        pair_q,
                        off_p,
                        on_p,
                        off_singles[("search", cid)],
                        g_diag,
                    ): cid
                    for cid, off_p, on_p, g_diag in tasks
                }
                for fut in as_completed(futs):
                    case_map[futs[fut]] = fut.result()
            search_scale_rows[s] = case_map
            search_scale_summaries[s] = aggregate_panel_scale(case_map)

        calibration = select_calibrated_alpha(search_scale_summaries)
        alpha_star = float(calibration["alpha_star"])
        alpha_stars_by_step[step] = alpha_star

        # 2b. Score HELDOUT split on fixed ladder U {alpha_star} (no redundant calls when alpha* in fixed ladder!).
        heldout_scales_to_eval = sorted(set(fixed_active_scales) | {alpha_star})
        heldout_by_scale_rows: dict[float, dict[str, dict[str, Any]]] = {0.0: heldout_off_rows}
        heldout_by_scale_summaries: dict[str, dict[str, Any]] = {scale_tag(0.0): heldout_off_summary}

        for s in heldout_scales_to_eval:
            s_tag = scale_tag(s)
            gpu_scale_map = (gpu_renders.get("heldout") or {}).get(s_tag) or {}
            tasks = []
            for cid in heldout_cases:
                on_p = _render_path(renders_dir, step, "heldout", s, cid)
                if not on_p.is_file():
                    raise FileNotFoundError(
                        f"Missing heldout render for step {step} scale {s} ({s_tag}) case {cid}: {on_p}"
                    )
                off_p = _render_path(renders_dir, None, "heldout", 0.0, cid)
                tasks.append((cid, off_p, on_p, gpu_scale_map.get(cid)))
            case_map = {}
            with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
                futs = {
                    pool.submit(
                        _evaluate_single_pair_item,
                        provider,
                        single_state,
                        single_q,
                        pair_state,
                        pair_q,
                        off_p,
                        on_p,
                        off_singles[("heldout", cid)],
                        g_diag,
                    ): cid
                    for cid, off_p, on_p, g_diag in tasks
                }
                for fut in as_completed(futs):
                    case_map[futs[fut]] = fut.result()
            heldout_by_scale_rows[s] = case_map
            heldout_by_scale_summaries[s_tag] = aggregate_panel_scale(case_map)

        # 2c. Optional s=-1.0 negative-scale diagnostic on 4 heldout cases (if rendered).
        neg_diag: dict[str, Any] | None = None
        for neg_s in negative_scales:
            neg_tag = scale_tag(neg_s)
            neg_tasks = []
            for cid in negative_diag_cases:
                if cid not in heldout_cases:
                    continue
                on_p = _render_path(renders_dir, step, "heldout", neg_s, cid)
                if on_p.is_file():
                    off_p = _render_path(renders_dir, None, "heldout", 0.0, cid)
                    neg_tasks.append((cid, off_p, on_p))
            if neg_tasks:
                neg_cases_map: dict[str, dict[str, Any]] = {}
                with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
                    futs = {
                        pool.submit(
                            _evaluate_single_pair_item,
                            provider,
                            single_state,
                            single_q,
                            pair_state,
                            pair_q,
                            off_p,
                            on_p,
                            off_singles[("heldout", cid)],
                            None,
                        ): cid
                        for cid, off_p, on_p in neg_tasks
                    }
                    for fut in as_completed(futs):
                        neg_cases_map[futs[fut]] = fut.result()
                neg_summary = aggregate_panel_scale(neg_cases_map)
                neg_diag = {
                    "scale": neg_s,
                    "scale_tag": neg_tag,
                    "n_cases": len(neg_cases_map),
                    "mean_delta_e": neg_summary["mean_delta_e"],
                    "mean_artifact_overcook": neg_summary["mean_artifact_overcook"],
                    "struct_pass_rate": neg_summary["struct_pass_rate"],
                    "mean_quality": neg_summary["mean_quality"],
                    "j0": neg_summary["j0"],
                }
                break

        # 2d. Scale monotonicity over fixed ladder [0.0, 0.5, 1.0, 1.5, 2.0] (or rendered subset in preflight).
        mono_ladder = tuple([0.0, *fixed_active_scales])
        scale_mono = compute_scale_monotonicity(heldout_by_scale_rows, mono_ladder)

        # 2e. Inter-particle spread (from GPU metrics or computed locally from particles/ dir).
        inter_particle = gpu_ms.get("inter_particle_spread")
        if inter_particle is None:
            inter_particle = compute_inter_particle_spread(renders_dir / step_dir_name(step) / "particles")

        # 2f. Extract scaffolded vs bare breakdown at calibrated alpha* and s=1.0.
        bare_lookup = {
            str(c["id"]): bool(c.get("bare", False))
            for c in meta["cases"]["heldout"]
            if isinstance(c, dict) and "id" in c
        }
        split_breakdown: dict[str, Any] = {}
        for label, s_val in (("calibrated", alpha_star), ("s1p00", 1.0)):
            if s_val in heldout_by_scale_rows:
                scaf = {
                    cid: row
                    for cid, row in heldout_by_scale_rows[s_val].items()
                    if not bare_lookup.get(cid, False)
                }
                bare = {
                    cid: row
                    for cid, row in heldout_by_scale_rows[s_val].items()
                    if bare_lookup.get(cid, False)
                }
                split_breakdown[label] = {
                    "scaffolded_composite": aggregate_panel_scale(scaf)["composite"] if scaf else None,
                    "bare_composite": aggregate_panel_scale(bare)["composite"] if bare else None,
                }

        cal_summary = heldout_by_scale_summaries[scale_tag(alpha_star)]
        s1_summary = heldout_by_scale_summaries.get(scale_tag(1.0))

        cal_trajectory_points.append((step, cal_summary))
        if s1_summary is not None:
            s1_trajectory_points.append((step, s1_summary))

        ckpt_meta = (meta.get("checkpoints") or {}).get(str(step)) or {}
        milestone_reports[str(step)] = {
            "step": step,
            "checkpoint": ckpt_meta,
            "calibration": calibration,
            "calibrated_heldout": cal_summary,
            "s1p00_heldout": s1_summary,
            "heldout_by_scale": heldout_by_scale_summaries,
            "scale_monotonicity": scale_mono,
            "split_breakdown": split_breakdown,
            "negative_diagnostic": neg_diag,
            "velocity": gpu_ms.get("velocity"),
            "inter_particle_spread": inter_particle,
        }

    # 3. Compute trajectory & overtraining monotonicity across all milestones.
    traj_calibrated = compute_trajectory_metrics(
        cal_trajectory_points,
        alpha_stars_by_step=alpha_stars_by_step,
        reference_peak=reference_baseline_peak,
    )
    traj_s1 = compute_trajectory_metrics(
        s1_trajectory_points,
        alpha_stars_by_step=alpha_stars_by_step,
        reference_peak=reference_baseline_peak,
    )

    # Snapshot budget ledger state if present.
    ledger_snapshot: dict[str, Any] | None = None
    if provider.ledger is not None:
        try:
            ledger_doc = provider.ledger.read()
            ledger_snapshot = {
                "caps": ledger_doc["caps"],
                "accounting": ledger_doc["accounting"],
            }
        except FileNotFoundError:
            ledger_snapshot = None

    prov = meta.get("provenance") or {}
    compat_key = "sha256:" + digest(
        {
            "concept": concept,
            "model_id": prov.get("model_id"),
            "sampler": prov.get("sampler"),
            "particlegan_version": prov.get("particlegan_version"),
            "preset": prov.get("preset"),
            "teacher_cache_sha256": prov.get("teacher_cache_sha256"),
            "judge_id": provider.judge_id,
            "rubric_sha256": rubric_fingerprint(concept),
            "cases": {"search": search_cases, "heldout": heldout_cases},
        }
    )

    lr_profile = str(meta.get("lr_profile") or (meta.get("config") or {}).get("lr_profile") or "stock")

    receipt: dict[str, Any] = {
        "schema": EVAL_RECEIPT_SCHEMA,
        "compat_key": compat_key,
        "evaluated_at": utc_now(),
        "run_id": run_id,
        "config_id": config_id,
        "lr_profile": lr_profile,
        "concept": concept,
        "seed": int(meta.get("seed", 0)),
        "formulation": meta.get("formulation"),
        "config": meta.get("config") or {},
        "provenance": meta.get("provenance") or {},
        "render_root": str(run_path),
        "judge": {
            "judge_id": provider.judge_id,
            "api_mode": getattr(provider, "api_mode", "chat_completions"),
            "model": provider.model,
            "rubric_sha256": rubric_fingerprint(concept),
            "qualified": bool(qual_doc and qual_doc.get("passed")) if qual_doc is not None else None,
            "cost_summary": provider.cost_summary(),
            "budget_ledger": ledger_snapshot,
        },
        "cases": {
            "search_ids": search_cases,
            "heldout_ids": heldout_cases,
            "negative_diag_ids": negative_diag_cases,
            "off_sha256": {f"{s}:{c}": h for (s, c), h in sorted(off_sha256.items())},
        },
        "milestones_evaluated": milestones,
        "trajectory": {
            "calibrated": traj_calibrated,
            "s1p00": traj_s1,
        },
        "milestones": milestone_reports,
    }

    lr_tag = f"_lr-{lr_profile}" if (lr_profile and lr_profile != "stock") else ""
    runs_subdir = _runs_subdir_for_api(getattr(provider, "api_mode", "chat_completions"))
    target_out = output_path or (reports_dir / runs_subdir / f"{config_id}{lr_tag}_{concept}.json")
    _atomic_write_json(target_out, receipt)
    return receipt


# ---------------------------------------------------------------------------
# Tier J2 Confirmatory: Order-swapped blinded pairwise + native 256x256 tiles
# ---------------------------------------------------------------------------


def evaluate_pairwise_j2(
    run_a_dir: Path,
    run_b_dir: Path,
    *,
    step: int,
    provider: OpenAIDecisionProvider,
    scale_a: float,
    scale_b: float,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Run blinded order-swapped pairwise preference (OFF, A, B) & (OFF, B, A) on heldout."""
    meta_a = _load_run_meta(run_a_dir)
    meta_b = _load_run_meta(run_b_dir)
    concept = str(meta_a["concept"])
    if str(meta_b["concept"]) != concept:
        raise ValueError(f"Pairwise comparison requires identical concepts: {concept} vs {meta_b['concept']}")
    cases_a = _case_ids(meta_a["cases"]["heldout"])
    cases_b = _case_ids(meta_b["cases"]["heldout"])
    if cases_a != cases_b:
        raise ValueError("Pairwise comparison requires identical heldout case rosters")

    state, questions = build_pairwise_j2_rubric(
        concept,
        api_mode=getattr(provider, "api_mode", "chat_completions"),
    )
    assert_blinded_prompt(
        state,
        questions,
        [meta_a["run_id"], meta_b["run_id"], meta_a["config_id"], meta_b["config_id"], step_dir_name(step)],
    )

    renders_a = run_a_dir / "renders"
    renders_b = run_b_dir / "renders"

    def _judge_case(cid: str) -> dict[str, Any]:
        off_a = _render_path(renders_a, None, "heldout", 0.0, cid)
        off_b = _render_path(renders_b, None, "heldout", 0.0, cid)
        off_bytes = off_a.read_bytes()
        off_parity_mean_abs = 0.0
        if off_b.is_file() and sha256(off_b.read_bytes()).hexdigest() != sha256(off_bytes).hexdigest():
            arr_a = _load_rgb_float(off_a)
            arr_b = _load_rgb_float(off_b)
            if arr_a.shape != arr_b.shape:
                raise ValueError(f"OFF render shape mismatch between runs for case {cid}: {arr_a.shape} vs {arr_b.shape}")
            off_parity_mean_abs = float(np.mean(np.abs(arr_a - arr_b)))
            if off_parity_mean_abs > 0.06:
                raise ValueError(
                    f"OFF render mismatch between runs for case {cid}: mean_abs={off_parity_mean_abs:.4f} > 0.06"
                )
        a_path = _render_path(renders_a, step, "heldout", scale_a, cid)
        b_path = _render_path(renders_b, step, "heldout", scale_b, cid)
        a_bytes = a_path.read_bytes()
        b_bytes = b_path.read_bytes()

        fwd = provider.decide("judge", [off_bytes, a_bytes, b_bytes], state, questions)
        rev = provider.decide("judge", [off_bytes, b_bytes, a_bytes], state, questions)
        if fwd is None or rev is None:
            return {
                "case_id": cid,
                "verdict": "unmeasured",
                "p_fwd": None if fwd is None else fwd["preference"],
                "p_rev": None if rev is None else rev["preference"],
                "margin_a": None,
                "order_consistent": None,
            }
        # preference in [0,1]: 0.0 = image_2 clearly better, 0.5 = tie, 1.0 = image_3 clearly better
        p_fwd = float(fwd["preference"])
        p_rev = float(rev["preference"])
        # Positive margin favors A; negative favors B.
        m_fwd = 0.5 - p_fwd
        m_rev = p_rev - 0.5
        margin_a = 0.5 * (m_fwd + m_rev)

        if m_fwd > 0.0 and m_rev > 0.0:
            verdict = "win_a"
            consistent = True
        elif m_fwd < 0.0 and m_rev < 0.0:
            verdict = "win_b"
            consistent = True
        elif m_fwd == 0.0 and m_rev == 0.0:
            verdict = "tie"
            consistent = True
        else:
            verdict = "inconsistent"
            consistent = False

        return {
            "case_id": cid,
            "verdict": verdict,
            "p_fwd": round(p_fwd, 6),
            "p_rev": round(p_rev, 6),
            "m_fwd": round(m_fwd, 6),
            "m_rev": round(m_rev, 6),
            "margin_a": round(margin_a, 6),
            "order_consistent": consistent,
            "off_parity_mean_abs": round(off_parity_mean_abs, 6),
        }

    per_case: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = {pool.submit(_judge_case, cid): cid for cid in cases_a}
        by_cid = {futs[f]: f.result() for f in as_completed(futs)}
    for cid in cases_a:
        per_case.append(by_cid[cid])

    measured = [r for r in per_case if r["verdict"] != "unmeasured"]
    wins_a = sum(1 for r in measured if r["verdict"] == "win_a")
    wins_b = sum(1 for r in measured if r["verdict"] == "win_b")
    ties = sum(1 for r in measured if r["verdict"] == "tie")
    inconsistent = sum(1 for r in measured if r["verdict"] == "inconsistent")
    consistent_n = sum(1 for r in measured if r["order_consistent"])

    return {
        "concept": concept,
        "step": int(step),
        "config_a": meta_a["config_id"],
        "config_b": meta_b["config_id"],
        "run_a": meta_a["run_id"],
        "run_b": meta_b["run_id"],
        "scale_a": float(scale_a),
        "scale_b": float(scale_b),
        "judge_id": provider.judge_id,
        "n_cases": len(cases_a),
        "measured_cases": len(measured),
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "inconsistent": inconsistent,
        "order_consistency_rate": round(consistent_n / len(measured), 6) if measured else None,
        "mean_margin_a": _round_opt(_safe_mean(r["margin_a"] for r in measured)),
        "cases": per_case,
    }


def evaluate_native_tiles_j2(
    run_dir: Path,
    *,
    step: int,
    scale: float,
    provider: OpenAIDecisionProvider,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Score 4 native 256x256 tile crops per heldout image using image_score.py rubric."""
    meta = _load_run_meta(run_dir)
    cases = _case_ids(meta["cases"]["heldout"])
    renders = run_dir / "renders"

    def _tile_broken(img_path: Path) -> float | None:
        tile_groups = native_tile_score.tiles(img_path)
        tile_vals: list[float] = []
        for pieces in tile_groups:
            piece_vals: list[float] = []
            for raw in pieces:
                ans = provider.decide("quality", [raw], native_tile_score.STATE, native_tile_score.QUESTIONS)
                if ans is None or "broken_drawing" not in ans:
                    return None
                piece_vals.append(float(ans["broken_drawing"]))
            tile_vals.append(sum(piece_vals) / len(piece_vals))
        return sum(tile_vals) / len(tile_vals) if tile_vals else None

    def _score_case(cid: str) -> dict[str, Any]:
        off_p = _render_path(renders, None, "heldout", 0.0, cid)
        on_p = _render_path(renders, step, "heldout", scale, cid)
        off_b = _tile_broken(off_p)
        on_b = _tile_broken(on_p)
        if off_b is None or on_b is None:
            return {
                "case_id": cid,
                "off_broken": _round_opt(off_b),
                "on_broken": _round_opt(on_b),
                "delta_broken": None,
                "tile_quality": None,
            }
        delta = on_b - off_b
        tq = max(0.0, 1.0 - max(0.0, delta) / native_tile_score.SPAN)
        return {
            "case_id": cid,
            "off_broken": round(off_b, 6),
            "on_broken": round(on_b, 6),
            "delta_broken": round(delta, 6),
            "tile_quality": round(tq, 6),
        }

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = {pool.submit(_score_case, cid): cid for cid in cases}
        by_cid = {futs[f]: f.result() for f in as_completed(futs)}
    rows = [by_cid[cid] for cid in cases]
    on_vals = [r["on_broken"] for r in rows if r["on_broken"] is not None]
    return {
        "config_id": meta["config_id"],
        "run_id": meta["run_id"],
        "concept": meta["concept"],
        "step": int(step),
        "scale": float(scale),
        "judge_id": provider.judge_id,
        "n_cases": len(cases),
        "tile_broken_mean": _round_opt(_safe_mean(on_vals)),
        "tile_broken_max": _round_opt(max(on_vals) if on_vals else None),
        "tile_delta_mean": _round_opt(_safe_mean(r["delta_broken"] for r in rows)),
        "tile_quality_mean": _round_opt(_safe_mean(r["tile_quality"] for r in rows)),
        "cases": rows,
    }


def _resolve_scale_for_j2(
    run_dir: Path,
    step: int,
    reports_dir: Path,
    mode: str,
    *,
    api_mode: str = "chat_completions",
) -> float:
    if mode == "s1p00":
        return 1.0
    meta = _load_run_meta(run_dir)
    lr_profile = str(meta.get("lr_profile") or (meta.get("config") or {}).get("lr_profile") or "stock")
    lr_tag = f"_lr-{lr_profile}" if (lr_profile and lr_profile != "stock") else ""
    subdirs = (
        ("runs_decisions", "runs")
        if str(api_mode).strip().lower() == "decisions"
        else ("runs",)
    )
    candidates = [
        reports_dir / sub / f"{meta['config_id']}{lr_tag}_{meta['concept']}.json"
        for sub in subdirs
    ] + [
        reports_dir / sub / f"{meta['config_id']}_{meta['concept']}.json"
        for sub in subdirs
    ]
    for eval_path in candidates:
        if eval_path.is_file():
            doc = read_json(eval_path)
            ms = (doc.get("milestones") or {}).get(str(step)) or {}
            alpha_star = (ms.get("calibration") or {}).get("alpha_star")
            if alpha_star is not None:
                return float(alpha_star)
    return 1.0


def _parse_j2_pair_spec(raw: str) -> tuple[Path, Path, int]:
    parts = raw.rsplit(":", 2)
    if len(parts) != 3:
        raise ValueError(f"Invalid --j2-pair spec {raw!r}; expected <run_a_dir>:<run_b_dir>:<step>")
    return Path(parts[0]), Path(parts[1]), int(parts[2])


def _parse_j2_tile_spec(raw: str) -> tuple[Path, int]:
    parts = raw.rsplit(":", 1)
    if len(parts) != 2:
        raise ValueError(f"Invalid --j2-tile spec {raw!r}; expected <run_dir>:<step>")
    return Path(parts[0]), int(parts[1])


def run_tier_j2(
    run_dirs: Sequence[Path] = (),
    *,
    steps: Sequence[int] = (448, 2048),
    pair_specs: Sequence[tuple[Path, Path, int]] | None = None,
    tile_specs: Sequence[tuple[Path, int]] | None = None,
    scale_mode: str = "calibrated",
    pairwise_provider: OpenAIDecisionProvider | None = None,
    tile_provider: OpenAIDecisionProvider | None = None,
    study_root: Path = DEFAULT_STUDY_ROOT,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    pairwise_model: str | None = None,
    tile_model: str | None = None,
    api_mode: str = "auto",
    key_path: Path | None = None,
    budget_ledger_path: Path | None = None,
    budget_usd: float = DEFAULT_BUDGET_USD,
    max_judge_calls: int = DEFAULT_MAX_JUDGE_CALLS,
    output_path: Path | None = None,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Run Tier J2 confirmatory pairwise & native 256x256 tile audit."""
    resolved_pairs: list[tuple[Path, Path, int]] = []
    resolved_tiles: list[tuple[Path, int]] = []
    ordered_dirs: list[Path] = []
    seen_dirs: set[Path] = set()

    def _register(p: Path) -> Path:
        rp = Path(p).resolve()
        if rp not in seen_dirs:
            seen_dirs.add(rp)
            ordered_dirs.append(rp)
        return rp

    if pair_specs or tile_specs:
        for a, b, st in pair_specs or ():
            resolved_pairs.append((_register(a), _register(b), int(st)))
        for d, st in tile_specs or ():
            resolved_tiles.append((_register(d), int(st)))
    else:
        resolved_dirs = [_register(d) for d in run_dirs]
        if len(resolved_dirs) < 2:
            raise ValueError("Tier J2 requires at least 2 run directories (anchor + >=1 challenger)")
        anchor_dir = resolved_dirs[0]
        for st in steps:
            for idx in range(1, len(resolved_dirs)):
                resolved_pairs.append((anchor_dir, resolved_dirs[idx], int(st)))
            for d in resolved_dirs:
                resolved_tiles.append((d, int(st)))

    if not ordered_dirs:
        raise ValueError("Tier J2 requires at least one run directory via run_dirs, pair_specs, or tile_specs")

    metas = [_load_run_meta(d) for d in ordered_dirs]
    concept = str(metas[0]["concept"])
    if any(str(m["concept"]) != concept for m in metas[1:]):
        raise ValueError("All Tier J2 runs must share the same concept")

    ledger_file = budget_ledger_path or (study_root / "budget-ledger.json")
    ledger = BudgetLedger(
        ledger_file,
        scope="anima-unified-v20-study",
        usd_limit=budget_usd,
        max_judge_calls=max_judge_calls,
    )
    receipts_dir = study_root / "openai_receipts"

    is_decisions_req = str(api_mode).strip().lower() == "decisions"
    resolved_pair_model = pairwise_model or (DEFAULT_DECISIONS_MODEL if is_decisions_req else DEFAULT_J2_PAIRWISE_MODEL)
    resolved_tile_model = tile_model or (DEFAULT_DECISIONS_MODEL if is_decisions_req else DEFAULT_J2_TILE_MODEL)

    if pairwise_provider is None:
        pairwise_provider = OpenAIDecisionProvider(
            receipts=receipts_dir,
            model=resolved_pair_model,
            api_mode=api_mode,
            key_path=key_path,
            budget_ledger=ledger,
            study_id=f"anima-v20:tier-j2-pairwise:{concept}",
            tier="J2_confirmatory",
        )
    if tile_provider is None:
        tile_provider = OpenAIDecisionProvider(
            receipts=receipts_dir,
            model=resolved_tile_model,
            api_mode=api_mode,
            key_path=key_path,
            budget_ledger=ledger,
            study_id=f"anima-v20:tier-j2-tiles:{concept}",
            tier="J2_confirmatory",
        )

    effective_api_mode = (
        getattr(pairwise_provider, "api_mode", None)
        or getattr(tile_provider, "api_mode", None)
        or "chat_completions"
    )

    pairwise_results: list[dict[str, Any]] = []
    tile_results: list[dict[str, Any]] = []
    all_steps: list[int] = sorted({st for _, _, st in resolved_pairs} | {st for _, st in resolved_tiles})

    for a_dir, b_dir, st in resolved_pairs:
        sc_a = _resolve_scale_for_j2(a_dir, st, reports_dir, scale_mode, api_mode=effective_api_mode)
        sc_b = _resolve_scale_for_j2(b_dir, st, reports_dir, scale_mode, api_mode=effective_api_mode)
        pairwise_results.append(
            evaluate_pairwise_j2(
                a_dir,
                b_dir,
                step=st,
                provider=pairwise_provider,
                scale_a=sc_a,
                scale_b=sc_b,
                max_workers=max_workers,
            )
        )

    for d, st in resolved_tiles:
        sc = _resolve_scale_for_j2(d, st, reports_dir, scale_mode, api_mode=effective_api_mode)
        tile_results.append(
            evaluate_native_tiles_j2(
                d,
                step=st,
                scale=sc,
                provider=tile_provider,
                max_workers=max_workers,
            )
        )

    doc = {
        "schema": TIER_J2_SCHEMA,
        "evaluated_at": utc_now(),
        "concept": concept,
        "api_mode": effective_api_mode,
        "scale_mode": scale_mode,
        "steps": all_steps,
        "anchor_config": metas[0]["config_id"],
        "configs": [m["config_id"] for m in metas],
        "pairwise_judge_id": pairwise_provider.judge_id,
        "tile_judge_id": tile_provider.judge_id,
        "pairwise_cost": pairwise_provider.cost_summary(),
        "tile_cost": tile_provider.cost_summary(),
        "pairwise": pairwise_results,
        "native_tiles": tile_results,
    }
    j2_subdir = _j2_subdir_for_api(effective_api_mode)
    target = output_path or (reports_dir / j2_subdir / f"{concept}_tier_j2.json")
    _atomic_write_json(target, doc)
    return doc


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="evaluate_run",
        description="Local CPU Tier J0/J1/J2 evaluation pipeline for Anima raw unified_v20 study.",
    )
    p.add_argument("--run-dir", type=Path, help="Downloaded run directory under /nvme/.../runs/<run_id>")
    p.add_argument("--study-root", type=Path, default=DEFAULT_STUDY_ROOT, help="Shared study root on /nvme")
    p.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR, help="Repo reports directory")
    p.add_argument("--out", type=Path, default=None, help="Override output receipt JSON path")
    p.add_argument("--concept", default="candlelit", help="Concept name for --qualify-judge")
    p.add_argument("--qualify-judge", action="store_true", help="Run mandatory 6-case judge qualification")
    p.add_argument("--auto-qualify", action="store_true", help="Run qualification automatically if receipt missing")
    p.add_argument("--fixtures-spec", type=Path, default=None, help="Optional JSON of real pass/fail fixtures")
    p.add_argument(
        "--openai-api",
        choices=("decisions", "chat_completions"),
        default=DEFAULT_OPENAI_API,
        help=(
            "OpenAI judge API transport: 'decisions' uses POST /v1/decisions (default gpt-6-luna, "
            "calibrated continuous probabilities, $0.10/M input) writing to runs_decisions/ & tier_j2_decisions/; "
            "'chat_completions' uses legacy POST /v1/chat/completions writing to runs/ & tier_j2/."
        ),
    )
    p.add_argument(
        "--openai-model",
        default=None,
        help=(
            f"Tier J1 OpenAI model (default {DEFAULT_DECISIONS_MODEL} for --openai-api decisions, "
            f"{DEFAULT_J1_MODEL} for --openai-api chat_completions)"
        ),
    )
    p.add_argument("--openai-key-file", type=Path, default=None, help="OpenAI key file (default ~/.openai-key)")
    p.add_argument("--budget-ledger", type=Path, default=None, help="Path to psf-budget-ledger-v1 JSON")
    p.add_argument("--budget-usd", type=float, default=DEFAULT_BUDGET_USD, help="Hard USD spend cap (default $60)")
    p.add_argument("--max-judge-calls", type=int, default=DEFAULT_MAX_JUDGE_CALLS, help="Hard judge call cap")
    p.add_argument("--baseline-peak", type=float, default=None, help="Optional reference baseline peak for T_80")
    p.add_argument("--workers", type=int, default=4, help="Concurrent OpenAI API threads (default 4)")
    # Tier J2 confirmatory options
    p.add_argument("--tier-j2", action="store_true", help="Run Tier J2 pairwise + native 256x256 tile audit")
    p.add_argument("--j2-runs", type=Path, nargs="+", default=None, help="Anchor run dir followed by finalist dirs")
    p.add_argument("--j2-steps", type=int, nargs="+", default=[448, 2048], help="Milestones for Tier J2")
    p.add_argument(
        "--j2-pair",
        action="append",
        default=None,
        help="Explicit pairwise matchup <run_a_dir>:<run_b_dir>:<step> (repeatable)",
    )
    p.add_argument(
        "--j2-tile",
        action="append",
        default=None,
        help="Explicit native 256x256 tile audit <run_dir>:<step> (repeatable)",
    )
    p.add_argument("--j2-scale-mode", choices=("calibrated", "s1p00"), default="calibrated")
    p.add_argument(
        "--j2-pairwise-model",
        default=None,
        help=(
            f"Tier J2 pairwise model (default {DEFAULT_DECISIONS_MODEL} for decisions, "
            f"{DEFAULT_J2_PAIRWISE_MODEL} for chat_completions)"
        ),
    )
    p.add_argument(
        "--j2-tile-model",
        default=None,
        help=(
            f"Tier J2 tile model (default {DEFAULT_DECISIONS_MODEL} for decisions, "
            f"{DEFAULT_J2_TILE_MODEL} for chat_completions)"
        ),
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    api_mode = args.openai_api
    j1_model = args.openai_model or (DEFAULT_DECISIONS_MODEL if api_mode == "decisions" else DEFAULT_J1_MODEL)
    j2_pairwise_model = args.j2_pairwise_model or (
        DEFAULT_DECISIONS_MODEL if api_mode == "decisions" else DEFAULT_J2_PAIRWISE_MODEL
    )
    j2_tile_model = args.j2_tile_model or (
        DEFAULT_DECISIONS_MODEL if api_mode == "decisions" else DEFAULT_J2_TILE_MODEL
    )

    if args.qualify_judge:
        ledger_file = args.budget_ledger or (args.study_root / "budget-ledger.json")
        ledger = BudgetLedger(
            ledger_file,
            scope="anima-unified-v20-study",
            usd_limit=args.budget_usd,
            max_judge_calls=args.max_judge_calls,
        )
        provider = OpenAIDecisionProvider(
            receipts=args.study_root / "openai_receipts",
            model=j1_model,
            api_mode=api_mode,
            key_path=args.openai_key_file,
            budget_ledger=ledger,
            study_id=f"anima-v20:qualify:{args.concept}",
            tier="J1_micro_vlm",
        )
        doc = qualify_judge(
            provider,
            args.concept,
            study_root=args.study_root,
            fixtures_spec=args.fixtures_spec,
        )
        print(
            json.dumps(
                {
                    "status": "qualified",
                    "judge_id": doc["judge_id"],
                    "api_mode": doc["api_mode"],
                    "concept": doc["concept"],
                    "passed": f"{doc['passed_count']}/{doc['fixtures_count']}",
                    "cost_summary": provider.cost_summary(),
                },
                indent=2,
            )
        )
        if not args.run_dir and not args.tier_j2:
            return 0

    if args.tier_j2:
        pair_specs = [_parse_j2_pair_spec(s) for s in (args.j2_pair or ())]
        tile_specs = [_parse_j2_tile_spec(s) for s in (args.j2_tile or ())]
        if not pair_specs and not tile_specs and (not args.j2_runs or len(args.j2_runs) < 2):
            parser.error("--tier-j2 requires --j2-runs <anchor_dir> <challenger_dir> [...] or --j2-pair/--j2-tile")
        doc = run_tier_j2(
            args.j2_runs or (),
            steps=args.j2_steps,
            pair_specs=pair_specs or None,
            tile_specs=tile_specs or None,
            scale_mode=args.j2_scale_mode,
            study_root=args.study_root,
            reports_dir=args.reports_dir,
            pairwise_model=j2_pairwise_model,
            tile_model=j2_tile_model,
            api_mode=api_mode,
            key_path=args.openai_key_file,
            budget_ledger_path=args.budget_ledger,
            budget_usd=args.budget_usd,
            max_judge_calls=args.max_judge_calls,
            output_path=args.out,
            max_workers=args.workers,
        )
        print(
            json.dumps(
                {
                    "status": "tier_j2_complete",
                    "concept": doc["concept"],
                    "api_mode": doc["api_mode"],
                    "pairwise_comparisons": len(doc["pairwise"]),
                    "tile_audits": len(doc["native_tiles"]),
                },
                indent=2,
            )
        )
        return 0

    if not args.run_dir:
        parser.error("Provide --run-dir, --qualify-judge, or --tier-j2")

    receipt = evaluate_run(
        args.run_dir,
        study_root=args.study_root,
        output_path=args.out,
        reports_dir=args.reports_dir,
        model=j1_model,
        api_mode=api_mode,
        key_path=args.openai_key_file,
        budget_ledger_path=args.budget_ledger,
        budget_usd=args.budget_usd,
        max_judge_calls=args.max_judge_calls,
        require_qualification=True,
        auto_qualify=args.auto_qualify,
        fixtures_spec=args.fixtures_spec,
        reference_baseline_peak=args.baseline_peak,
        max_workers=args.workers,
    )
    cal = receipt["trajectory"]["calibrated"]
    print(
        json.dumps(
            {
                "status": "evaluated",
                "run_id": receipt["run_id"],
                "config_id": receipt["config_id"],
                "concept": receipt["concept"],
                "y_peak": cal["y_peak"],
                "t_peak": cal["t_peak"],
                "y_final": cal["y_final"],
                "r_overtrain": cal["r_overtrain"],
                "mono_step_tau": cal["mono_step_tau"],
                "usd_spent": receipt["judge"]["cost_summary"]["usd_spent"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
