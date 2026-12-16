"""Offline CPU unit & integration tests for Anima raw unified_v20 evaluation & report pipeline.

Zero live OpenAI API calls are made; OpenAIDecisionProvider HTTP transport is mocked locally
so real SHA-256 receipt caching, blinding checks, and BudgetLedger caps execute end-to-end.
"""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

from research.anima_raw_v20 import evaluate_run as er
from research.anima_raw_v20 import update_report as ur


# ---------------------------------------------------------------------------
# Helpers: synthetic PNGs & deterministic mocked OpenAI HTTP transport
# ---------------------------------------------------------------------------


def _make_png(path: Path, rgb: tuple[int, int, int], *, pattern_seed: int = 0, fried: bool = False, size: int = 512) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(pattern_seed)
    yy, xx = np.indices((size, size))
    arr = np.zeros((size, size, 3), dtype=np.float64)
    phase = (pattern_seed % 97) * 0.13
    arr[:, :, 0] = rgb[0] + 22.0 * np.sin(xx / max(4.0, size / 20.0) + phase)
    arr[:, :, 1] = rgb[1] + 22.0 * np.cos(yy / max(4.0, size / 20.0) - phase)
    arr[:, :, 2] = rgb[2] + 18.0 * np.sin((xx + yy) / max(6.0, size / 16.0) + phase)
    # Add sharp structural borders proportional to size so Sobel invariant patches always trigger
    y0, y1 = int(size * 0.22), int(size * 0.78)
    x0, x1 = int(size * 0.30), int(size * 0.70)
    arr[y0:y1, x0:x1, :] = np.clip(arr[y0:y1, x0:x1, :] * 0.55 + 15.0, 0, 255)
    # Stamp a tiny deterministic 1-pixel marker in corner when pattern_seed > 0 so distinct seeds have distinct SHA-256
    if pattern_seed != 0:
        arr[0, 0, 0] = float(pattern_seed % 251)
        arr[0, 0, 1] = float((pattern_seed // 251) % 251)
        arr[0, 0, 2] = float((pattern_seed // (251 * 251)) % 251)
    if fried:
        ring = (((xx + yy) % 2) * 2 - 1) * 95.0
        noise = rng.normal(0.0, 80.0, size=(size, size, 3))
        arr = (arr - 128.0) * 3.8 + 128.0 + ring[:, :, None] + noise
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    img.save(path, format="PNG")
    return path


class _FakeHTTPResponse:
    def __init__(self, body: dict[str, Any]):
        self._raw = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _MockOpenAITransport:
    """Intercepts urllib.request.urlopen used by OpenAIDecisionProvider (zero network)."""

    def __init__(self, responder):
        self.responder = responder
        self.calls: list[dict[str, Any]] = []

    def __call__(self, request, timeout=None):
        payload = json.loads(request.data.decode("utf-8"))
        self.calls.append(payload)
        answers = self.responder(payload)
        body = {
            "id": f"chatcmpl-mock-{len(self.calls)}",
            "object": "chat.completion",
            "model": payload["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": json.dumps({"answers": answers}),
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 900,
                "completion_tokens": 45,
                "total_tokens": 945,
            },
        }
        return _FakeHTTPResponse(body)


def _extract_images_from_payload(payload: dict[str, Any]) -> list[bytes]:
    import base64

    user_content = payload["messages"][1]["content"]
    out: list[bytes] = []
    if isinstance(user_content, list):
        for item in user_content:
            if item.get("type") == "image_url":
                url = item["image_url"]["url"]
                b64 = url.split(",", 1)[1]
                out.append(base64.b64decode(b64))
    return out


def _build_synthetic_run(
    run_dir: Path,
    *,
    config_id: str,
    concept: str = "candlelit",
    milestones: tuple[int, ...] = (64, 448, 2048),
    off_src_dir: Path | None = None,
    fried_steps: set[int] | None = None,
    include_negative: bool = True,
    include_particles: bool = True,
    image_size: int = 64,
) -> tuple[Path, dict[str, tuple[str, int | None, float]]]:
    """Create a complete synthetic Colab run dir matching the @colab-dev/@eval-dev contract.

    Returns ``(run_dir, sha_to_tag)`` where ``sha_to_tag`` maps PNG sha256 -> ``(split, step, scale)``
    so mock responders can assign controlled scores cleanly by image hash.
    """
    fried_steps = fried_steps or set()
    search_cases = [
        {"id": f"candlelit-dev-0{i}", "prompt": f"search prompt {i}", "seed": 29001, "bare": False, "character": f"original-{13+i}"}
        for i in range(4)
    ]
    heldout_cases = [
        {
            "id": f"candlelit-test-0{i}",
            "prompt": f"heldout prompt {i}",
            "seed": 81013,
            "bare": i >= 4,
            "character": f"original-{17+i}",
        }
        for i in range(8)
    ]
    search_scales = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    heldout_scales = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    neg_cases = ["candlelit-test-00", "candlelit-test-01", "candlelit-test-04", "candlelit-test-05"]

    renders = run_dir / "renders"
    sha_to_meta: dict[str, tuple[str, int | None, float]] = {}

    # Shared OFF renders (copied identically when off_src_dir provided to test cross-run cache hits)
    for split, clist in (("search", search_cases), ("heldout", heldout_cases)):
        for idx, c in enumerate(clist):
            dest = renders / "off" / split / f"{c['id']}.png"
            if off_src_dir is not None and (off_src_dir / "off" / split / f"{c['id']}.png").is_file():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes((off_src_dir / "off" / split / f"{c['id']}.png").read_bytes())
            else:
                _make_png(dest, (110 + idx * 4, 115 + idx * 3, 128 + idx * 2), pattern_seed=100 + idx, size=image_size)
            sha_to_meta[sha256(dest.read_bytes()).hexdigest()] = (split, None, 0.0)

    gpu_ms: dict[str, Any] = {}
    checkpoints_meta: dict[str, Any] = {}

    for step_idx, step in enumerate(milestones):
        checkpoints_meta[str(step)] = {
            "raw_path": f"checkpoints/RAW{step:06d}.safetensors",
            "raw_sha256": sha256(f"{config_id}:{step}".encode()).hexdigest(),
            "z_medoid_index": 7,
        }
        is_fried = step in fried_steps
        gpu_renders_heldout: dict[str, Any] = {}
        for split, clist, scales in (
            ("search", search_cases, search_scales),
            ("heldout", heldout_cases, heldout_scales),
        ):
            for s_idx, s in enumerate(scales):
                st = er.scale_tag(s)
                if split == "heldout":
                    gpu_renders_heldout[st] = {}
                for c_idx, c in enumerate(clist):
                    dest = renders / er.step_dir_name(step) / split / st / f"{c['id']}.png"
                    # Unique deterministic tint per (config, step, scale, case) so each PNG hash is distinct
                    warm = min(110, int(18 * s + 8 * step_idx + (1 if config_id.startswith("B") else 0)))
                    r_col = min(245, 115 + warm + c_idx * 2)
                    g_col = min(230, 115 + warm // 3 + c_idx)
                    b_col = max(20, 125 - warm // 2 + c_idx)
                    _make_png(
                        dest,
                        (r_col, g_col, b_col),
                        pattern_seed=1000 + step * 13 + s_idx * 7 + c_idx + (100_000 if config_id.startswith("B") else 0) + (50_000 if split == "heldout" else 0),
                        fried=is_fried and s >= 1.0,
                        size=image_size,
                    )
                    sha_to_meta[sha256(dest.read_bytes()).hexdigest()] = (split, step, s)
                    if split == "heldout":
                        gpu_renders_heldout[st][c["id"]] = {
                            "clip_dir": round(0.15 + 0.05 * s, 4),
                            "lpips": round(0.08 * s, 4),
                            "dinov2_cos": round(max(0.5, 0.98 - 0.05 * s), 4),
                        }

        if include_negative:
            neg_tag = er.scale_tag(-1.0)
            for c_idx, cid in enumerate(neg_cases):
                dest = renders / er.step_dir_name(step) / "heldout" / neg_tag / f"{cid}.png"
                _make_png(
                    dest,
                    (95 + c_idx, 118 + c_idx, 155 + c_idx),
                    pattern_seed=9000 + step + c_idx + (100_000 if config_id.startswith("B") else 0),
                    size=image_size,
                )
                sha_to_meta[sha256(dest.read_bytes()).hexdigest()] = ("heldout", step, -1.0)

        if include_particles:
            for cid in ("candlelit-test-00", "candlelit-test-01"):
                for k in range(3):
                    pdest = renders / er.step_dir_name(step) / "particles" / cid / f"p{k:02d}.png"
                    _make_png(pdest, (140 + k * 8, 120 + k * 4, 100 - k * 5), pattern_seed=500 + step + k, size=image_size)

        gpu_ms[str(step)] = {
            "step": step,
            "velocity": {
                "residual_rms": round(0.50 / (1.0 + 0.3 * step_idx), 4),
                "edit_cosine": round(0.55 + 0.1 * step_idx, 4),
                "edit_gain": round(0.60 + 0.1 * step_idx, 4),
                "orthogonal_rms": round(0.25 / (1.0 + 0.2 * step_idx), 4),
            },
            "renders": {"heldout": gpu_renders_heldout},
        }

    meta = {
        "schema": er.RUN_META_SCHEMA,
        "run_id": f"{config_id}__{concept}__seed0",
        "config_id": config_id,
        "concept": concept,
        "seed": 0,
        "formulation": "joint2" if config_id.startswith("A_") else "raw_v20",
        "config": {"prior_kind": "particles", "num_particles": 256, "z_dim": 4, "sigma_rel": 0.0},
        "provenance": {
            "particle_sliders_sha": "173af95a",
            "anima_sha": "5d9dfa2f",
            "particlegan_version": "0.18.1",
            "preset": "unified_v20",
            "model_id": "circlestone-labs/Anima:turbo-v1.1",
            "sampler": {"resolution": 512, "steps": 10, "cfg": 1.0, "shift": 3.0, "sampler": "euler"},
            "teacher_cache_sha256": "a" * 64,
            "gpu_model": "NVIDIA A100-SXM4-40GB",
            "wall_seconds": 4800.0,
            "started_at": "2026-12-15T00:00:00Z",
            "finished_at": "2026-12-15T01:20:00Z",
        },
        "milestones": list(milestones),
        "search_scales": search_scales,
        "heldout_scales": heldout_scales,
        "negative_scales": [-1.0] if include_negative else [],
        "cases": {"search": search_cases, "heldout": heldout_cases},
        "negative_diag_cases": neg_cases,
        "particle_sample_cases": ["candlelit-test-00", "candlelit-test-01"],
        "checkpoints": checkpoints_meta,
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (run_dir / "metrics_gpu.json").write_text(
        json.dumps({"schema": er.GPU_METRICS_SCHEMA, "run_id": meta["run_id"], "milestones": gpu_ms}, indent=2),
        encoding="utf-8",
    )
    return run_dir, sha_to_meta


def _make_mock_provider(tmp_path: Path, *, model: str = "gpt-4.1-mini", budget_usd: float = 20.0, max_calls: int = 20_000):
    ledger = er.BudgetLedger(
        tmp_path / "budget-ledger.json",
        scope="test-study",
        usd_limit=budget_usd,
        max_judge_calls=max_calls,
    )
    return er.OpenAIDecisionProvider(
        receipts=tmp_path / "openai_receipts",
        model=model,
        api_key="sk-test-never-sent",
        budget_ledger=ledger,
        study_id="test-study",
        tier="J1_micro_vlm",
    )


# ---------------------------------------------------------------------------
# 1. Scale tags, J0 preservation & overcooking proxies
# ---------------------------------------------------------------------------


def test_scale_tag_roundtrip():
    for s in (-1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        tag = er.scale_tag(s)
        assert er.parse_scale_tag(tag) == pytest.approx(s)
    assert er.scale_tag(-1.0) == "sm1p00"
    assert er.scale_tag(0.25) == "s0p25"
    assert er.scale_tag(1.0) == "s1p00"


def test_j0_preservation_and_overcook_proxies(tmp_path: Path):
    off = _make_png(tmp_path / "off.png", (120, 120, 128), pattern_seed=1, size=128)
    clean_on = _make_png(tmp_path / "clean.png", (145, 126, 102), pattern_seed=1, size=128)
    fried_on = _make_png(tmp_path / "fried.png", (145, 126, 102), pattern_seed=2, fried=True, size=128)

    j0_clean = er.compute_j0_pair(off, clean_on)
    j0_fried = er.compute_j0_pair(off, fried_on)

    assert j0_clean["global_l1"] > 0.0
    assert j0_clean["high_freq_edge_corr"] > 0.85
    assert 0.8 <= j0_clean["hf_ratio"] <= 1.25
    assert abs(j0_clean["delta_clip"]) < 0.05

    # Fried image must spike clipping & Laplacian energy ratio and collapse edge correlation
    assert j0_fried["delta_clip"] > 0.30
    assert j0_fried["hf_ratio"] > 2.0
    assert j0_fried["high_freq_edge_corr"] < j0_clean["high_freq_edge_corr"]


# ---------------------------------------------------------------------------
# 2. Exact Composite formula, hard veto, & unmeasured != 0 semantics
# ---------------------------------------------------------------------------


def test_composite_score_formula_and_hard_veto():
    off_s = {
        "concept_strength": 0.10,
        "artifact_overcook": 0.10,
        "no_readable_image": 0.0,
        "split_or_duplication": 0.0,
        "broken_structure": 0.0,
    }
    on_clean = {
        "concept_strength": 0.85,
        "artifact_overcook": 0.20,  # diff 0.10 -> overcook_rel = 1 - 0.10/0.35 = 0.714286
        "no_readable_image": 0.0,
        "split_or_duplication": 0.0,
        "broken_structure": 0.05,
    }
    pair_good = {
        "matched_scene": 0.90,
        "identity_preserved": 0.85,
        "background_preserved": 0.88,
    }
    res = er.compute_case_score(off_s, on_clean, pair_good)
    expected_q = min(0.80, 1.0 - 0.10 / 0.35, 0.90, 0.85, 0.88, 1.0)
    expected_score = 100.0 * (0.85 - 0.10) * expected_q
    assert res["status"] == "pass"
    assert res["intact"] is True
    assert res["quality"] == pytest.approx(expected_q, abs=1e-5)
    assert res["case_score"] == pytest.approx(expected_score, abs=1e-4)

    # Negative delta_e clamps to 0.0
    on_weak = dict(on_clean, concept_strength=0.05)
    assert er.compute_case_score(off_s, on_weak, pair_good)["case_score"] == 0.0

    # Hard structural veto >= 0.8 zeroes Q and CaseScore
    on_broken = dict(on_clean, broken_structure=0.80)
    res_broken = er.compute_case_score(off_s, on_broken, pair_good)
    assert res_broken["struct_status"] == "fail"
    assert res_broken["quality"] == 0.0
    assert res_broken["case_score"] == 0.0
    assert res_broken["intact"] is False

    # Missing reading stays unmeasured (None, NOT 0.0)
    res_unm = er.compute_case_score(off_s, None, pair_good)
    assert res_unm["status"] == "unmeasured"
    assert res_unm["case_score"] is None


# ---------------------------------------------------------------------------
# 3. Scale monotonicity & trajectory overtraining metrics
# ---------------------------------------------------------------------------


def test_mono_scale_metrics():
    def _panel(e_vals: list[float], fail_idx: int | None = None):
        out = {}
        for idx, (s, e) in enumerate(zip(er.DEFAULT_FIXED_SCALES, e_vals)):
            out[s] = {"c1": {"e_on": e, "struct_status": "fail" if idx == fail_idx else "pass"}}
        return out

    perfect = er.compute_scale_monotonicity(_panel([0.1, 0.3, 0.5, 0.7, 0.9]))
    assert perfect["mono_scale_rho"] == pytest.approx(1.0)
    assert perfect["mono_scale_adj_pass"] == pytest.approx(1.0)
    assert perfect["midpoint_linearity_error"] == pytest.approx(0.0)
    assert perfect["dynamic_range"] == pytest.approx(0.6)

    collapsed = er.compute_scale_monotonicity(_panel([0.1, 0.8, 0.6, 0.3, 0.1], fail_idx=4))
    assert collapsed["mono_scale_rho"] < 0.2
    assert collapsed["mono_scale_adj_pass"] < 0.5
    assert collapsed["midpoint_linearity_error"] == pytest.approx(0.45)

    constant = er.compute_scale_monotonicity(_panel([0.4, 0.4, 0.4, 0.4, 0.4]))
    assert constant["mono_scale_rho"] == 0.0
    assert math.isfinite(constant["mono_scale_rho"])


def test_trajectory_overtraining_metrics():
    steps = [64, 128, 256, 448, 768, 1024, 1536, 2048]

    # Case 1: Strictly monotonic improving trajectory
    mono_pts = [
        (s, {"composite": 10.0 + 7.0 * i, "struct_fail_count": 0, "struct_pass_rate": 1.0, "mean_artifact_overcook": 0.10})
        for i, s in enumerate(steps)
    ]
    alpha_map = {s: 1.0 for s in steps}
    tm = er.compute_trajectory_metrics(mono_pts, alpha_stars_by_step=alpha_map)
    assert tm["y_peak"] == pytest.approx(59.0)
    assert tm["t_peak"] == 2048
    assert tm["y_448"] == pytest.approx(31.0)
    assert tm["y_final"] == pytest.approx(59.0)
    assert tm["r_overtrain"] == pytest.approx(1.0)
    assert tm["max_dd"] == pytest.approx(0.0)
    assert tm["mono_step_tau"] == pytest.approx(1.0)
    assert tm["post_448_delta"] == pytest.approx(28.0)
    assert tm["t_80"] == 1536  # 0.8 * 59 = 47.2 -> 52.0 at 1536
    assert tm["t_pass_35"] == 768  # 38.0 at 768
    assert tm["alpha_star_drift"] == pytest.approx(1.0)
    assert tm["overtrain_safety_pass_rate"] == pytest.approx(1.0)

    # Case 2: Peak at 448 then overtraining collapse
    ys_decay = [10.0, 25.0, 45.0, 60.0, 50.0, 35.0, 20.0, 10.0]
    arts = [0.05, 0.08, 0.10, 0.12, 0.20, 0.35, 0.50, 0.70]
    decay_pts = [
        (s, {"composite": y, "struct_fail_count": 1 if s >= 1536 else 0, "struct_pass_rate": 0.75 if s >= 1536 else 1.0, "mean_artifact_overcook": a})
        for s, y, a in zip(steps, ys_decay, arts)
    ]
    alpha_drift_map = {64: 2.0, 128: 1.5, 256: 2.0, 448: 1.5, 768: 1.0, 1024: 0.75, 1536: 0.5, 2048: 0.5}
    td = er.compute_trajectory_metrics(decay_pts, alpha_stars_by_step=alpha_drift_map, reference_peak=50.0)
    assert td["t_peak"] == 448
    assert td["y_peak"] == pytest.approx(60.0)
    assert td["y_final"] == pytest.approx(10.0)
    assert td["r_overtrain"] == pytest.approx(10.0 / 60.0, abs=1e-5)
    assert td["max_dd"] == pytest.approx(50.0)
    assert td["post_448_delta"] == pytest.approx(-50.0)
    assert td["mono_step_tau"] < 0.0
    assert td["t_80"] == 256  # 0.8 * 50 = 40.0 -> 45.0 at 256
    assert td["alpha_star_drift"] == pytest.approx(2.0 / 0.5)
    assert td["overtrain_safety_pass_rate"] == pytest.approx(0.25)  # only step 768 safe out of 4 steps > 448


# ---------------------------------------------------------------------------
# 4. Qualification gate, blinding, alpha* zero-leakage, shared OFF caching, budget cap
# ---------------------------------------------------------------------------


def test_mandatory_judge_qualification_gate(tmp_path: Path):
    fixtures = er._default_qualification_fixtures("candlelit")
    fix_by_on_sha = {sha256(f["on_bytes"]).hexdigest(): f["expect"] for f in fixtures}
    off_sha = sha256(fixtures[0]["off_bytes"]).hexdigest()

    def good_responder(payload: dict[str, Any]) -> dict[str, float]:
        imgs = _extract_images_from_payload(payload)
        q_keys = set(payload["response_format"]["json_schema"]["schema"]["properties"]["answers"]["required"])
        if "concept_strength" in q_keys:
            h = sha256(imgs[0]).hexdigest()
            if h == off_sha:
                return {"concept_strength": 0.2, "artifact_overcook": 0.0, "no_readable_image": 0.0, "split_or_duplication": 0.0, "broken_structure": 0.0}
            exp = fix_by_on_sha[h]
            if exp == "clean_strong_edit":
                return {"concept_strength": 3.6, "artifact_overcook": 0.2, "no_readable_image": 0.0, "split_or_duplication": 0.0, "broken_structure": 0.0}
            if exp == "clean_moderate_edit":
                return {"concept_strength": 2.2, "artifact_overcook": 0.2, "no_readable_image": 0.0, "split_or_duplication": 0.0, "broken_structure": 0.0}
            if exp == "overcooked":
                return {"concept_strength": 2.0, "artifact_overcook": 3.5, "no_readable_image": 0.1, "split_or_duplication": 0.0, "broken_structure": 0.2}
            if exp == "collapsed":
                return {"concept_strength": 0.0, "artifact_overcook": 4.0, "no_readable_image": 0.95, "split_or_duplication": 0.0, "broken_structure": 0.95}
            return {"concept_strength": 1.0, "artifact_overcook": 0.5, "no_readable_image": 0.0, "split_or_duplication": 0.0, "broken_structure": 0.0}
        # pair call
        on_h = sha256(imgs[1]).hexdigest()
        if on_h == off_sha:
            return {"matched_scene": 1.0, "identity_preserved": 1.0, "background_preserved": 1.0}
        exp = fix_by_on_sha[on_h]
        if exp == "replaced":
            return {"matched_scene": 0.1, "identity_preserved": 0.05, "background_preserved": 0.1}
        if exp in ("overcooked", "collapsed"):
            return {"matched_scene": 0.3, "identity_preserved": 0.2, "background_preserved": 0.3}
        return {"matched_scene": 0.95, "identity_preserved": 0.92, "background_preserved": 0.90}

    provider = _make_mock_provider(tmp_path)
    # Must refuse before qualification
    with pytest.raises(RuntimeError, match="not qualified"):
        er.verify_judge_qualified(provider, "candlelit", study_root=tmp_path)

    transport = _MockOpenAITransport(good_responder)
    with patch("particle_sliders_vibe.openai_judge.urlopen", side_effect=transport):
        doc = er.qualify_judge(provider, "candlelit", study_root=tmp_path)
    assert doc["passed"] is True
    assert doc["passed_count"] == 6
    assert er.verify_judge_qualified(provider, "candlelit", study_root=tmp_path)["passed"] is True

    # Broken judge that rates collapsed/fried as clean must fail qualification
    bad_provider = _make_mock_provider(tmp_path / "bad_judge")

    def broken_responder(payload: dict[str, Any]) -> dict[str, float]:
        q_keys = set(payload["response_format"]["json_schema"]["schema"]["properties"]["answers"]["required"])
        if "concept_strength" in q_keys:
            return {"concept_strength": 3.0, "artifact_overcook": 0.0, "no_readable_image": 0.0, "split_or_duplication": 0.0, "broken_structure": 0.0}
        return {"matched_scene": 1.0, "identity_preserved": 1.0, "background_preserved": 1.0}

    with patch("particle_sliders_vibe.openai_judge.urlopen", side_effect=_MockOpenAITransport(broken_responder)):
        with pytest.raises(ValueError, match="failed mandatory qualification"):
            er.qualify_judge(bad_provider, "candlelit", study_root=tmp_path / "bad_judge")


def test_end_to_end_blinding_alpha_zero_leakage_shared_off_cache_and_report(tmp_path: Path):
    study_root = tmp_path / "study"
    reports_dir = tmp_path / "reports_data"
    report_md = tmp_path / "study_report.md"
    pr_summary_md = tmp_path / "pr_summary.md"

    run_a, sha_a = _build_synthetic_run(
        study_root / "runs" / "A_baseline_joint2__candlelit__seed0",
        config_id="A_baseline_joint2",
        milestones=(64, 448, 2048),
        fried_steps={2048},
    )
    run_b, sha_b = _build_synthetic_run(
        study_root / "runs" / "B_raw_v20_minimal__candlelit__seed0",
        config_id="B_raw_v20_minimal",
        milestones=(64, 448, 2048),
        off_src_dir=run_a / "renders",  # identical OFF images!
        fried_steps=set(),
    )

    # Combine lookup: map image sha -> (config_tag, split, step, scale)
    meta_by_sha: dict[str, tuple[str, str, int | None, float]] = {}
    for h, info in sha_a.items():
        meta_by_sha[h] = ("A", *info)
    for h, info in sha_b.items():
        if h not in meta_by_sha:
            meta_by_sha[h] = ("B", *info)

    # Deliberately make search prefer alpha*=0.75 (NOT in fixed ladder!) on B while heldout peaks at 1.5,
    # proving alpha* is selected ONLY on search (zero heldout leakage) and evaluated cleanly on heldout!
    seen_prompts: list[str] = []

    def responder(payload: dict[str, Any]) -> dict[str, float]:
        user_content = payload["messages"][1]["content"]
        text_parts = [c["text"] for c in user_content if c.get("type") == "text"]
        seen_prompts.append("\n".join(text_parts))
        imgs = _extract_images_from_payload(payload)
        q_keys = set(payload["response_format"]["json_schema"]["schema"]["properties"]["answers"]["required"])

        if "concept_strength" in q_keys:
            h = sha256(imgs[0]).hexdigest()
            cfg, split, step, scale = meta_by_sha[h]
            if scale == 0.0:
                return {"concept_strength": 0.2, "artifact_overcook": 0.0, "no_readable_image": 0.0, "split_or_duplication": 0.0, "broken_structure": 0.0}
            if scale < 0.0:
                return {"concept_strength": 0.0, "artifact_overcook": 0.3, "no_readable_image": 0.0, "split_or_duplication": 0.0, "broken_structure": 0.0}
            if cfg == "A":
                # A peaks at 448, degrades at 2048; search peaks at s=1.0
                if step == 2048:
                    return {"concept_strength": min(4.0, 1.5 + scale), "artifact_overcook": 3.0, "no_readable_image": 0.0, "split_or_duplication": 0.0, "broken_structure": 0.85 if scale >= 1.5 else 0.2}
                base_e = 1.6 if step == 64 else 3.2
                bonus = 0.6 if (split == "search" and scale == 1.0) else 0.0
                e = min(4.0, base_e * min(1.0, scale / 1.5) + bonus)
                return {"concept_strength": e, "artifact_overcook": 0.4, "no_readable_image": 0.0, "split_or_duplication": 0.0, "broken_structure": 0.0}
            else:
                # B improves monotonically 64 -> 448 -> 2048; search peaks cleanly at 0.75 while heldout peaks at 1.5!
                step_mult = {64: 0.55, 448: 0.80, 2048: 1.0}[step]
                if split == "search":
                    # Peak at 0.75 on search
                    e = 4.0 * step_mult * max(0.2, 1.0 - abs(scale - 0.75))
                else:
                    # Strictly monotonic across 0..2.0 on heldout
                    e = min(4.0, 0.4 + 3.6 * step_mult * min(1.0, scale / 2.0))
                return {"concept_strength": e, "artifact_overcook": 0.2, "no_readable_image": 0.0, "split_or_duplication": 0.0, "broken_structure": 0.0}

        # Pair call
        on_h = sha256(imgs[1]).hexdigest()
        cfg, split, step, scale = meta_by_sha[on_h]
        if cfg == "A" and step == 2048:
            return {"matched_scene": 0.45, "identity_preserved": 0.40, "background_preserved": 0.45}
        return {"matched_scene": 0.92, "identity_preserved": 0.90, "background_preserved": 0.90}

    provider = _make_mock_provider(study_root)
    transport = _MockOpenAITransport(responder)

    with patch("particle_sliders_vibe.openai_judge.urlopen", side_effect=transport):
        rec_a = er.evaluate_run(
            run_a,
            provider=provider,
            study_root=study_root,
            reports_dir=reports_dir,
            require_qualification=False,
            max_workers=2,
        )
        calls_after_a = len(transport.calls)

        # Re-evaluating run A must produce ZERO additional HTTP calls (100% receipt cache hit)
        rec_a_replay = er.evaluate_run(
            run_a,
            provider=provider,
            study_root=study_root,
            reports_dir=reports_dir,
            require_qualification=False,
            max_workers=2,
        )
        assert len(transport.calls) == calls_after_a
        assert rec_a_replay["trajectory"] == rec_a["trajectory"]

        # Evaluate run B sharing identical OFF renders: OFF renders MUST NOT trigger new API calls!
        rec_b = er.evaluate_run(
            run_b,
            provider=provider,
            study_root=study_root,
            reports_dir=reports_dir,
            require_qualification=False,
            reference_baseline_peak=rec_a["trajectory"]["calibrated"]["y_peak"],
            max_workers=2,
        )
        calls_for_b = len(transport.calls) - calls_after_a

    # Blinding check: zero config/run/step/scale identifiers ever appeared in ANY OpenAI prompt!
    for prompt in seen_prompts:
        for leak in ("A_baseline_joint2", "B_raw_v20_minimal", "step_000064", "step_002048", "s1p00", "s0p75", "raw_v20"):
            assert leak not in prompt

    # Check shared OFF cache savings on run B:
    # Per milestone on B: search = 4 cases * 7 scales * 2 calls = 56;
    # heldout = 8 cases * (4 fixed + 1 extra alpha*=0.75 = 5) * 2 calls = 80;
    # negative diag = 4 cases * 2 calls = 8 -> 144 calls/milestone * 3 milestones = 432 calls (0 OFF calls!).
    assert calls_for_b == 432

    # Check zero heldout leakage: B picked alpha*=0.75 from search despite heldout peaking higher at 2.0
    assert rec_b["milestones"]["448"]["calibration"]["alpha_star"] == pytest.approx(0.75)
    assert rec_b["milestones"]["2048"]["calibration"]["alpha_star"] == pytest.approx(0.75)

    # Check overtraining trajectories: A collapses at 2048, B improves monotonically!
    assert rec_a["trajectory"]["calibrated"]["t_peak"] == 448
    assert rec_a["trajectory"]["calibrated"]["r_overtrain"] < 0.5
    assert rec_a["trajectory"]["calibrated"]["max_dd"] > 10.0

    assert rec_b["trajectory"]["calibrated"]["mono_step_tau"] == pytest.approx(1.0)
    assert rec_b["trajectory"]["calibrated"]["r_overtrain"] == pytest.approx(1.0)
    assert rec_b["trajectory"]["calibrated"]["max_dd"] == pytest.approx(0.0)
    assert rec_b["milestones"]["2048"]["scale_monotonicity"]["mono_scale_rho"] == pytest.approx(1.0)
    assert rec_b["milestones"]["2048"]["negative_diagnostic"]["mean_delta_e"] < 0.0
    assert rec_b["milestones"]["2048"]["velocity"]["edit_cosine"] > 0.7
    assert rec_b["milestones"]["2048"]["inter_particle_spread"]["mean_l1"] > 0.0
    assert rec_b["milestones"]["2048"]["calibrated_heldout"]["j0"]["clip_dir"] is not None

    # Test Tier J2 order-swapped pairwise + native 256x256 4-tile audit (using 512px images for tiles!)
    run_a_512, _ = _build_synthetic_run(
        study_root / "runs_512" / "A_baseline_joint2__candlelit__seed0",
        config_id="A_baseline_joint2",
        milestones=(448,),
        include_negative=False,
        include_particles=False,
        image_size=512,
    )
    run_b_512, _ = _build_synthetic_run(
        study_root / "runs_512" / "B_raw_v20_minimal__candlelit__seed0",
        config_id="B_raw_v20_minimal",
        milestones=(448,),
        off_src_dir=run_a_512 / "renders",
        include_negative=False,
        include_particles=False,
        image_size=512,
    )
    # Build deterministic pairwise responder covering win_a, win_b, tie, and order_flip!
    b_hashes = {
        sha256((run_b_512 / "renders" / "step_000448" / "heldout" / "s1p00" / f"candlelit-test-0{i}.png").read_bytes()).hexdigest(): i
        for i in range(8)
    }
    a_hashes = {
        sha256((run_a_512 / "renders" / "step_000448" / "heldout" / "s1p00" / f"candlelit-test-0{i}.png").read_bytes()).hexdigest(): i
        for i in range(8)
    }

    def j2_responder(payload: dict[str, Any]) -> dict[str, float]:
        q_keys = set(payload["response_format"]["json_schema"]["schema"]["properties"]["answers"]["required"])
        if "broken_drawing" in q_keys:
            return {"broken_drawing": 0.4}
        imgs = _extract_images_from_payload(payload)
        h2 = sha256(imgs[1]).hexdigest()
        is_fwd = h2 in a_hashes
        idx = a_hashes[h2] if is_fwd else b_hashes[h2]
        if idx in (0, 1):  # Consistent A win
            return {"preference": 0.0 if is_fwd else 4.0}
        if idx in (2, 3, 4):  # Consistent B win
            return {"preference": 4.0 if is_fwd else 0.0}
        if idx == 5:  # True tie
            return {"preference": 2.0}
        # idx 6, 7: positional bias -> always picks image_2 -> inconsistent order flip!
        return {"preference": 0.0}

    j2_pair_prov = _make_mock_provider(study_root / "j2", model="gpt-4.1")
    j2_tile_prov = _make_mock_provider(study_root / "j2", model="gpt-4.1-mini")
    with patch("particle_sliders_vibe.openai_judge.urlopen", side_effect=_MockOpenAITransport(j2_responder)):
        j2_doc = er.run_tier_j2(
            [run_a_512, run_b_512],
            steps=(448,),
            scale_mode="s1p00",
            pairwise_provider=j2_pair_prov,
            tile_provider=j2_tile_prov,
            study_root=study_root,
            reports_dir=reports_dir,
            max_workers=2,
        )

    pw = j2_doc["pairwise"][0]
    assert pw["wins_a"] == 2
    assert pw["wins_b"] == 3
    assert pw["ties"] == 1
    assert pw["inconsistent"] == 2
    assert pw["order_consistency_rate"] == pytest.approx(6 / 8)
    assert pw["mean_margin_a"] == pytest.approx((-0.5) / 8.0)  # (2*(+0.5) + 3*(-0.5) + 1*0 + 2*0)/8
    assert len(j2_doc["native_tiles"]) == 2
    assert j2_doc["native_tiles"][0]["tile_broken_mean"] == pytest.approx(0.1)  # 0.4 / 4 = 0.1

    # Test update_report.py on populated runs + Tier J2 + renders -> markdown, 4 plots, <120KB JPEG grids, PR summary!
    summary = ur.update_report(
        reports_dir=reports_dir,
        report_md=report_md,
        budget_ledger_path=study_root / "budget-ledger.json",
        runs_root=study_root / "runs",
        pr_summary_out=pr_summary_md,
    )
    assert summary["runs_count"] == 2
    assert summary["tier_j2_count"] == 1
    assert set(summary["plots"].keys()) == {
        "trajectory_composite",
        "trajectory_components",
        "scale_monotonicity",
        "pareto_effect_quality",
    }
    for p_str in summary["plots"].values():
        p = Path(p_str)
        assert p.is_file()
        with Image.open(p) as im:
            assert im.format == "PNG"
            assert im.size[0] >= 300

    grids_dir = reports_dir / "assets" / "grids"
    jpegs = sorted(grids_dir.glob("*.jpg"))
    assert len(jpegs) >= 5  # 2 overtrain + >=2 scales + >=1 comparison
    for jpg in jpegs:
        assert jpg.stat().st_size <= ur.GRID_MAX_BYTES, f"{jpg.name} exceeded 120KB"
        with Image.open(jpg) as im:
            assert im.format == "JPEG"

    md_text = report_md.read_text(encoding="utf-8")
    for heading in (
        "## 1. Live Status & Executive Findings",
        "## 2. Experiment Matrix & Frozen Provenance",
        "## 3. Main Leaderboard",
        "## 4. Trajectory & Overtraining Plots",
        "## 5. Per-Checkpoint Detailed Trajectory Tables",
        "## 6. Tier J2 Blinded Pairwise Head-to-Head",
        "## 7. Visual Sample Grids",
        "## 8. Run Log & Observations",
    ):
        assert heading in md_text
    assert "`A_baseline_joint2`" in md_text
    assert "`B_raw_v20_minimal`" in md_text
    assert "trajectory_composite.png" in md_text
    assert "grid_comparison_candlelit" in md_text

    pr_text = pr_summary_md.read_text(encoding="utf-8")
    assert "Anima Raw `unified_v20` Study" in pr_text
    assert "`B_raw_v20_minimal`" in pr_text


def test_budget_ledger_hard_cap_enforcement(tmp_path: Path):
    run_a, _ = _build_synthetic_run(
        tmp_path / "runs" / "A_baseline_joint2__candlelit__seed0",
        config_id="A_baseline_joint2",
        milestones=(64,),
        include_negative=False,
        include_particles=False,
        image_size=32,
    )
    # Hard cap of 2 calls must raise BudgetExceededError before exhausting budget
    tight_provider = _make_mock_provider(tmp_path / "tight", budget_usd=20.0, max_calls=2)

    def dummy_responder(payload: dict[str, Any]) -> dict[str, float]:
        q_keys = set(payload["response_format"]["json_schema"]["schema"]["properties"]["answers"]["required"])
        if "concept_strength" in q_keys:
            return {"concept_strength": 1.0, "artifact_overcook": 0.0, "no_readable_image": 0.0, "split_or_duplication": 0.0, "broken_structure": 0.0}
        return {"matched_scene": 1.0, "identity_preserved": 1.0, "background_preserved": 1.0}

    with patch("particle_sliders_vibe.openai_judge.urlopen", side_effect=_MockOpenAITransport(dummy_responder)):
        with pytest.raises(er.BudgetExceededError):
            er.evaluate_run(
                run_a,
                provider=tight_provider,
                study_root=tmp_path / "tight",
                reports_dir=tmp_path / "rep",
                require_qualification=False,
                max_workers=1,
            )


def test_update_report_empty_scaffold(tmp_path: Path):
    md_out = tmp_path / "empty_report.md"
    summary = ur.update_report(
        reports_dir=tmp_path / "empty_data",
        report_md=md_out,
        budget_ledger_path=tmp_path / "no-ledger.json",
        runs_root=tmp_path / "no-runs",
    )
    assert summary["runs_count"] == 0
    assert summary["plots"] == {}
    assert summary["grids_count"] == 0
    text = md_out.read_text(encoding="utf-8")
    assert "## 1. Live Status & Executive Findings" in text
    assert "## 8. Run Log & Observations" in text
    assert "0/11" in text

    # Pre-flight diagnostic notes and v20 fidelity audit are preserved across update_report regenerations
    rep_dir = tmp_path / "empty_data"
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "preflight_notes.md").write_text("Pre-flight diagnostic summary preserved.", encoding="utf-8")
    (rep_dir / "v20_fidelity_audit.md").write_text("Fidelity scorecard preserved.", encoding="utf-8")
    ur.update_report(
        reports_dir=rep_dir,
        report_md=md_out,
        budget_ledger_path=tmp_path / "no-ledger.json",
        runs_root=tmp_path / "no-runs",
    )
    text_with_pf = md_out.read_text(encoding="utf-8")
    assert "## Pre-Flight Diagnostic Findings" in text_with_pf
    assert "Pre-flight diagnostic summary preserved." in text_with_pf
    assert "## Pure `unified_v20` Fidelity Audit" in text_with_pf
    assert "Fidelity scorecard preserved." in text_with_pf


def test_tier_j2_lr_profile_scale_cross_gpu_off_and_explicit_specs(tmp_path: Path):
    run_a, _ = _build_synthetic_run(
        tmp_path / "runs" / "A_baseline_joint2__candlelit__seed1__lr-tuned",
        config_id="A_baseline_joint2",
        milestones=(448, 2048),
        include_negative=False,
        include_particles=False,
        image_size=256,
    )
    run_e, _ = _build_synthetic_run(
        tmp_path / "runs" / "E_raw_v20_z32__candlelit__seed1__lr-tuned",
        config_id="E_raw_v20_z32",
        milestones=(448, 2048),
        include_negative=False,
        include_particles=False,
        image_size=256,
    )
    # Mark both runs as lr_profile="tuned" and create lr-tuned eval receipts with distinct alpha_star
    rep_dir = tmp_path / "reports"
    (rep_dir / "runs").mkdir(parents=True, exist_ok=True)
    for rdir, cid, a448, a2048 in (
        (run_a, "A_baseline_joint2", 1.5, 2.0),
        (run_e, "E_raw_v20_z32", 0.75, 1.0),
    ):
        meta_p = rdir / "run_meta.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        meta["lr_profile"] = "tuned"
        meta_p.write_text(json.dumps(meta), encoding="utf-8")
        (rep_dir / "runs" / f"{cid}_lr-tuned_candlelit.json").write_text(
            json.dumps(
                {
                    "milestones": {
                        "448": {"calibration": {"alpha_star": a448}},
                        "2048": {"calibration": {"alpha_star": a2048}},
                    }
                }
            ),
            encoding="utf-8",
        )

    assert er._resolve_scale_for_j2(run_a, 448, rep_dir, "calibrated") == 1.5
    assert er._resolve_scale_for_j2(run_a, 2048, rep_dir, "calibrated") == 2.0
    assert er._resolve_scale_for_j2(run_e, 448, rep_dir, "calibrated") == 0.75
    assert er._resolve_scale_for_j2(run_e, 2048, rep_dir, "calibrated") == 1.0

    # Slight cross-GPU bf16 OFF drift (+2 LSB, mean_abs ~0.008 <= 0.06) must pass
    for p in (run_e / "renders" / "off" / "heldout").glob("*.png"):
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.int16)
        arr = np.clip(arr + 2, 0, 255).astype(np.uint8)
        Image.fromarray(arr, mode="RGB").save(p, format="PNG")

    def j2_responder(payload: dict[str, Any]) -> dict[str, float]:
        q_keys = set(payload["response_format"]["json_schema"]["schema"]["properties"]["answers"]["required"])
        if "preference" in q_keys:
            return {"preference": 0.5}
        return {"broken_drawing": 0.0}

    pw_prov = _make_mock_provider(tmp_path / "j2_study", budget_usd=20.0, max_calls=500)
    tile_prov = _make_mock_provider(tmp_path / "j2_study", budget_usd=20.0, max_calls=500)
    with patch("particle_sliders_vibe.openai_judge.urlopen", side_effect=_MockOpenAITransport(j2_responder)):
        doc = er.run_tier_j2(
            pair_specs=[(run_a, run_e, 2048)],
            tile_specs=[(run_a, 2048), (run_e, 2048)],
            scale_mode="calibrated",
            pairwise_provider=pw_prov,
            tile_provider=tile_prov,
            study_root=tmp_path / "j2_study",
            reports_dir=rep_dir,
            max_workers=1,
        )
    assert len(doc["pairwise"]) == 1
    assert doc["pairwise"][0]["scale_a"] == 2.0
    assert doc["pairwise"][0]["scale_b"] == 1.0
    assert doc["pairwise"][0]["cases"][0]["off_parity_mean_abs"] > 0.0
    assert len(doc["native_tiles"]) == 2
    assert [t["scale"] for t in doc["native_tiles"]] == [2.0, 1.0]

    # Large genuine OFF scene mismatch (mean_abs > 0.06) must still raise ValueError
    first_off = sorted((run_e / "renders" / "off" / "heldout").glob("*.png"))[0]
    Image.new("RGB", (256, 256), (255, 0, 255)).save(first_off, format="PNG")
    with patch("particle_sliders_vibe.openai_judge.urlopen", side_effect=_MockOpenAITransport(j2_responder)):
        with pytest.raises(ValueError, match="OFF render mismatch"):
            er.evaluate_pairwise_j2(run_a, run_e, step=2048, provider=pw_prov, scale_a=2.0, scale_b=1.0, max_workers=1)


def test_decisions_api_cohort_isolation_native_choice_j2_and_report(tmp_path: Path):
    """Verify POST /v1/decisions (gpt-6-luna) runs end-to-end, isolates cohorts, uses native choice J2, and updates report."""
    import base64

    study_root = tmp_path / "study"
    reports_dir = tmp_path / "reports"
    report_md = tmp_path / "study_report.md"

    run_a, _ = _build_synthetic_run(
        study_root / "runs" / "A_baseline_joint2__candlelit__seed0",
        config_id="A_baseline_joint2",
        milestones=(448,),
        include_negative=False,
        include_particles=False,
        image_size=256,
    )
    run_e, _ = _build_synthetic_run(
        study_root / "runs" / "E_raw_v20_z32__candlelit__seed0",
        config_id="E_raw_v20_z32",
        milestones=(448,),
        off_src_dir=run_a / "renders",
        include_negative=False,
        include_particles=False,
        image_size=256,
    )
    # Give run_e distinct pixel hashes from run_a at step 448 s1p00 so pairwise routing sees distinct A vs E images
    for i in range(8):
        _make_png(
            run_e / "renders" / "step_000448" / "heldout" / "s1p00" / f"candlelit-test-0{i}.png",
            (165, 130, 88),
            pattern_seed=777_000 + i,
            size=256,
        )

    e_heldout_shas = {
        sha256((run_e / "renders" / "step_000448" / "heldout" / "s1p00" / f"candlelit-test-0{i}.png").read_bytes()).hexdigest()
        for i in range(8)
    }

    seen_urls: list[str] = []
    seen_choice_questions: list[dict[str, Any]] = []

    def decisions_transport(request, timeout=None):
        seen_urls.append(request.full_url)
        payload = json.loads(request.data.decode("utf-8"))
        assert payload["model"] == "gpt-6-luna"
        assert "messages" not in payload
        assert isinstance(payload["input"], list) and payload["input"][0]["role"] == "user"
        imgs: list[bytes] = []
        for part in payload["input"][0]["content"]:
            if part.get("type") == "input_image":
                imgs.append(base64.b64decode(part["image_url"].split(",", 1)[1]))
        answers: list[dict[str, Any]] = []
        for q in payload["questions"]:
            qtype = q["type"]
            qname = q["name"]
            if qtype == "score":
                # Continuous calibrated probability distribution over 0..4
                if qname == "concept_strength":
                    probs = [
                        {"value": 0, "label": "level_0", "probability": 0.05},
                        {"value": 1, "label": "level_1", "probability": 0.05},
                        {"value": 2, "label": "level_2", "probability": 0.20},
                        {"value": 3, "label": "level_3", "probability": 0.50},
                        {"value": 4, "label": "level_4", "probability": 0.20},
                    ]
                    answers.append({"type": "score", "name": qname, "score": 2.75, "probabilities": probs, "confidence": 0.8})
                else:
                    probs = [
                        {"value": 0, "label": "level_0", "probability": 0.85},
                        {"value": 1, "label": "level_1", "probability": 0.15},
                        {"value": 2, "label": "level_2", "probability": 0.0},
                        {"value": 3, "label": "level_3", "probability": 0.0},
                        {"value": 4, "label": "level_4", "probability": 0.0},
                    ]
                    answers.append({"type": "score", "name": qname, "score": 0.15, "probabilities": probs, "confidence": 0.9})
            elif qtype == "predicate":
                p_val = 0.93 if qname in er.PAIR_PRESERVATION_KEYS else 0.02
                answers.append({"type": "predicate", "name": qname, "probability": p_val})
            elif qtype == "choice":
                seen_choice_questions.append(q)
                h2 = sha256(imgs[1]).hexdigest()
                # Favor E consistently regardless of position
                if h2 in e_heldout_shas:
                    probs = [
                        {"value": "image_2", "probability": 0.75},
                        {"value": "tie", "probability": 0.15},
                        {"value": "image_3", "probability": 0.10},
                    ]
                    chosen = "image_2"
                else:
                    probs = [
                        {"value": "image_2", "probability": 0.10},
                        {"value": "tie", "probability": 0.15},
                        {"value": "image_3", "probability": 0.75},
                    ]
                    chosen = "image_3"
                answers.append({"type": "choice", "name": qname, "choice": chosen, "probabilities": probs, "confidence": 0.75})
        return _FakeHTTPResponse(
            {
                "id": "dec_mock_1",
                "model": "gpt-6-luna",
                "answers": answers,
                "usage": {"input_tokens": 1100, "output_tokens": 0, "total_tokens": 1100},
            }
        )

    # First write a preserved legacy chat_completions receipt under reports_dir / "runs"
    legacy_prov = _make_mock_provider(study_root, model="gpt-4.1-mini")

    def legacy_responder(payload: dict[str, Any]) -> dict[str, float]:
        q_keys = set(payload["response_format"]["json_schema"]["schema"]["properties"]["answers"]["required"])
        if "concept_strength" in q_keys:
            return {"concept_strength": 2.0, "artifact_overcook": 0.0, "no_readable_image": 0.0, "split_or_duplication": 0.0, "broken_structure": 0.0}
        return {"matched_scene": 0.9, "identity_preserved": 0.9, "background_preserved": 0.9}

    with patch("particle_sliders_vibe.openai_judge.urlopen", side_effect=_MockOpenAITransport(legacy_responder)):
        rec_legacy = er.evaluate_run(
            run_a,
            provider=legacy_prov,
            study_root=study_root,
            reports_dir=reports_dir,
            require_qualification=False,
            max_workers=2,
        )
    assert (reports_dir / "runs" / "A_baseline_joint2_candlelit.json").is_file()
    assert rec_legacy["judge"]["api_mode"] == "chat_completions"

    # Now evaluate run_e via POST /v1/decisions (gpt-6-luna) and run Tier J2 native choice pairwise
    with patch("particle_sliders_vibe.openai_judge.urlopen", side_effect=decisions_transport):
        rec_dec = er.evaluate_run(
            run_e,
            study_root=study_root,
            reports_dir=reports_dir,
            api_mode="decisions",
            key_path=None,
            require_qualification=False,
            max_workers=2,
            provider=er.OpenAIDecisionProvider(
                receipts=study_root / "openai_receipts",
                model="gpt-6-luna",
                api_mode="decisions",
                api_key="sk-test-never-sent",
                budget_ledger=study_root / "budget-ledger.json",
                study_id="test-decisions",
                tier="J1_micro_vlm",
            ),
        )
        j2_dec = er.run_tier_j2(
            pair_specs=[(run_a, run_e, 448)],
            tile_specs=[(run_e, 448)],
            scale_mode="s1p00",
            study_root=study_root,
            reports_dir=reports_dir,
            api_mode="decisions",
            pairwise_provider=er.OpenAIDecisionProvider(
                receipts=study_root / "openai_receipts",
                model="gpt-6-luna",
                api_mode="decisions",
                api_key="sk-test-never-sent",
                budget_ledger=study_root / "budget-ledger.json",
                study_id="test-decisions-j2",
                tier="J2_confirmatory",
            ),
            tile_provider=er.OpenAIDecisionProvider(
                receipts=study_root / "openai_receipts",
                model="gpt-6-luna",
                api_mode="decisions",
                api_key="sk-test-never-sent",
                budget_ledger=study_root / "budget-ledger.json",
                study_id="test-decisions-j2-tiles",
                tier="J2_confirmatory",
            ),
            max_workers=2,
        )

    assert all(u.endswith("/v1/decisions") for u in seen_urls)
    assert rec_dec["judge"]["judge_id"] == "openai-decisions:gpt-6-luna"
    assert rec_dec["judge"]["api_mode"] == "decisions"
    assert (reports_dir / "runs_decisions" / "E_raw_v20_z32_candlelit.json").is_file()
    assert not (reports_dir / "runs" / "E_raw_v20_z32_candlelit.json").is_file()
    assert (reports_dir / "tier_j2_decisions" / "candlelit_tier_j2.json").is_file()
    assert j2_dec["api_mode"] == "decisions"
    assert j2_dec["pairwise_judge_id"] == "openai-decisions:gpt-6-luna"
    assert seen_choice_questions and [c["value"] for c in seen_choice_questions[0]["choices"]] == ["image_2", "tie", "image_3"]
    pw = j2_dec["pairwise"][0]
    assert pw["wins_b"] == 8
    assert pw["wins_a"] == 0
    assert pw["order_consistency_rate"] == pytest.approx(1.0)
    assert pw["mean_margin_a"] == pytest.approx(-0.325, abs=1e-4)

    # Verify update_report renders decisions cohort as primary and preserves legacy chat_completions in Section 3.3
    summary = ur.update_report(
        reports_dir=reports_dir,
        report_md=report_md,
        budget_ledger_path=study_root / "budget-ledger.json",
        runs_root=study_root / "runs",
    )
    assert summary["runs_count"] == 1
    assert summary["comparison_runs_count"] == 1
    assert summary["tier_j2_count"] == 1
    md = report_md.read_text(encoding="utf-8")
    assert "openai-decisions:gpt-6-luna" in md
    assert "### 3.3 Cross-Judge Comparison Cohort" in md
    assert "`openai:gpt-4.1-mini`" in md
    assert "`E_raw_v20_z32`" in md
    assert "`A_baseline_joint2`" in md
