"""Unit tests for Vibe subtle preservation questions/Reader and $0 Tier J0 diagnostics.

All tests are strictly CPU-only, hermetic, and mock any HTTP judge transport with
fake temporary keys in tmp_path.
"""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from particle_sliders_vibe import image_judge, image_questions, openai_judge, preservation_j0
from particle_sliders_vibe.image_run import pin
from particle_sliders_vibe.preservation_j0 import (
    DEFAULT_J0_THRESHOLDS,
    J0_SCHEMA,
    evaluate_j0_preservation,
    validate_blinded_inputs,
)

FAKE_KEY = "sk-test-vibe-j0-never-leak-88888"
VIBE_SRC = Path(__file__).resolve().parents[1] / "src"


def _make_scene_with_sign(
    size: tuple[int, int] = (128, 128),
    *,
    bg_color: tuple[int, int, int] = (115, 120, 130),
    subject_color: tuple[int, int, int] = (70, 110, 190),
    corrupt_sign: bool = False,
    blur_sign: bool = False,
    bg_tint: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    """Create a deterministic synthetic RGB scene with background, crisp sign patch, and center subject."""
    w, h = size
    bg = tuple(max(0, min(255, bg_color[c] + bg_tint[c])) for c in range(3))
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # Subtle large-scale low-frequency gradient across background so palette std is non-trivial.
    px = img.load()
    for y in range(h):
        delta = int((y / max(1, h - 1)) * 20) - 10
        for x in range(w):
            r, g, b = bg
            px[x, y] = (
                max(0, min(255, r + delta)),
                max(0, min(255, g + delta)),
                max(0, min(255, b + delta)),
            )

    # Crisp high-frequency sign/text patch in top-left (x: 10..34, y: 10..34).
    draw.rectangle((10, 10, 34, 34), fill=(240, 240, 240), outline=(20, 20, 20))
    if blur_sign:
        # Heavily smudged/washed-out sign.
        draw.rectangle((12, 12, 32, 32), fill=(190, 190, 190))
    elif corrupt_sign:
        # Garbled / transposed high-frequency strokes inside the sign box.
        for x in range(13, 32, 3):
            draw.line((x, 12, x, 32), fill=(20, 20, 20), width=1)
        draw.line((12, 22, 32, 22), fill=(240, 240, 240), width=2)
    else:
        # Clean horizontal letter-like strokes inside the sign box.
        for y in range(13, 32, 3):
            draw.line((12, y, 32, y), fill=(15, 15, 15), width=1)
        draw.line((22, 12, 22, 32), fill=(15, 15, 15), width=1)

    # Localized smooth subject patch in bottom-right / center-right (x: 72..108, y: 72..108).
    draw.rectangle((72, 72, 108, 108), fill=subject_color)
    return img


def _save_png(path: Path, img: Image.Image) -> Path:
    img.save(path, format="PNG")
    return path


def test_j0_imports_without_torch_or_gpu():
    code = (
        "import sys; "
        "import particle_sliders_vibe.preservation_j0 as pj; "
        "assert 'torch' not in sys.modules; "
        "assert 'cv2' not in sys.modules; "
        "assert 'hypergan' not in sys.modules; "
        "print(pj.J0_SCHEMA)"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(VIBE_SRC)!r}); {code}"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == J0_SCHEMA


def test_j0_passes_identical_and_clean_localized_edit(tmp_path):
    off_path = _save_png(tmp_path / "off.png", _make_scene_with_sign())
    same_path = _save_png(tmp_path / "same.png", _make_scene_with_sign())
    clean_edit_path = _save_png(
        tmp_path / "clean_edit.png",
        _make_scene_with_sign(subject_color=(225, 175, 55)),  # localized outfit/object edit only
    )

    same = evaluate_j0_preservation(off_path, same_path)
    assert same["schema"] == J0_SCHEMA
    assert same["tier"] == "J0_local"
    assert same["cost_usd"] == 0.0
    assert same["veto_status"] == "pass"
    assert same["failed_checks"] == []
    assert same["global_l1"] == 0.0
    assert same["global_rmse"] == 0.0
    assert same["unchanged_region_drift"] == 0.0
    assert same["high_freq_edge_corr"] == pytest.approx(1.0)
    assert same["palette_recolor_drift"] == 0.0
    json.dumps(same, allow_nan=False)

    # Clean localized edit without edit_mask passes cleanly despite non-zero global_l1!
    clean = evaluate_j0_preservation(off_path, clean_edit_path)
    assert clean["veto_status"] == "pass"
    assert clean["failed_checks"] == []
    assert clean["global_l1"] > 0.01
    assert clean["unchanged_region_drift"] == 0.0
    assert clean["palette_recolor_drift"] == 0.0
    assert clean["high_freq_edge_corr"] == pytest.approx(1.0)


def test_j0_catches_subtle_background_shift_and_palette_tinting(tmp_path):
    off_path = _save_png(tmp_path / "off.png", _make_scene_with_sign())
    # Subtle +10/255 (~0.039) blue-channel background tint + localized edit.
    tinted_path = _save_png(
        tmp_path / "tinted.png",
        _make_scene_with_sign(subject_color=(220, 170, 60), bg_tint=(0, 0, 11)),
    )

    res = evaluate_j0_preservation(off_path, tinted_path)
    assert res["veto_status"] == "fail"
    assert "palette_recolor_drift" in res["failed_checks"]
    assert res["palette_recolor_drift"] > DEFAULT_J0_THRESHOLDS["max_palette_recolor_drift"]

    # Subtle uniform +10/255 brightness shift across entire background also trips unchanged_region_drift!
    shifted_path = _save_png(
        tmp_path / "shifted.png",
        _make_scene_with_sign(bg_tint=(10, 10, 10)),
    )
    shifted = evaluate_j0_preservation(off_path, shifted_path)
    assert shifted["veto_status"] == "fail"
    assert "unchanged_region_drift" in shifted["failed_checks"]
    assert "palette_recolor_drift" in shifted["failed_checks"]
    assert shifted["unchanged_region_drift"] > DEFAULT_J0_THRESHOLDS["max_unchanged_region_drift"]


def test_j0_catches_localized_sign_patch_corruption_via_high_freq_edge_drop(tmp_path):
    off_path = _save_png(tmp_path / "off.png", _make_scene_with_sign())
    garbled_path = _save_png(tmp_path / "garbled_sign.png", _make_scene_with_sign(corrupt_sign=True))
    blurred_path = _save_png(tmp_path / "blurred_sign.png", _make_scene_with_sign(blur_sign=True))

    # Garbled sign: tiny global_l1 & zero unchanged_region_drift, but high_freq_edge_corr collapses!
    garbled = evaluate_j0_preservation(off_path, garbled_path)
    assert garbled["global_l1"] < 0.05
    assert garbled["unchanged_region_drift"] == 0.0
    assert garbled["high_freq_edge_corr"] < DEFAULT_J0_THRESHOLDS["min_high_freq_edge_corr"]
    assert garbled["veto_status"] == "fail"
    assert garbled["failed_checks"] == ["high_freq_edge_corr"]

    # Blurred/smudged sign also fails high_freq_edge_corr!
    blurred = evaluate_j0_preservation(off_path, blurred_path)
    assert blurred["veto_status"] == "fail"
    assert "high_freq_edge_corr" in blurred["failed_checks"]
    assert blurred["high_freq_edge_corr"] < 0.25


def test_j0_edit_mask_exempts_requested_region_and_strictly_checks_invariant_region(tmp_path):
    off_img = _make_scene_with_sign()
    # Add high-frequency texture inside subject region (72..108, 72..108).
    draw = ImageDraw.Draw(off_img)
    for y in range(74, 106, 3):
        draw.line((74, y, 106, y), fill=(245, 245, 245), width=1)
    off_path = _save_png(tmp_path / "off_tex.png", off_img)

    # Replace subject region texture completely while leaving sign + background untouched.
    on_clean = off_img.copy()
    draw_on = ImageDraw.Draw(on_clean)
    draw_on.rectangle((72, 72, 108, 108), fill=(210, 150, 40))
    for x in range(74, 106, 3):
        draw_on.line((x, 74, x, 106), fill=(30, 30, 30), width=1)
    on_clean_path = _save_png(tmp_path / "on_clean_masked.png", on_clean)

    # Build 2D edit mask covering ONLY the subject region (70..110, 70..110).
    edit_mask = [[(70 <= x <= 110 and 70 <= y <= 110) for x in range(128)] for y in range(128)]
    passed = evaluate_j0_preservation(off_path, on_clean_path, edit_mask=edit_mask)
    assert passed["veto_status"] == "pass"
    assert passed["diagnostics"]["used_edit_mask"] is True
    assert passed["high_freq_edge_corr"] == pytest.approx(1.0)

    # Corrupting the sign outside edit_mask is still caught immediately!
    on_bad_sign = _make_scene_with_sign(corrupt_sign=True)
    on_bad_sign_path = _save_png(tmp_path / "on_bad_sign.png", on_bad_sign)
    failed = evaluate_j0_preservation(off_path, on_bad_sign_path, edit_mask=edit_mask)
    assert failed["veto_status"] == "fail"
    assert "high_freq_edge_corr" in failed["failed_checks"]


def test_j0_filerecord_sha_verification_blinded_validation_and_unmeasured_cases(tmp_path):
    off_path = _save_png(tmp_path / "off.png", _make_scene_with_sign())
    on_path = _save_png(tmp_path / "on.png", _make_scene_with_sign(subject_color=(200, 160, 50)))

    off_pin = pin(off_path)
    on_pin = pin(on_path)
    assert evaluate_j0_preservation(off_pin, on_pin)["veto_status"] == "pass"

    # Duck-typed FileRecord object works without importing core.
    off_rec = SimpleNamespace(**off_pin)
    on_rec = SimpleNamespace(**on_pin)
    assert evaluate_j0_preservation(off_rec, on_rec)["veto_status"] == "pass"

    # Tampering with FileRecord sha256 or file bytes fails closed!
    bad_pin = dict(on_pin, sha256="0" * 64)
    with pytest.raises(ValueError, match="sha256 differs"):
        evaluate_j0_preservation(off_pin, bad_pin)

    # Blinded input validation rejects forbidden candidate metadata keys everywhere.
    with pytest.raises(ValueError, match="forbidden candidate metadata"):
        evaluate_j0_preservation(dict(off_pin, candidate_id="cand-1"), on_pin)
    with pytest.raises(ValueError, match="forbidden candidate metadata"):
        evaluate_j0_preservation(off_path, on_path, metadata={"nested": {"alpha": 0.5}})
    with pytest.raises(ValueError, match="forbidden candidate metadata"):
        validate_blinded_inputs({"info": [{"lr": 1e-4}]})

    # Configurable thresholds override veto decisions cleanly.
    strict = evaluate_j0_preservation(off_path, on_path, thresholds={"max_global_l1": 0.001})
    assert strict["veto_status"] == "fail"
    assert "global_l1" in strict["failed_checks"]

    # Unmeasured cases: dimension mismatch, corrupt image bytes, all-masked invariant region.
    small_path = _save_png(tmp_path / "small.png", _make_scene_with_sign(size=(64, 64)))
    mismatch = evaluate_j0_preservation(off_path, small_path)
    assert mismatch["veto_status"] == "unmeasured"
    assert mismatch["reason"] == "dimension_mismatch"

    corrupt_path = tmp_path / "corrupt.png"
    corrupt_path.write_bytes(b"not-a-valid-image")
    unreadable = evaluate_j0_preservation(off_path, corrupt_path)
    assert unreadable["veto_status"] == "unmeasured"
    assert unreadable["reason"] == "decode_error"

    all_masked = [[True] * 128 for _ in range(128)]
    empty_inv = evaluate_j0_preservation(off_path, on_path, edit_mask=all_masked)
    assert empty_inv["veto_status"] == "unmeasured"
    assert empty_inv["reason"] == "empty_invariant_region"


def test_j0_pure_stdlib_png_and_python_fallback_matches_pil_numpy(tmp_path, monkeypatch):
    off_path = _save_png(tmp_path / "off.png", _make_scene_with_sign(size=(64, 64)))
    edit_path = _save_png(
        tmp_path / "edit.png",
        _make_scene_with_sign(size=(64, 64), subject_color=(210, 160, 60), bg_tint=(0, 0, 12)),
    )
    garbled_path = _save_png(
        tmp_path / "garbled.png",
        _make_scene_with_sign(size=(64, 64), corrupt_sign=True),
    )

    fast_edit = evaluate_j0_preservation(off_path, edit_path)
    fast_garbled = evaluate_j0_preservation(off_path, garbled_path)
    expected_backend = "pil+numpy" if preservation_j0._try_import_numpy() is not None else "pil"
    assert fast_edit["diagnostics"]["backend"] == expected_backend

    # Disable both PIL and NumPy to force pure-stdlib PNG decoding + pure-Python math!
    monkeypatch.setattr(preservation_j0, "_try_import_pil", lambda: None)
    monkeypatch.setattr(preservation_j0, "_try_import_numpy", lambda: None)

    stdlib_edit = evaluate_j0_preservation(off_path, edit_path)
    stdlib_garbled = evaluate_j0_preservation(off_path, garbled_path)
    assert stdlib_edit["diagnostics"]["backend"] == "stdlib_png"
    assert stdlib_garbled["diagnostics"]["backend"] == "stdlib_png"

    for fast, pure in ((fast_edit, stdlib_edit), (fast_garbled, stdlib_garbled)):
        assert pure["veto_status"] == fast["veto_status"]
        assert pure["failed_checks"] == fast["failed_checks"]
        for metric in (
            "global_l1",
            "global_rmse",
            "unchanged_region_drift",
            "high_freq_edge_corr",
            "palette_recolor_drift",
        ):
            assert pure[metric] == pytest.approx(fast[metric], abs=1e-6)

    # Also verify RGBA and Grayscale PNGs decode cleanly in pure-stdlib mode.
    rgba_path = tmp_path / "rgba.png"
    _make_scene_with_sign(size=(32, 32)).convert("RGBA").save(rgba_path, format="PNG")
    gray_path = tmp_path / "gray.png"
    _make_scene_with_sign(size=(32, 32)).convert("L").save(gray_path, format="PNG")
    assert evaluate_j0_preservation(rgba_path, rgba_path)["veto_status"] == "pass"
    assert evaluate_j0_preservation(gray_path, gray_path)["veto_status"] == "pass"


def test_vibe_image_questions_and_reader_subtle_preservation_with_receipt_binding(tmp_path, monkeypatch):
    # 1. image_questions.build backward compatibility vs opt-in subtle_preservation=True.
    coarse_q = image_questions.build("neon rain")
    assert set(coarse_q["pair"]["questions"]) == {"matched"}
    subtle_q = image_questions.build("neon rain", subtle_preservation=True)
    assert set(subtle_q["pair"]["questions"]) == {"matched", "subtle_identity", "sign_text", "background"}
    assert all(q["type"] == "noul" for q in subtle_q["pair"]["questions"].values())

    # 2. Prepare synthetic images for Reader tests.
    off_path = _save_png(tmp_path / "off.png", _make_scene_with_sign(size=(256, 256)))
    on_path = _save_png(tmp_path / "on.png", _make_scene_with_sign(size=(256, 256), subject_color=(230, 140, 40)))
    off_ref, on_ref = pin(off_path), pin(on_path)

    # 3. Mock NanoGPT transport to verify distinct receipt keys & surfaced subtle scores.
    monkeypatch.setenv("NANOGPT_API_KEY", "test-vibe-token")
    sent = []

    def nanogpt_send(request, *, timeout):
        payload = json.loads(request.data.decode("utf-8"))
        sent.append(payload)
        answers = {}
        for name, qspec in payload["questions"].items():
            if qspec["type"] == "score":
                answers[name] = {"type": "score", "score": 0}
            elif name == "effect":
                answers[name] = {"noul": 0.9 if len(sent) > 1 else 0.1}
            elif name == "matched":
                answers[name] = {"noul": 0.92}
            elif name == "subtle_identity":
                answers[name] = {"noul": 0.90}
            elif name == "sign_text":
                answers[name] = {"noul": 0.30}  # garbled sign fails subtle preservation!
            elif name == "background":
                answers[name] = {"noul": 0.88}
            else:
                answers[name] = {"noul": 0.05}
        return BytesIO(json.dumps({"answers": answers}).encode("utf-8"))

    monkeypatch.setattr(image_judge, "urlopen", nanogpt_send)

    # Coarse reader passes (never sees sign_text=0.30).
    coarse_reader = image_judge.Reader(tmp_path / "vibe", "neon rain", subtle_preservation=False)
    coarse_base = coarse_reader.single(off_ref)
    coarse_row = coarse_reader.measure(off_ref, on_ref, coarse_base)
    assert coarse_row["status"] == "pass"
    assert "subtle_preservation" not in coarse_row

    # Subtle reader shares the same root directory, gets separate receipt keys (binding subtle_preservation=True),
    # surfaces matched + subtle_preservation dict, and vetoes the garbled sign!
    subtle_reader = image_judge.Reader(tmp_path / "vibe", "neon rain", subtle_preservation=True)
    subtle_base = subtle_reader.single(off_ref)
    subtle_row = subtle_reader.measure(off_ref, on_ref, subtle_base)
    assert subtle_row["matched"] == pytest.approx(0.92)
    assert subtle_row["subtle_preservation"] == {
        "subtle_identity": pytest.approx(0.90),
        "sign_text": pytest.approx(0.30),
        "background": pytest.approx(0.88),
    }
    assert subtle_row["quality"] == pytest.approx(0.30)
    assert subtle_row["status"] == "fail"

    subtle_receipt_docs = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in (tmp_path / "vibe" / "readings").glob("*.json")
        if json.loads(p.read_text(encoding="utf-8"))["binding"].get("subtle_preservation") is True
    ]
    assert len(subtle_receipt_docs) > 0

    # 4. Also verify Reader(..., subtle_preservation=True) works end-to-end with OpenAIDecisionProvider!
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    key_file = tmp_path / "fake-openai.key"
    key_file.write_text(FAKE_KEY, encoding="utf-8")

    def openai_send(request, *, timeout):
        payload = json.loads(request.data.decode("utf-8"))
        props = payload["response_format"]["json_schema"]["schema"]["properties"]["answers"]["properties"]
        ans = {}
        for name in props:
            if name in ("matched", "subtle_identity", "sign_text", "background"):
                ans[name] = 0.94
            elif name == "effect":
                ans[name] = 0.85
            else:
                ans[name] = 0.04
        body = {
            "id": "chatcmpl-vibe-subtle",
            "model": payload["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps({"answers": ans})}}],
            "usage": {"prompt_tokens": 150, "completion_tokens": 20, "total_tokens": 170},
        }
        return BytesIO(json.dumps(body).encode("utf-8"))

    monkeypatch.setattr(openai_judge, "urlopen", openai_send)
    provider = openai_judge.OpenAIDecisionProvider(
        tmp_path / "openai-receipts",
        model="gpt-4.1-mini",
        key_path=key_file,
        subtle_preservation=True,
    )
    oai_reader = image_judge.Reader(tmp_path / "vibe-oai", "neon rain", provider=provider, subtle_preservation=True)
    oai_base = dict(effect=0.1, broken=0.05, structure={"status": "pass"})
    oai_row = oai_reader.measure(off_ref, on_ref, oai_base)
    assert oai_row["status"] == "pass"
    assert oai_row["matched"] == pytest.approx(0.94)
    assert oai_row["subtle_preservation"] == {
        "subtle_identity": pytest.approx(0.94),
        "sign_text": pytest.approx(0.94),
        "background": pytest.approx(0.94),
    }
    for path in (tmp_path / "openai-receipts").glob("*.json"):
        text = path.read_text(encoding="utf-8")
        assert FAKE_KEY not in text
        assert json.loads(text)["request"]["subtle_preservation"] is True
