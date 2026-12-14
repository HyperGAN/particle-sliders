"""$0 local Tier J0 invariant-region preservation diagnostics for matched OFF/ON images.

Pure Python stdlib runtime with optional lazy PIL / NumPy fast path and zero
Torch or GPU dependencies. Every call verifies FileRecord / SHA-256 bindings and
enforces blinded input validation before computing deterministic diagnostics.
"""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
import struct
from typing import Any
import zlib

J0_SCHEMA = "psf-j0-preservation-v1"

FORBIDDEN_METADATA_KEYS = frozenset({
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

DEFAULT_J0_THRESHOLDS: dict[str, float] = {
    "max_global_l1": 0.35,
    "max_global_rmse": 0.45,
    "max_unchanged_region_drift": 0.25,
    "min_high_freq_edge_corr": 0.75,
    "max_palette_recolor_drift": 0.025,
}

_UNCHANGED_DENOM_FLOOR = 0.02
_INVARIANT_EDGE_FLOOR = 0.02
_SIGN_HF_EDGE_FLOOR = 0.05
_SIGN_HF_PIXEL_THRESH = 0.05
_SIGN_HF_DENSITY_FLOOR = 0.18
_HEX64 = frozenset("0123456789abcdef")


def _try_import_pil():
    try:
        from PIL import Image

        return Image
    except ImportError:
        return None


def _try_import_numpy():
    try:
        import numpy as np

        return np
    except ImportError:
        return None


def validate_blinded_inputs(value: Any, *, _label: str = "input") -> None:
    """Recursively reject forbidden candidate/training metadata keys in blinded J0 inputs."""
    if isinstance(value, dict):
        bad = sorted(k for k in value if isinstance(k, str) and k in FORBIDDEN_METADATA_KEYS)
        if bad:
            raise ValueError(
                f"blinded J0 preservation check rejects forbidden candidate metadata keys in {_label}: "
                + ", ".join(bad)
            )
        for key, item in value.items():
            validate_blinded_inputs(item, _label=f"{_label}.{key}")
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            validate_blinded_inputs(item, _label=f"{_label}[{idx}]")


def _resolve_thresholds(thresholds: dict[str, float] | None) -> dict[str, float]:
    resolved = dict(DEFAULT_J0_THRESHOLDS)
    if thresholds is None:
        return resolved
    if not isinstance(thresholds, dict):
        raise ValueError("thresholds must be a dictionary")
    validate_blinded_inputs(thresholds, _label="thresholds")
    unknown = sorted(set(thresholds) - set(DEFAULT_J0_THRESHOLDS))
    if unknown:
        raise ValueError("unknown J0 threshold keys: " + ", ".join(unknown))
    for key, val in thresholds.items():
        if isinstance(val, bool) or type(val) not in (int, float) or not math.isfinite(val):
            raise ValueError(f"J0 threshold {key!r} must be a finite number")
        fval = float(val)
        if key == "min_high_freq_edge_corr":
            if not -1.0 <= fval <= 1.0:
                raise ValueError(f"J0 threshold {key!r} must be in [-1.0, 1.0]")
        elif fval < 0.0:
            raise ValueError(f"J0 threshold {key!r} must be non-negative")
        resolved[key] = fval
    return resolved


def _read_bound_image(spec: Any, *, label: str) -> tuple[bytes, dict[str, Any]]:
    """Read raw image bytes once and verify any FileRecord / dict SHA-256 binding."""
    expected_bytes: int | None = None
    expected_sha256: str | None = None

    if isinstance(spec, (str, Path)):
        target = Path(spec)
    elif isinstance(spec, dict):
        validate_blinded_inputs(spec, _label=label)
        allowed = {"path", "bytes", "sha256"}
        extra = sorted(set(spec) - allowed)
        if extra:
            raise ValueError(f"{label} FileRecord dict contains unsupported keys: {', '.join(extra)}")
        if "path" not in spec or not isinstance(spec["path"], (str, Path)) or not str(spec["path"]):
            raise ValueError(f"{label} FileRecord dict requires a non-empty 'path'")
        target = Path(spec["path"])
        if "bytes" in spec:
            if type(spec["bytes"]) is not int or spec["bytes"] < 0:
                raise ValueError(f"{label} FileRecord bytes must be a non-negative integer")
            expected_bytes = spec["bytes"]
        if "sha256" in spec:
            digest_val = spec["sha256"]
            if not isinstance(digest_val, str) or len(digest_val) != 64 or any(c not in _HEX64 for c in digest_val):
                raise ValueError(f"{label} FileRecord sha256 must be 64 lowercase hex characters")
            expected_sha256 = digest_val
    elif hasattr(spec, "path") and hasattr(spec, "bytes") and hasattr(spec, "sha256"):
        if not isinstance(spec.path, (str, Path)) or not str(spec.path):
            raise ValueError(f"{label} FileRecord requires a non-empty path")
        if type(spec.bytes) is not int or spec.bytes < 0:
            raise ValueError(f"{label} FileRecord bytes must be a non-negative integer")
        if not isinstance(spec.sha256, str) or len(spec.sha256) != 64 or any(c not in _HEX64 for c in spec.sha256):
            raise ValueError(f"{label} FileRecord sha256 must be 64 lowercase hex characters")
        target = Path(spec.path)
        expected_bytes = spec.bytes
        expected_sha256 = spec.sha256
    else:
        raise ValueError(f"{label} must be a file path, FileRecord, or FileRecord dict")

    resolved_path = target.resolve()
    raw = resolved_path.read_bytes()
    actual_bytes = len(raw)
    actual_sha256 = sha256(raw).hexdigest()

    if expected_bytes is not None and actual_bytes != expected_bytes:
        raise ValueError(f"{label} bytes differ from bound FileRecord ({actual_bytes} != {expected_bytes})")
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(f"{label} sha256 differs from bound FileRecord")

    return raw, {"path": str(resolved_path), "bytes": actual_bytes, "sha256": actual_sha256}


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _decode_png_rgb_stdlib(raw: bytes) -> tuple[int, int, bytes]:
    """Pure-stdlib decoder for non-interlaced 8-bit PNG images -> (width, height, rgb_bytes)."""
    if len(raw) < 8 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG image")
    pos = 8
    width = height = bit_depth = color_type = interlace = None
    palette: bytes | None = None
    idat_parts: list[bytes] = []

    while pos + 8 <= len(raw):
        chunk_len, chunk_type = struct.unpack(">I4s", raw[pos : pos + 8])
        pos += 8
        if pos + chunk_len + 4 > len(raw):
            raise ValueError("truncated PNG chunk")
        chunk_data = raw[pos : pos + chunk_len]
        pos += chunk_len + 4  # skip CRC
        if chunk_type == b"IHDR":
            if chunk_len != 13:
                raise ValueError("invalid PNG IHDR chunk")
            width, height, bit_depth, color_type, compression, flt, interlace = struct.unpack(
                ">IIBBBBB", chunk_data
            )
            if compression != 0 or flt != 0 or interlace != 0:
                raise ValueError("unsupported PNG compression/filter/interlace mode")
            if bit_depth != 8:
                raise ValueError(f"unsupported PNG bit depth {bit_depth} in stdlib fallback")
        elif chunk_type == b"PLTE":
            palette = chunk_data
        elif chunk_type == b"IDAT":
            idat_parts.append(chunk_data)
        elif chunk_type == b"IEND":
            break

    if width is None or height is None or width <= 0 or height <= 0:
        raise ValueError("missing or empty PNG IHDR")
    channels_by_type = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    if color_type not in channels_by_type:
        raise ValueError(f"unsupported PNG color type {color_type}")
    bpp = channels_by_type[color_type]
    if color_type == 3 and (palette is None or len(palette) % 3 != 0):
        raise ValueError("indexed PNG missing valid PLTE chunk")

    decompressed = zlib.decompress(b"".join(idat_parts))
    stride = width * bpp
    expected_len = height * (stride + 1)
    if len(decompressed) != expected_len:
        raise ValueError("PNG decompressed byte count mismatch")

    prev = bytearray(stride)
    rgb = bytearray(width * height * 3)
    out_idx = 0
    src_idx = 0
    for _ in range(height):
        ftype = decompressed[src_idx]
        src_idx += 1
        row = bytearray(decompressed[src_idx : src_idx + stride])
        src_idx += stride
        if ftype == 0:
            pass
        elif ftype == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                up = prev[i]
                up_left = prev[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"invalid PNG scanline filter type {ftype}")
        prev = row

        if color_type == 2:
            rgb[out_idx : out_idx + stride] = row
            out_idx += stride
        elif color_type == 6:
            for x in range(0, stride, 4):
                rgb[out_idx] = row[x]
                rgb[out_idx + 1] = row[x + 1]
                rgb[out_idx + 2] = row[x + 2]
                out_idx += 3
        elif color_type == 0:
            for v in row:
                rgb[out_idx] = v
                rgb[out_idx + 1] = v
                rgb[out_idx + 2] = v
                out_idx += 3
        elif color_type == 4:
            for x in range(0, stride, 2):
                v = row[x]
                rgb[out_idx] = v
                rgb[out_idx + 1] = v
                rgb[out_idx + 2] = v
                out_idx += 3
        elif color_type == 3:
            assert palette is not None
            for idx in row:
                p = idx * 3
                if p + 3 > len(palette):
                    raise ValueError("PNG palette index out of range")
                rgb[out_idx] = palette[p]
                rgb[out_idx + 1] = palette[p + 1]
                rgb[out_idx + 2] = palette[p + 2]
                out_idx += 3

    return width, height, bytes(rgb)


def _decode_rgb(raw: bytes) -> tuple[int, int, bytes, str]:
    pil_image = _try_import_pil()
    if pil_image is not None:
        with pil_image.open(BytesIO(raw)) as img:
            rgb_img = img.convert("RGB")
            width, height = rgb_img.size
            return width, height, rgb_img.tobytes(), "pil"
    width, height, rgb_bytes = _decode_png_rgb_stdlib(raw)
    return width, height, rgb_bytes, "stdlib_png"


def _coerce_edit_mask(edit_mask: Any, height: int, width: int) -> list[bool]:
    """Normalize edit_mask to a flat row-major list[bool] of length height*width.

    True marks pixels inside the requested edit region; False marks invariant pixels.
    """
    if isinstance(edit_mask, dict):
        validate_blinded_inputs(edit_mask, _label="edit_mask")
        raw, _ = _read_bound_image(edit_mask, label="edit_mask")
        mw, mh, rgb, _ = _decode_rgb(raw)
        if (mh, mw) != (height, width):
            raise ValueError(f"edit_mask dimensions {(mh, mw)} do not match image {(height, width)}")
        return [max(rgb[i], rgb[i + 1], rgb[i + 2]) > 127 for i in range(0, len(rgb), 3)]

    if isinstance(edit_mask, (str, Path)):
        raw, _ = _read_bound_image(edit_mask, label="edit_mask")
        mw, mh, rgb, _ = _decode_rgb(raw)
        if (mh, mw) != (height, width):
            raise ValueError(f"edit_mask dimensions {(mh, mw)} do not match image {(height, width)}")
        return [max(rgb[i], rgb[i + 1], rgb[i + 2]) > 127 for i in range(0, len(rgb), 3)]

    pil_image = _try_import_pil()
    if pil_image is not None and isinstance(edit_mask, pil_image.Image):
        gray = edit_mask.convert("L")
        if gray.size != (width, height):
            raise ValueError(
                f"edit_mask dimensions {(gray.size[1], gray.size[0])} do not match image {(height, width)}"
            )
        return [px > 127 for px in gray.tobytes()]

    np = _try_import_numpy()
    if np is not None and isinstance(edit_mask, np.ndarray):
        arr = edit_mask
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[:, :, 0]
        if arr.ndim != 2 or arr.shape != (height, width):
            raise ValueError(f"edit_mask shape {arr.shape} does not match image {(height, width)}")
        if arr.dtype == bool:
            return [bool(x) for x in arr.reshape(-1).tolist()]
        flat = arr.astype(np.float64).reshape(-1)
        if not bool(np.all(np.isfinite(flat))):
            raise ValueError("edit_mask contains non-finite values")
        return [bool(x > 0.5) for x in flat.tolist()]

    if isinstance(edit_mask, (list, tuple)):
        if len(edit_mask) != height:
            raise ValueError(f"edit_mask height {len(edit_mask)} does not match image {height}")
        out: list[bool] = []
        for row in edit_mask:
            if not isinstance(row, (list, tuple)) or len(row) != width:
                raise ValueError(f"edit_mask row width does not match image width {width}")
            for val in row:
                if isinstance(val, bool):
                    out.append(val)
                elif type(val) in (int, float) and math.isfinite(val):
                    out.append(float(val) > 0.5)
                else:
                    raise ValueError("edit_mask entries must be bools or finite numbers")
        return out

    raise ValueError("edit_mask must be a 2D array/list, PIL Image, path, or FileRecord")


def _patch_size(hi: int, wi: int) -> int:
    min_dim = min(hi, wi)
    if min_dim >= 32:
        return 16
    if min_dim >= 16:
        return 8
    return min_dim


def _patch_bounds(length: int, size: int) -> list[tuple[int, int]]:
    if length <= size:
        return [(0, length)]
    bounds: list[tuple[int, int]] = []
    start = 0
    while start < length:
        end = min(length, start + size)
        if end - start < 4 and bounds:
            bounds[-1] = (bounds[-1][0], end)
        else:
            bounds.append((start, end))
        start += size
    return bounds or [(0, length)]


def _compute_metrics_numpy(
    np,
    width: int,
    height: int,
    off_rgb: bytes,
    on_rgb: bytes,
    edit_mask_flat: list[bool] | None,
) -> dict[str, Any]:
    a = np.frombuffer(off_rgb, dtype=np.uint8).reshape(height, width, 3).astype(np.float64) / 255.0
    b = np.frombuffer(on_rgb, dtype=np.uint8).reshape(height, width, 3).astype(np.float64) / 255.0
    diff = np.abs(b - a)

    global_l1 = float(np.mean(diff))
    global_rmse = float(np.sqrt(np.mean((b - a) ** 2)))
    delta_px = np.mean(diff, axis=2)

    n_px = height * width
    if edit_mask_flat is not None:
        inv_mask = ~np.asarray(edit_mask_flat, dtype=bool).reshape(height, width)
        inv_count = int(np.sum(inv_mask))
        if inv_count == 0:
            return {"unmeasured_reason": "empty_invariant_region"}
        invariant_l1 = float(np.mean(delta_px[inv_mask]))
        inv_fraction = float(inv_count) / float(n_px)
    else:
        flat_delta = delta_px.reshape(-1)
        sorted_delta = np.sort(flat_delta)
        k = max(1, n_px // 2)
        cutoff = float(sorted_delta[k - 1])
        invariant_l1 = float(np.mean(sorted_delta[:k]))
        inv_mask = delta_px <= (cutoff + 1e-12)
        inv_fraction = float(np.sum(inv_mask)) / float(n_px)

    unchanged_region_drift = float(invariant_l1 / max(global_l1, _UNCHANGED_DENOM_FLOOR))

    a_inv = a[inv_mask]
    b_inv = b[inv_mask]
    mean_shift = np.abs(np.mean(b_inv, axis=0) - np.mean(a_inv, axis=0))
    std_shift = np.abs(np.std(b_inv, axis=0) - np.std(a_inv, axis=0))
    palette_recolor_drift = float(np.max(mean_shift + std_shift))

    # Sobel gradients on interior (1..H-2, 1..W-2).
    lum_a = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    lum_b = 0.299 * b[:, :, 0] + 0.587 * b[:, :, 1] + 0.114 * b[:, :, 2]

    def _sobel(lum):
        gx = (
            -lum[:-2, :-2]
            + lum[:-2, 2:]
            - 2.0 * lum[1:-1, :-2]
            + 2.0 * lum[1:-1, 2:]
            - lum[2:, :-2]
            + lum[2:, 2:]
        ) / 8.0
        gy = (
            -lum[:-2, :-2]
            - 2.0 * lum[:-2, 1:-1]
            - lum[:-2, 2:]
            + lum[2:, :-2]
            + 2.0 * lum[2:, 1:-1]
            + lum[2:, 2:]
        ) / 8.0
        return gx, gy

    gx_a, gy_a = _sobel(lum_a)
    gx_b, gy_b = _sobel(lum_b)
    # A 3x3 Sobel gradient is strictly invariant only when all 9 stencil pixels are invariant.
    inv_int = (
        inv_mask[:-2, :-2]
        & inv_mask[:-2, 1:-1]
        & inv_mask[:-2, 2:]
        & inv_mask[1:-1, :-2]
        & inv_mask[1:-1, 1:-1]
        & inv_mask[1:-1, 2:]
        & inv_mask[2:, :-2]
        & inv_mask[2:, 1:-1]
        & inv_mask[2:, 2:]
    )
    hi, wi = gx_a.shape
    psize = _patch_size(hi, wi)
    row_bounds = _patch_bounds(hi, psize)
    col_bounds = _patch_bounds(wi, psize)

    patch_corrs: list[float] = []
    for r0, r1 in row_bounds:
        for c0, c1 in col_bounds:
            p_inv = inv_int[r0:r1, c0:c1]
            inv_frac = float(np.mean(p_inv))
            gxa = gx_a[r0:r1, c0:c1]
            gya = gy_a[r0:r1, c0:c1]
            gxb = gx_b[r0:r1, c0:c1]
            gyb = gy_b[r0:r1, c0:c1]

            if edit_mask_flat is not None:
                if inv_frac < 0.5:
                    continue
                ux, uy = gxa[p_inv], gya[p_inv]
                vx, vy = gxb[p_inv], gyb[p_inv]
                norm_u2 = float(np.sum(ux * ux + uy * uy))
                norm_v2 = float(np.sum(vx * vx + vy * vy))
                cnt = ux.size
                rms_u = math.sqrt(norm_u2 / cnt)
                rms_v = math.sqrt(norm_v2 / cnt)
                if rms_u >= _INVARIANT_EDGE_FLOOR or rms_v >= _INVARIANT_EDGE_FLOOR:
                    dot_uv = float(np.sum(ux * vx + uy * vy))
                    sim = max(-1.0, min(1.0, (2.0 * dot_uv) / (norm_u2 + norm_v2)))
                    patch_corrs.append(sim)
            else:
                # 1. Check invariant patches (bottom-50% change region).
                added = False
                if inv_frac >= 0.5:
                    ux, uy = gxa[p_inv], gya[p_inv]
                    vx, vy = gxb[p_inv], gyb[p_inv]
                    norm_u2 = float(np.sum(ux * ux + uy * uy))
                    norm_v2 = float(np.sum(vx * vx + vy * vy))
                    cnt = ux.size
                    rms_u = math.sqrt(norm_u2 / cnt)
                    rms_v = math.sqrt(norm_v2 / cnt)
                    if rms_u >= _INVARIANT_EDGE_FLOOR or rms_v >= _INVARIANT_EDGE_FLOOR:
                        dot_uv = float(np.sum(ux * vx + uy * vy))
                        sim = max(-1.0, min(1.0, (2.0 * dot_uv) / (norm_u2 + norm_v2)))
                        patch_corrs.append(sim)
                        added = True
                # 2. Check high-density reference sign/text/micro-texture patches even if locally corrupted.
                if not added:
                    mag_a2 = gxa * gxa + gya * gya
                    norm_u2 = float(np.sum(mag_a2))
                    rms_u = math.sqrt(norm_u2 / gxa.size)
                    edge_density = float(np.mean(mag_a2 >= (_SIGN_HF_PIXEL_THRESH ** 2)))
                    if rms_u >= _SIGN_HF_EDGE_FLOOR and edge_density >= _SIGN_HF_DENSITY_FLOOR:
                        norm_v2 = float(np.sum(gxb * gxb + gyb * gyb))
                        dot_uv = float(np.sum(gxa * gxb + gya * gyb))
                        sim = max(-1.0, min(1.0, (2.0 * dot_uv) / (norm_u2 + norm_v2)))
                        patch_corrs.append(sim)

    if patch_corrs:
        high_freq_edge_corr = float(min(patch_corrs))
        high_freq_edge_corr_mean = float(sum(patch_corrs) / len(patch_corrs))
    else:
        high_freq_edge_corr = 1.0
        high_freq_edge_corr_mean = 1.0

    return {
        "global_l1": global_l1,
        "global_rmse": global_rmse,
        "unchanged_region_drift": unchanged_region_drift,
        "high_freq_edge_corr": high_freq_edge_corr,
        "palette_recolor_drift": palette_recolor_drift,
        "invariant_l1": invariant_l1,
        "invariant_fraction": inv_fraction,
        "evaluated_edge_patches": len(patch_corrs),
        "high_freq_edge_corr_mean": high_freq_edge_corr_mean,
        "channel_mean_shift": [float(x) for x in mean_shift.tolist()],
        "channel_std_shift": [float(x) for x in std_shift.tolist()],
    }


def _compute_metrics_python(
    width: int,
    height: int,
    off_rgb: bytes,
    on_rgb: bytes,
    edit_mask_flat: list[bool] | None,
) -> dict[str, Any]:
    n_px = height * width
    inv_255 = 1.0 / 255.0

    delta_px = [0.0] * n_px
    sum_l1 = 0.0
    sum_sq = 0.0
    lum_a = [0.0] * n_px
    lum_b = [0.0] * n_px

    for p in range(n_px):
        i = p * 3
        ar = off_rgb[i] * inv_255
        ag = off_rgb[i + 1] * inv_255
        ab = off_rgb[i + 2] * inv_255
        br = on_rgb[i] * inv_255
        bg = on_rgb[i + 1] * inv_255
        bb = on_rgb[i + 2] * inv_255

        dr = br - ar
        dg = bg - ag
        db = bb - ab
        adr = abs(dr)
        adg = abs(dg)
        adb = abs(db)
        sum_l1 += adr + adg + adb
        sum_sq += dr * dr + dg * dg + db * db
        delta_px[p] = (adr + adg + adb) / 3.0
        lum_a[p] = 0.299 * ar + 0.587 * ag + 0.114 * ab
        lum_b[p] = 0.299 * br + 0.587 * bg + 0.114 * bb

    total_vals = n_px * 3
    global_l1 = sum_l1 / total_vals
    global_rmse = math.sqrt(sum_sq / total_vals)

    if edit_mask_flat is not None:
        inv_mask = [not flag for flag in edit_mask_flat]
        inv_indices = [p for p, ok in enumerate(inv_mask) if ok]
        if not inv_indices:
            return {"unmeasured_reason": "empty_invariant_region"}
        invariant_l1 = sum(delta_px[p] for p in inv_indices) / len(inv_indices)
        inv_fraction = len(inv_indices) / n_px
    else:
        sorted_delta = sorted(delta_px)
        k = max(1, n_px // 2)
        cutoff = sorted_delta[k - 1]
        invariant_l1 = sum(sorted_delta[:k]) / k
        inv_mask = [d <= (cutoff + 1e-12) for d in delta_px]
        inv_indices = [p for p, ok in enumerate(inv_mask) if ok]
        inv_fraction = len(inv_indices) / n_px

    unchanged_region_drift = invariant_l1 / max(global_l1, _UNCHANGED_DENOM_FLOOR)

    # RGB channel mean and std shift on invariant pixels.
    inv_count = len(inv_indices)
    mean_a = [0.0, 0.0, 0.0]
    mean_b = [0.0, 0.0, 0.0]
    for p in inv_indices:
        i = p * 3
        mean_a[0] += off_rgb[i] * inv_255
        mean_a[1] += off_rgb[i + 1] * inv_255
        mean_a[2] += off_rgb[i + 2] * inv_255
        mean_b[0] += on_rgb[i] * inv_255
        mean_b[1] += on_rgb[i + 1] * inv_255
        mean_b[2] += on_rgb[i + 2] * inv_255
    for c in range(3):
        mean_a[c] /= inv_count
        mean_b[c] /= inv_count

    var_a = [0.0, 0.0, 0.0]
    var_b = [0.0, 0.0, 0.0]
    for p in inv_indices:
        i = p * 3
        for c in range(3):
            da = off_rgb[i + c] * inv_255 - mean_a[c]
            db = on_rgb[i + c] * inv_255 - mean_b[c]
            var_a[c] += da * da
            var_b[c] += db * db
    mean_shift = [abs(mean_b[c] - mean_a[c]) for c in range(3)]
    std_shift = [abs(math.sqrt(var_b[c] / inv_count) - math.sqrt(var_a[c] / inv_count)) for c in range(3)]
    palette_recolor_drift = max(mean_shift[c] + std_shift[c] for c in range(3))

    # Interior Sobel gradients.
    hi = height - 2
    wi = width - 2
    gx_a = [0.0] * (hi * wi)
    gy_a = [0.0] * (hi * wi)
    gx_b = [0.0] * (hi * wi)
    gy_b = [0.0] * (hi * wi)

    for r in range(hi):
        y = r + 1
        row_up = (y - 1) * width
        row_mid = y * width
        row_dn = (y + 1) * width
        out_row = r * wi
        for c in range(wi):
            x = c + 1
            out_i = out_row + c
            gx_a[out_i] = (
                -lum_a[row_up + x - 1]
                + lum_a[row_up + x + 1]
                - 2.0 * lum_a[row_mid + x - 1]
                + 2.0 * lum_a[row_mid + x + 1]
                - lum_a[row_dn + x - 1]
                + lum_a[row_dn + x + 1]
            ) / 8.0
            gy_a[out_i] = (
                -lum_a[row_up + x - 1]
                - 2.0 * lum_a[row_up + x]
                - lum_a[row_up + x + 1]
                + lum_a[row_dn + x - 1]
                + 2.0 * lum_a[row_dn + x]
                + lum_a[row_dn + x + 1]
            ) / 8.0
            gx_b[out_i] = (
                -lum_b[row_up + x - 1]
                + lum_b[row_up + x + 1]
                - 2.0 * lum_b[row_mid + x - 1]
                + 2.0 * lum_b[row_mid + x + 1]
                - lum_b[row_dn + x - 1]
                + lum_b[row_dn + x + 1]
            ) / 8.0
            gy_b[out_i] = (
                -lum_b[row_up + x - 1]
                - 2.0 * lum_b[row_up + x]
                - lum_b[row_up + x + 1]
                + lum_b[row_dn + x - 1]
                + 2.0 * lum_b[row_dn + x]
                + lum_b[row_dn + x + 1]
            ) / 8.0

    # 3x3 Sobel stencil invariance erosion (matches numpy path identically).
    inv_sobel = [False] * (hi * wi)
    for r in range(hi):
        y = r + 1
        row_up = (y - 1) * width
        row_mid = y * width
        row_dn = (y + 1) * width
        out_row = r * wi
        for c in range(wi):
            x = c + 1
            inv_sobel[out_row + c] = (
                inv_mask[row_up + x - 1]
                and inv_mask[row_up + x]
                and inv_mask[row_up + x + 1]
                and inv_mask[row_mid + x - 1]
                and inv_mask[row_mid + x]
                and inv_mask[row_mid + x + 1]
                and inv_mask[row_dn + x - 1]
                and inv_mask[row_dn + x]
                and inv_mask[row_dn + x + 1]
            )

    psize = _patch_size(hi, wi)
    row_bounds = _patch_bounds(hi, psize)
    col_bounds = _patch_bounds(wi, psize)
    hf_sq_thresh = _SIGN_HF_PIXEL_THRESH ** 2
    patch_corrs: list[float] = []

    for r0, r1 in row_bounds:
        for c0, c1 in col_bounds:
            patch_area = (r1 - r0) * (c1 - c0)
            inv_cnt = 0
            inv_u2 = 0.0
            inv_v2 = 0.0
            inv_dot = 0.0
            all_u2 = 0.0
            all_v2 = 0.0
            all_dot = 0.0
            hf_px_cnt = 0

            for r in range(r0, r1):
                g_row = r * wi
                for c in range(c0, c1):
                    gi = g_row + c
                    ux = gx_a[gi]
                    uy = gy_a[gi]
                    vx = gx_b[gi]
                    vy = gy_b[gi]
                    u2 = ux * ux + uy * uy
                    v2 = vx * vx + vy * vy
                    uv = ux * vx + uy * vy
                    all_u2 += u2
                    all_v2 += v2
                    all_dot += uv
                    if u2 >= hf_sq_thresh:
                        hf_px_cnt += 1
                    if inv_sobel[gi]:
                        inv_cnt += 1
                        inv_u2 += u2
                        inv_v2 += v2
                        inv_dot += uv

            inv_frac = inv_cnt / patch_area
            if edit_mask_flat is not None:
                if inv_frac < 0.5:
                    continue
                rms_u = math.sqrt(inv_u2 / inv_cnt)
                rms_v = math.sqrt(inv_v2 / inv_cnt)
                if rms_u >= _INVARIANT_EDGE_FLOOR or rms_v >= _INVARIANT_EDGE_FLOOR:
                    sim = max(-1.0, min(1.0, (2.0 * inv_dot) / (inv_u2 + inv_v2)))
                    patch_corrs.append(sim)
            else:
                added = False
                if inv_frac >= 0.5:
                    rms_u = math.sqrt(inv_u2 / inv_cnt)
                    rms_v = math.sqrt(inv_v2 / inv_cnt)
                    if rms_u >= _INVARIANT_EDGE_FLOOR or rms_v >= _INVARIANT_EDGE_FLOOR:
                        sim = max(-1.0, min(1.0, (2.0 * inv_dot) / (inv_u2 + inv_v2)))
                        patch_corrs.append(sim)
                        added = True
                if not added:
                    rms_u = math.sqrt(all_u2 / patch_area)
                    edge_density = hf_px_cnt / patch_area
                    if rms_u >= _SIGN_HF_EDGE_FLOOR and edge_density >= _SIGN_HF_DENSITY_FLOOR:
                        sim = max(-1.0, min(1.0, (2.0 * all_dot) / (all_u2 + all_v2)))
                        patch_corrs.append(sim)

    if patch_corrs:
        high_freq_edge_corr = min(patch_corrs)
        high_freq_edge_corr_mean = sum(patch_corrs) / len(patch_corrs)
    else:
        high_freq_edge_corr = 1.0
        high_freq_edge_corr_mean = 1.0

    return {
        "global_l1": global_l1,
        "global_rmse": global_rmse,
        "unchanged_region_drift": unchanged_region_drift,
        "high_freq_edge_corr": high_freq_edge_corr,
        "palette_recolor_drift": palette_recolor_drift,
        "invariant_l1": invariant_l1,
        "invariant_fraction": inv_fraction,
        "evaluated_edge_patches": len(patch_corrs),
        "high_freq_edge_corr_mean": high_freq_edge_corr_mean,
        "channel_mean_shift": mean_shift,
        "channel_std_shift": std_shift,
    }


def _unmeasured_result(
    off_record: dict[str, Any],
    on_record: dict[str, Any],
    resolved_thresholds: dict[str, float],
    reason: str,
    *,
    used_edit_mask: bool,
    backend: str,
    width: int | None = None,
    height: int | None = None,
) -> dict[str, Any]:
    return {
        "schema": J0_SCHEMA,
        "tier": "J0_local",
        "cost_usd": 0.0,
        "veto_status": "unmeasured",
        "reason": reason,
        "failed_checks": [],
        "global_l1": None,
        "global_rmse": None,
        "unchanged_region_drift": None,
        "high_freq_edge_corr": None,
        "palette_recolor_drift": None,
        "thresholds": resolved_thresholds,
        "off": off_record,
        "on": on_record,
        "diagnostics": {
            "width": width,
            "height": height,
            "used_edit_mask": used_edit_mask,
            "backend": backend,
        },
    }


def evaluate_j0_preservation(
    off_path,
    on_path,
    *,
    edit_mask=None,
    thresholds: dict[str, float] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute deterministic $0.00 local Tier J0 preservation diagnostics for OFF/ON images.

    Accepts file paths, FileRecord objects, or pinned render-receipt dicts for ``off_path``
    and ``on_path``. Validates blinded inputs (rejecting candidate/training metadata keys)
    and verifies SHA-256 bindings before scoring.
    """
    if metadata is not None:
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be a dictionary when provided")
        validate_blinded_inputs(metadata, _label="metadata")

    resolved_thresholds = _resolve_thresholds(thresholds)
    off_raw, off_record = _read_bound_image(off_path, label="off")
    on_raw, on_record = _read_bound_image(on_path, label="on")

    try:
        off_w, off_h, off_rgb, decode_backend = _decode_rgb(off_raw)
        on_w, on_h, on_rgb, _ = _decode_rgb(on_raw)
    except Exception:
        return _unmeasured_result(
            off_record,
            on_record,
            resolved_thresholds,
            "decode_error",
            used_edit_mask=edit_mask is not None,
            backend="unreadable",
        )

    if (off_w, off_h) != (on_w, on_h):
        return _unmeasured_result(
            off_record,
            on_record,
            resolved_thresholds,
            "dimension_mismatch",
            used_edit_mask=edit_mask is not None,
            backend=decode_backend,
        )

    if off_w < 3 or off_h < 3:
        return _unmeasured_result(
            off_record,
            on_record,
            resolved_thresholds,
            "image_too_small",
            used_edit_mask=edit_mask is not None,
            backend=decode_backend,
            width=off_w,
            height=off_h,
        )

    edit_mask_flat = _coerce_edit_mask(edit_mask, off_h, off_w) if edit_mask is not None else None

    np = _try_import_numpy()
    if np is not None:
        backend = f"{decode_backend}+numpy"
        computed = _compute_metrics_numpy(np, off_w, off_h, off_rgb, on_rgb, edit_mask_flat)
    else:
        backend = decode_backend
        computed = _compute_metrics_python(off_w, off_h, off_rgb, on_rgb, edit_mask_flat)

    if "unmeasured_reason" in computed:
        return _unmeasured_result(
            off_record,
            on_record,
            resolved_thresholds,
            computed["unmeasured_reason"],
            used_edit_mask=edit_mask is not None,
            backend=backend,
            width=off_w,
            height=off_h,
        )

    failed_checks: list[str] = []
    if computed["global_l1"] > resolved_thresholds["max_global_l1"]:
        failed_checks.append("global_l1")
    if computed["global_rmse"] > resolved_thresholds["max_global_rmse"]:
        failed_checks.append("global_rmse")
    if computed["unchanged_region_drift"] > resolved_thresholds["max_unchanged_region_drift"]:
        failed_checks.append("unchanged_region_drift")
    if computed["high_freq_edge_corr"] < resolved_thresholds["min_high_freq_edge_corr"]:
        failed_checks.append("high_freq_edge_corr")
    if computed["palette_recolor_drift"] > resolved_thresholds["max_palette_recolor_drift"]:
        failed_checks.append("palette_recolor_drift")

    veto_status = "fail" if failed_checks else "pass"
    return {
        "schema": J0_SCHEMA,
        "tier": "J0_local",
        "cost_usd": 0.0,
        "veto_status": veto_status,
        "reason": None,
        "failed_checks": failed_checks,
        "global_l1": round(computed["global_l1"], 8),
        "global_rmse": round(computed["global_rmse"], 8),
        "unchanged_region_drift": round(computed["unchanged_region_drift"], 8),
        "high_freq_edge_corr": round(computed["high_freq_edge_corr"], 8),
        "palette_recolor_drift": round(computed["palette_recolor_drift"], 8),
        "thresholds": resolved_thresholds,
        "off": off_record,
        "on": on_record,
        "diagnostics": {
            "width": off_w,
            "height": off_h,
            "invariant_l1": round(computed["invariant_l1"], 8),
            "invariant_fraction": round(computed["invariant_fraction"], 8),
            "used_edit_mask": edit_mask is not None,
            "evaluated_edge_patches": int(computed["evaluated_edge_patches"]),
            "high_freq_edge_corr_mean": round(computed["high_freq_edge_corr_mean"], 8),
            "channel_mean_shift": [round(x, 8) for x in computed["channel_mean_shift"]],
            "channel_std_shift": [round(x, 8) for x in computed["channel_std_shift"]],
            "backend": backend,
        },
    }
