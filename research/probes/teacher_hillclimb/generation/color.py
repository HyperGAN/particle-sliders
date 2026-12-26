"""Matched decoder experiments. Keep the reference curves out of target preparation."""

import numpy as np

from .. import pixels
from ..archive import require
from ..policy import COUNT
from . import consensus, palette, prints, render

KNOTS = (0.30, 0.70)
MIN_RMS = 0.01


def chroma(x):
    return x - palette.luma(x)[..., None]


def line(x):
    y = palette.luma(x)
    design = np.stack((y, np.ones_like(y)), axis=-1)
    colors = x - y[..., None]
    slope = np.linalg.lstsq(design, colors, rcond=None)[0]
    residue = colors - design @ slope
    rms = np.sqrt(np.mean(residue**2) + 1e-12)
    return design, slope, residue, rms


def transport(off, on):
    """Fit two palettes without assuming homologous pixels or any desired hue."""
    design, a, residual, sa = line(off)
    _, b, _, sb = line(on)
    return design @ (b - a) + (min(2.0, sb / sa) - 1) * residual


def shared(negatives, examples):
    """Estimate each image's palette from the other 15 images only."""
    curves = np.stack([line(x)[1] for x in examples])
    medians = np.stack(
        [np.median(np.delete(curves, i, axis=0), axis=0) for i in range(COUNT)]
    )
    # Channel-wise medians need not have zero luma, even if every input does.
    y = palette.luma(negatives)
    design = np.stack((y, np.ones_like(y)), axis=-1)
    return y[..., None] + design @ chroma(medians) - negatives


def targets(negatives, positives, variant):
    """The learner receives only frozen arrays for one full collection."""
    if variant == "shared_neutral":
        positives = negatives
    require(
        negatives.shape == positives.shape == (COUNT, 64 * 64, 3)
        and np.isfinite(negatives).all()
        and np.isfinite(positives).all(),
        "need 16 finite image pairs",
    )
    if variant in ("consensus", "consensus_neutral"):
        if variant == "consensus_neutral":
            positives = np.roll(negatives, 1, axis=0)
        return consensus.clean(
            inputs(negatives), positives - negatives, consensus.locked()
        )
    if variant in ("shared", "shared_neutral"):
        return shared(negatives, positives)
    if variant == "direct":
        return positives - negatives
    if variant in ("neutral", "rotate"):
        positives = np.roll(negatives if variant == "neutral" else positives, 1, axis=0)
    else:
        require(variant == "palette", "unknown target")
    return np.stack(
        [transport(a, b) for a, b in zip(negatives, positives, strict=True)]
    )


def linear(x, change):
    """Cheap fit using exactly the same tensors as the game."""
    x, change = x.reshape(-1, 4), change.reshape(-1, 3)
    return np.linalg.solve(x.T @ x + 0.001 * np.eye(4), x.T @ change)


def edit(rgb, w, alpha=1.0):
    """A continuous change before clipping. Preserve OFF exactly."""
    require(
        w.shape == (4, 3) and np.isfinite(w).all() and np.isfinite(alpha),
        "invalid RGB change",
    )
    if alpha == 0.0:
        return rgb
    return rgb + alpha * (rgb @ w[:3] + w[3])


def curve(knots):
    """Turn two chroma observations into a luma-preserving affine reference."""
    lo, hi = chroma(np.asarray(knots, dtype=float))
    slope = (hi - lo) / (KNOTS[1] - KNOTS[0])
    shift = lo - KNOTS[0] * slope
    matrix = palette.LUMA[:, None] * (1 + slope) - np.eye(3)
    return np.vstack([matrix, shift])


def bands(rgb):
    pixels = palette.display(rgb).reshape(-1, 3)
    y = palette.luma(pixels)
    result = []
    for k in KNOTS:
        mask = np.abs(y - k) <= 0.10
        result.append(
            np.median(pixels[mask] - y[mask, None], axis=0).tolist()
            if mask.sum() >= 100
            else None
        )
    return result


def reference_rows(cache, dev):
    result = []
    for r in dev:
        effect = r["effect"]
        require(r["scene"] in render.FOLDS["dev"], "non-development reference")
        if r["on_grade"] != 2 or effect == "silver":
            continue
        image = render.load(cache, r["scene"], effect, r["action"])
        result.append(
            {
                "scene": r["scene"],
                "effect": effect,
                "action": r["action"],
                "bands": bands(image),
            }
        )
    return result


def references(rows):
    result = {"silver": {"knots": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], "counts": []}}
    for effect in ("sepia", "cyan"):
        knots, counts = [], []
        for k in range(2):
            values = []
            for i in render.FOLDS["dev"]:
                local = [
                    r["bands"][k]
                    for r in rows
                    if r["scene"] == i
                    and r["effect"] == effect
                    and r["bands"][k] is not None
                ]
                if local:
                    values.append(np.median(local, axis=0))
            require(len(values) >= 3, "too few complete development scenes for tint")
            counts.append(len(values))
            knots.append(chroma(np.median(values, axis=0)).tolist())
        result[effect] = {"knots": knots, "counts": counts}
    return result


def goals(reference):
    require(set(reference) == set(palette.PRINTS), "different styles")
    return {e: curve(reference[e]["knots"]) for e in palette.PRINTS}


def area_fields(cache, jobs):
    return np.stack([prints.area(render.load(cache, *job)) for job in jobs])


def inputs(negative):
    return np.stack([prints.features(x) for x in negative])


def full_gram(rgb):
    x = prints.features(rgb.reshape(-1, 3))
    return x.T @ x


def codes(x):
    """Exactly represent the displayed RGB byte values using floating-point integers."""
    # Match the pipeline's FP32 rounding on both sides. Multiplying FP32
    # and FP64 values by 255 before unifying them can change ties at OFF.
    visible = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    return np.rint(visible * 255).astype(np.float64)


def dots(a, b):
    """Scalar products of displayed RGB differences, exactly integral at this size."""
    return int(np.einsum("i,i->", a.ravel(), b.ravel()))


def moments(x, base, target, w):
    delta = codes(edit(x, w)) - base
    return dots(target, delta), dots(delta, delta)


def displayed(energy, cross, output, side=512):
    """Score visible changes after clipping and quantization. Keep weak opportunities."""
    energy, cross, output = np.broadcast_arrays(
        *[np.array(x, dtype=np.float64) for x in (energy, cross, output)]
    )
    require(
        np.isfinite(energy + cross + output).all()
        and (energy >= 0).all()
        and (output >= 0).all()
        and (cross**2 <= energy * output * (1 + 1e-12)).all(),
        "invalid pixel sums",
    )
    strong = energy >= (255 * MIN_RMS) ** 2 * side**2 * 3
    den = np.maximum(1.0, energy)
    gain = cross / den
    spill = np.sqrt(np.maximum(0, output / den - gain**2))
    return strong & pixels.passing(gain, spill), gain, spill, strong


def summary(good):
    """Every fourth evaluation scene belongs to a given family."""
    good = np.asarray(good, dtype=bool)
    require(good.shape in ((24,), (64,)), "wrong evaluation count")
    groups = good.reshape(-1, 4).sum(axis=0)
    return {
        "working": bool(good.mean() >= 0.80 and groups.min() >= len(good) // 8),
        "passing": int(good.sum()),
        "by_group": groups.tolist(),
    }
