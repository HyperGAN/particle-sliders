"""Apply the measured Moonprint filters to RGB pixels or build the offline comparison."""

import argparse
import base64
import io
import json
from functools import cache
from numbers import Real
from pathlib import Path
from types import MappingProxyType

import numpy as np
from PIL import Image

from .. import archive
from ..archive import require
from . import color, donor_check, donors, print_agreement, print_chart, simulate


@cache
def filters(source=simulate.DATA):
    """The game uses the first training seed in each arm. Never pick the best seed."""
    weights = donor_check.filters(donors.table(source))
    for w in weights.values():
        w.flags.writeable = False
    return MappingProxyType(weights)


def apply(image, *, method="fast_approved", strength=1.0, source=simulate.DATA):
    """A displayed RGB image in, a displayed RGB image out. Preserve alpha separately."""
    x = np.asarray(image)
    weights = filters(source)
    require(method in weights, "unknown print")
    require(
        x.ndim == 3
        and min(x.shape) > 0
        and x.shape[2] in (3, 4)
        and x.dtype == np.uint8,
        "expected RGB or RGBA bytes",
    )
    require(
        isinstance(strength, Real) and 0 <= strength <= 2 and np.isfinite(strength),
        "use a strength from 0 to 2",
    )
    result = x.copy()
    if strength and method != "identity":
        for a in range(0, len(x), 128):
            rows = slice(a, a + 128)
            rgb = x[rows, :, :3].astype(np.float64) / 255.0
            result[rows, :, :3] = color.codes(
                color.edit(rgb, weights[method], strength)
            ).astype(np.uint8)
    return result


def sample():
    """An analytic color chart with continuous highlights, shadows and flat swatches."""
    width, height = 780, 520
    y, x = np.mgrid[:height, :width] / height

    def cover(value):
        return np.clip(value * height + 0.5, 0.0, 1.0)[..., None]

    def mix(a, b, t):
        return a + (b - a) * t

    wall = np.array([0.67, 0.80, 0.83]) * (1.1 - 0.34 * x + 0.14 * y)[..., None]
    floor = np.array([0.94, 0.83, 0.72]) * (1.01 + 0.07 * x - 0.15 * y)[..., None]
    surface = mix(wall, floor, cover(y - 0.475))
    surface *= (0.68 + 0.32 * np.clip(0.5 + (1.34 - x - y * 0.68) * 11, 0.0, 1.0))[
        ..., None
    ]
    # Back to front, in units of image height.
    shapes = [
        (0.76, 0.355, 0.27, [0.08, 0.62, 0.64], 0),
        (0.355, 0.52, 0.238, [0.92, 0.28, 0.11], 1),
        (1.115, 0.54, 0.178, [1.0, 0.69, 0.11], 2),
        (0.81, 0.706, 0.124, [0.18, 0.22, 0.32], 0),
    ]
    for cx, cy, r, _, _ in shapes:
        u, v = (x - cx) / r, (y - cy - r * 0.93) / r
        shade = 0.37 * np.exp(-(((u - 0.6) / 1.20) ** 2) - (v / 0.205) ** 2)
        edge = 0.59 * np.exp(-((u / 0.48) ** 2) - (v / 0.13) ** 2)
        surface *= (1 - shade)[..., None] * (1 - edge)[..., None]
    for cx, cy, r, tint, pattern in shapes:
        u, v = (x - cx) / r, (y - cy) / r
        z = np.sqrt(np.maximum(0.0, 1 - u * u - v * v))
        normal = -0.47 * u - 0.72 * v + 0.51 * z
        light = 0.20 + 0.84 * np.clip(normal, 0.0, 1.0)
        reflected = np.maximum(v, 0.0) ** 2 * 0.23
        base = np.asarray(tint)
        if pattern == 1:
            band = np.abs(0.32 * u + v + 0.21 * z)
            base = mix(base, np.array([0.98, 0.89, 0.72]), cover((0.15 - band) * r))
            base = mix(
                base,
                np.array([0.28, 0.13, 0.12]),
                cover((0.021 - np.abs(band - 0.23)) * r),
            )
        if pattern == 2:
            band = np.cos(24 * (v - 0.32 * u + 0.49 * z))
            base = mix(
                base, np.array([0.99, 0.88, 0.67]), cover((band - 0.54) * r / 24)
            )
        highlight = np.maximum(0.0, -0.27 * u - 0.41 * v + 0.87 * z) ** 64
        glow = (1 - z) ** 4
        sphere = (
            light[..., None] * base
            + reflected[..., None] * np.array([0.98, 0.75, 0.58])
            + highlight[..., None] * 0.72
            + glow[..., None] * 0.17
        )
        surface = mix(surface, sphere, cover((1 - np.hypot(u, v)) * r))
    # The first eight swatches are neutral. The other six check saturated colors.
    surface[-60:] = 0.06
    for i, c in enumerate(print_chart.swatches(np.zeros((4, 3)))):
        left = 12 + 54 * i
        surface[-48:-12, left : left + 52] = (
            np.frombuffer(bytes.fromhex(c[1:]), dtype=np.uint8) / 255
        )
    return color.codes(surface).astype(np.uint8)


def uri(rgb):
    image = io.BytesIO()
    Image.fromarray(rgb).save(image, format="PNG")
    return "data:image/png;base64," + base64.b64encode(image.getvalue()).decode("ascii")


def page(source, measurements):
    template = Path(__file__).with_suffix(".html").read_text()
    values = {
        "image": uri(sample()),
        "filters": {k: w.ravel().tolist() for k, w in filters(source).items()},
        "scores": measurements,
    }
    return template.replace(
        "/*MEASURED*/null", json.dumps(values, separators=(",", ":"), allow_nan=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    scores = print_agreement.evaluate(args.source)
    require(
        scores == archive.read(args.source / "print-agreement.json"),
        "different reader checks",
    )
    (args.out / "cyanotype.html").write_text(page(args.source, scores))
