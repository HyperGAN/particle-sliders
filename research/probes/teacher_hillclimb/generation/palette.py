"""Cheap measurements for print-style proposals, independent of the blind votes."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..archive import require
from ..policy import evidence
from . import menu, render

PRINTS = ("silver", "sepia", "cyan")
LUMA = np.array([0.299, 0.587, 0.114])
HEAD = (
    "scene",
    "effect",
    "action",
    "off",
    "on",
    "quality",
    "matched",
    "off_grade",
    "on_grade",
    "valid",
)


def display(data):
    """Use the pipeline's RGB clipping and 8-bit rounding for visible judgments."""
    return np.rint(np.clip(data, 0.0, 1.0) * 255).astype(np.float64) / 255


def luma(rgb):
    return rgb @ LUMA


def small(y):
    require(
        y.ndim == 2 and all(d % 16 == 0 for d in y.shape),
        "need a complete 16 by 16 layout",
    )
    return y.reshape(16, y.shape[0] // 16, 16, y.shape[1] // 16).mean(axis=(1, 3))


def correlation(a, b):
    x = (a - a.mean()).ravel()
    y = (b - b.mean()).ravel()
    return float((x @ y) / max(1e-12, np.linalg.norm(x) * np.linalg.norm(y)))


@dataclass(frozen=True)
class Image:
    layout: np.ndarray
    contrast: float
    extreme: float
    chroma: float
    colored: float
    red_blue: float
    warm: float
    cold: float
    scatter: float

    @property
    def readable(self):
        return self.contrast >= 0.07 and self.extreme <= 0.60


def describe(rgb):
    """Measure the displayed image. For one-channel prints color varies with tone."""
    y = luma(rgb)
    delta = rgb[:, :, 0] - rgb[:, :, 2]
    spread = np.ptp(rgb, axis=-1)
    # RMS deviations from the local palette within 16 lightness bands.
    # A red subject in a blue background differs from a uniformly tinted print.
    group = np.minimum((16 * y).astype(int), 15).ravel()
    n = np.bincount(group, minlength=16)
    color = (rgb - y[:, :, None]).reshape(-1, 3)
    scatter = 0.0
    for channel in color.T:
        sums = np.bincount(group, weights=channel, minlength=16)
        scatter += np.square(channel - (sums / np.maximum(n, 1))[group]).mean()
    return Image(
        small(y),
        float(y.std()),
        float(((y < 0.02) | (y > 0.98)).mean()),
        float(spread.mean()),
        float((spread > 0.10).mean()),
        float(delta.mean()),
        float(np.clip(delta / 0.10, 0.0, 1.0).mean()),
        float(np.clip(-delta / 0.10, 0.0, 1.0).mean()),
        float(np.sqrt(scatter / 3)),
    )


def reading(img, effect):
    """A scalar effect estimate and a stricter ordinal check on the same pixels."""
    if effect == "silver":
        strength = np.clip(1 - img.chroma / 0.16, 0.0, 1.0) ** 2
        clear = img.chroma <= 0.04 and img.colored <= 0.01
    elif effect in ("sepia", "cyan"):
        sign = 1 if effect == "sepia" else -1
        coverage = img.warm if sign == 1 else img.cold
        purity = np.clip(sign * img.red_blue / max(img.chroma, 1e-12), 0.0, 1.0)
        strength = (
            coverage * purity * np.clip(1 - (img.scatter - 0.012) / 0.09, 0.0, 1.0) ** 2
        )
        clear = (
            coverage >= 0.45
            and purity >= 0.80
            and img.scatter <= 0.04
            and strength >= 0.36
        )
    else:
        raise ValueError(effect)
    grade = -1 if not img.readable else 2 if clear else int(strength >= 0.23)
    return round(float(strength), 6), grade


def measure(neutral, candidate, effect):
    off, a = reading(neutral, effect)
    on, b = reading(candidate, effect)
    match = round(max(0.0, min(1.0, correlation(neutral.layout, candidate.layout))), 6)
    error = np.abs(neutral.layout - candidate.layout).mean()
    quality = round(float(np.clip(1 - error, 0.0, 1.0)), 6)
    valid = (
        neutral.readable
        and candidate.readable
        and off <= 0.35
        and on > off
        and min(quality, match) >= 0.5
    )
    return off, on, quality, match, a, b, int(valid)


def table(source, indices, effects=PRINTS):
    rows = []
    for i in indices:
        off = describe(display(render.load(source, i)))
        for effect in effects:
            for k in range(menu.ACTIONS):
                on = describe(display(render.load(source, i, effect, k)))
                rows.append(
                    dict(
                        zip(
                            HEAD, [i, effect, k, *measure(off, on, effect)], strict=True
                        )
                    )
                )
    return rows


def save(path, rows):
    with Path(path).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=HEAD, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with Path(path).open() as file:
        reader = csv.DictReader(file)
        require(tuple(reader.fieldnames) == HEAD, "changed measurement columns")
        rows = list(reader)
    for r in rows:
        for k in ("scene", "action", "off_grade", "on_grade", "valid"):
            r[k] = int(r[k])
        for k in ("off", "on", "matched", "quality"):
            r[k] = float(r[k])
    return rows


def panel(rows, indices, effect):
    subset = [r for r in rows if r["effect"] == effect and r["scene"] in indices]
    require(
        [(r["scene"], r["action"]) for r in subset]
        == [(i, a) for i in indices for a in range(menu.ACTIONS)],
        "missing or unordered menu",
    )

    def column(key):
        return np.array([r[key] for r in subset]).reshape(-1, menu.ACTIONS)

    off = column("off")
    require((off == off[:, :1]).all(), "different neutral score")
    grades = evidence(column("off_grade"), column("on_grade"))
    return menu.Menu(
        np.asarray(indices) % 4,
        off[:, 0],
        column("on"),
        column("quality"),
        column("matched"),
        column("valid").astype(bool),
        grades,
    )
