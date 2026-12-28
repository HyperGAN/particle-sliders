"""Inspect the same paid filter before training and after both demonstrations."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import archive, pixels
from ..archive import require
from ..policy import COUNT
from . import geometry, quantized, simulate, stock, units, votes
from . import recovery as r
from . import recovery_readout as rr


def read(source, index):
    """Use the same draw number within the first condition for each edit."""
    require(0 <= index < min(r.N.values()), "draw out of range")
    photos = geometry.bank(
        archive.read(source / rr.FILE),
        rr.FOLD,
        archive.read(source / "subjects-test.json")["source"],
    )
    weights = iter(stock.read_exports(source, False, r.TAG))
    scores = iter(votes.records(source / "recovery.csv", [*stock.HEAD, *rr.METRICS]))
    totals, counts, samples = Counter(), Counter(), {}
    for panel, c, e, seed in r.tasks():
        show = seed % 1000 == index and e not in samples
        if show:
            drawings, maps = r.collect(source, panel, c, e, seed)
            w = maps["paid"].weight
            samples[e] = [seed, w, []]
        totals[e] += 1
        for arm in r.ARMS[panel]:
            row, score = next(weights), next(scores)
            require(
                row[:4] == [c, e, str(seed), arm]
                and row[: len(stock.HEAD)] == score[: len(stock.HEAD)],
                "different fit or score",
            )
            if arm not in ("fixed_paid", "paid"):
                continue
            metrics = list(map(int, score[len(stock.HEAD) :]))
            counts[e, arm] += metrics[2]
            if show:
                fitted = None
                if int(row[4]) == COUNT:
                    fitted = np.array(row[len(stock.HEAD) :], float).reshape(13, 3)
                require(
                    (w is None) == (fitted is None)
                    and r.score((drawings, photos), e, fitted) == metrics,
                    "incorrect example",
                )
                samples[e][-1].append(fitted)
    require(next(weights, None) is None and next(scores, None) is None, "extra fits")
    return [
        (e, *samples[e], totals[e], [counts[e, a] for a in ("fixed_paid", "paid")])
        for e in units.EFFECTS
    ]


def figure(rows):
    """Render the unmodified 1× outputs. All counts use the two full test banks."""
    out = Image.new("RGB", (1260, 1380), "#f8f7f1")
    d = ImageDraw.Draw(out)
    ink, muted = "#112d38", "#48616b"
    teal, plum = "#006858", "#8c385a"
    fonts = {n: ImageFont.load_default(size=n) for n in (17, 19, 21, 25, 33)}

    def text(x, y, s, n=19, color=ink, anchor="lm"):
        d.text((x, y), s, font=fonts[n], fill=color, anchor=anchor)

    text(26, 40, "What changes when we teach the same filter differently?", 33)
    text(
        26,
        86,
        "One drawing at nominal strength. Both fits use the same estimate, training seed and 128 updates.",
        21,
        muted,
    )
    headings = ("Requested", "Estimate", "Fixed", "Adaptive")
    colors = (ink, ink, plum, teal)
    centers = (283, 473, 663, 853)
    for cx, title, color in zip(centers, headings, colors, strict=True):
        text(cx, 145, title, 21, color, "mm")
    text(26, 145, "Edit", 21)
    text(976, 145, "Passed both tests", 21)
    gray, x = pixels.drawing(2, 1, 0)
    names = ("Outlines", "Cyanotype", "Interior", "Rim", "Shifted copy", "Background")
    for j, (name, row) in enumerate(zip(names, rows, strict=True)):
        e, seed, estimate, fits, total, wins = row
        y = 174 + j * 188
        d.line((26, y, 1232, y), fill="#c8d1cd", width=2)
        text(26, y + 73, name, 25)
        text(26, y + 109, f"Draw {seed}", 17, muted)
        for cx, w in zip(centers, (units.goal(e), estimate, *fits), strict=True):
            if w is None:
                text(cx, y + 94, "Short set", 19, muted, "mm")
                continue
            rgb = quantized.displayed(gray + x @ w).astype("uint8")
            tile = Image.fromarray(rgb.reshape(64, 64, 3))
            out.paste(
                tile.resize((320, 320), Image.Resampling.NEAREST).reduce(2),
                (cx - 80, y + 14),
            )
        for i, n in enumerate(wins):
            z = y + 48 + i * 65
            color = colors[2 + i]
            text(976, z, headings[2 + i], 19, color)
            text(1230, z, f"{n} / {total}", 19, color, "rm")
            d.rectangle((976, z + 18, 1229, z + 30), fill="#e1e5dd")
            if n:
                d.rectangle(
                    (976, z + 18, 975 + round(254 * n / total), z + 30), fill=color
                )
    d.line((26, 1302, 1232, 1302), fill="#c8d1cd", width=2)
    text(
        26,
        1340,
        "Bars include every request for the edit. A pass requires 52 of 64 scenes and 8 per group on each test.",
        19,
        muted,
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--index", type=int, choices=range(min(r.N.values())), default=0)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    figure(read(args.source, args.index)).save(args.out / "recovery.png")
