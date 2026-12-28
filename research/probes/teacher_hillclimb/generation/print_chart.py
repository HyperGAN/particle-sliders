"""Show actual first-fit transformations, independent of the blind inspection."""

import argparse
from pathlib import Path

import numpy as np

from ..archive import require
from . import (
    chart_readout,
    color,
    confirm,
    marginal,
    palette,
    positive_readout,
    readout,
    simulate,
    standards,
)

ROWS = {
    "original/mean": "Game on paired photos",
    "common/photo_mean": "One map on photos",
    "common/chart_mean": "One map on charts",
    "ridge/mean": "Paired map, applied",
    "positive/clear": "64 positives, graded",
    "positive/all": "64 positives, all",
    "positive/suffix": "32 positives, graded",
    "positive/neutral": "32 neutrals only",
}


def swatches(w):
    """Use the same displayed codes as the image readout at 1×."""
    gray = np.repeat(np.linspace(0.05, 0.95, 8)[:, None], 3, axis=1)
    rgb = np.vstack([gray, 0.15 + 0.70 * np.eye(3), 0.85 - 0.70 * np.eye(3)])
    codes = np.rint(palette.display(color.edit(rgb, w)) * 255).astype(np.uint8)
    return ["#" + bytes(row).hex() for row in codes]


def collect(source):
    # Both panels carry independent measurements of the original game and ridge.
    data = {}
    for design in (chart_readout.DESIGN, positive_readout.DESIGN):
        result, _ = readout.scored(None, source, design=design)
        for (case, learner, seed, w), row in zip(
            design.table(source), result, strict=True
        ):
            key = f"{case.arm}/{case.target}"
            if key not in ROWS or not design.inspect(case, learner, seed):
                continue
            k = (key, case.effect, case.block)
            value = (None if w is None else swatches(w), row["visible"])
            require(k not in data or data[k] == value, "different print measurements")
            data[k] = value
    require(len(data) == len(ROWS) * len(confirm.CELLS), "missing first fits")
    return data


def chart(data, goals):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1110" height="654" viewBox="0 0 1110 654" role="img" aria-labelledby="t d">',
        '<title id="t">What each print does to the same fourteen colors</title>',
        '<desc id="d">The first collection supplies each strip. Counts show how many first fits passed on held-out photographs across all four collections per tint.</desc>',
        '<rect width="1110" height="654" rx="15" fill="#f6f6f1"/>',
        '<g fill="#15282a" font-family="system-ui,sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def label(x, y, message, size=18, bold=False):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 500}">{message}</text>'
        )

    def strip(x, y, colors):
        if colors is None:
            label(x, y, "No filter", 16)
            return
        for i, tone in enumerate(colors):
            left = x + 23 * i + 8 * (i >= 8)
            svg.append(
                f'<rect x="{left}" y="{y - 21}" width="23" height="30" fill="{tone}"/>'
            )

    label(25, 42, "What each print does to the same colors", 28, True)
    label(
        25,
        73,
        "Strips show collection 1 at 1×. Counts show first fits passing on the 64 test photographs across all four collections.",
    )
    label(25, 119, "Teaching method", 19, True)
    label(25, 164, "Input colors", 18, True)
    label(25, 207, "Reference", 18, True)
    ys = [263, 306, 349, 392, 448, 491, 534, 577]
    for y in (230, 416):
        svg.append(f'<path d="M25 {y} H1084" stroke="#bdcbc6"/>')
    for y, name in zip(ys, ROWS.values(), strict=True):
        label(25, y, name)

    for x, e, label_text in zip(
        (260, 686), marginal.TINTS, ("Sepia", "Cyanotype"), strict=True
    ):
        label(x, 119, label_text, 19, True)
        label(x + 345, 119, "Fits", 17, True)
        strip(x, 164, swatches(np.zeros((4, 3))))
        strip(x, 207, swatches(goals[e]))
        for y, key in zip(ys, ROWS, strict=True):
            cells = [data[key, e, b] for b in confirm.BLOCKS]
            strip(x, y, cells[0][0])
            count = sum(c[1] for c in cells)
            label(x + 345, y, f"{count} / 4", 18, True)
    label(
        25,
        632,
        "Each row starts from the input colors. The right six patches show what happens to strongly colored objects.",
        17,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "prints.svg").write_text(
        chart(collect(args.source), standards.standards(args.source))
    )
