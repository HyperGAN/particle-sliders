"""Draw the useful-teacher limits, keeping all counts on one visual reference."""

import argparse
from pathlib import Path

from .. import archive
from ..archive import require
from ..policy import COUNT
from .simulate import DATA

NAMES = {
    "sunlight": "Stained-glass sunlight",
    "cyanotype": "Moonprint cyanotype",
    "gravity": "Gravity reversal",
    "prismatic": "Prismatic echoes",
    "iris": "Stained-glass irises",
}
KEY = (
    ("#106958", "Selected by paired review"),
    ("#5c8fc4", "Also available in the valid pool"),
    ("#ecae44", "Excluded by quality or match"),
    ("#ac7c9e", "Other exclusions"),
    ("#e3e7e9", "Missing even with every option"),
)


def levels(source):
    selected = archive.read(source / "limited.json")["primary"]["concepts"]
    menus = archive.read(source / "supply.json")["concepts"]
    require(menus.keys() == selected.keys() == NAMES.keys(), "different concepts")
    for k, label in NAMES.items():
        stages = menus[k]["majority"]["stages"]
        counts = [
            selected[k]["full"]["useful"],
            *(stages[key]["ceiling"] for key in ("valid", "gain", "all")),
            COUNT,
        ]
        require(sorted(counts) == counts and counts[0] >= 0, "invalid bounds")
        yield label, counts


def chart(source):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="538" viewBox="0 0 900 538" role="img" aria-labelledby="title desc">',
        '<title id="title">Where the 80 Anima teacher slots went</title>',
        (
            '<desc id="desc">Five collections with sixteen slots each. Each square is one slot. '
            "Only green represents selected useful pairs. The other colors show hindsight limits.</desc>"
        ),
        '<rect width="900" height="538" rx="14" fill="#fafbf9"/>',
        '<g fill="#142d34" font-family="Arial, sans-serif">',
    ]

    def label(x, y, words, size=19, bold=False):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}">{words}</text>'
        )

    def square(x, y, side, tier):
        parts.append(
            f'<rect x="{x}" y="{y}" width="{side}" height="{side}" rx="3" fill="{KEY[tier][0]}"/>'
        )

    label(28, 45, "How many useful teachers could each request supply?", 29, True)
    label(
        28,
        78,
        "One square per slot. The last column includes every rejected option.",
        20,
    )
    label(750, 117, "ALL OPTIONS", 15, True)
    totals = [0] * len(KEY)
    for i, (name, counts) in enumerate(levels(source)):
        y = 131 + 43 * i
        label(28, y + 21, name, 19, True)
        for j in range(COUNT):
            tier = next(k for k, n in enumerate(counts) if j < n)
            totals[tier] += 1
            square(248 + 30 * j, y, 26, tier)
        label(770, y + 21, f"{counts[-2]} / {COUNT}", 20, True)
    parts.append('<path d="M28 356 H872" stroke="#ccd6d5"/>')
    for i, ((_, desc), total) in enumerate(zip(KEY, totals, strict=True)):
        x = 28 + 427 * (i // 3)
        y = 377 + 36 * (i % 3)
        square(x, y, 20, i)
        label(x + 31, y + 17, total, 19, True)
        label(x + 70, y + 17, desc, 18)
    label(
        28,
        508,
        "702 recorded edits  ·  2 of 3 complete AI votes  ·  Each scene counts at most once.",
        18,
    )
    return "\n".join([*parts, "</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=DATA)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "supply.svg").write_text(chart(args.source), encoding="utf-8")
