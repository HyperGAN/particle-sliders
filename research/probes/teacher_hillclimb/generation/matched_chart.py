"""Plot first-fit success and its price on the same 1,000 requests."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .. import archive
from ..archive import require
from . import simulate

PLANS = {
    "balanced": ("Original", "24 starts, three edits each"),
    "breadth": ("Wider", "32 starts, two edits each"),
    "agreement": ("Agreement", "Same pool, new ranking"),
    "full": ("Full", "Full review, robust estimate"),
    "reference": ("Stop at 16", "16 eligible pairs"),
    "small": ("Stop at 12", "12 eligible pairs, shrinkage"),
}


def read(source):
    record = archive.read(source / "retaught.json")
    early = archive.read(source / "few.json")
    game, direct = record["game"]["counts"], record["direct"]["counts"]
    for label, counts in (("game", game), ("direct", direct)):
        for key in ("clean", "small", "reference", "full"):
            first = early[label]["counts"][key]
            require(
                all(
                    first[k] == counts[key][k]
                    for k in ("joint", "wrong", "renders", "short")
                ),
                "different price trial",
            )
    for k in PLANS:
        a, b = game[k], direct[k]
        require(
            0 < a["renders"] == b["renders"] <= 96000
            and 0 <= a["short"] == b["short"] <= 1000
            and all(
                0 <= m["joint"] <= min(m["drawings"], m["photos"])
                and max(m["drawings"], m["photos"]) <= 1000 - m["short"]
                for m in (a, b)
            ),
            "inconsistent counts",
        )
    return game, direct, record["game"]["controls"]


def chart(game, direct, controls):
    s = 2
    w, h = 1192, 884
    paper = "#fbfaf5"
    ink = "#172f39"
    grey = "#425862"
    teal = "#006b5b"
    cost = "#9b5116"
    out = Image.new("RGB", (w * s, h * s), paper)
    draw = ImageDraw.Draw(out)
    sizes = {
        n: ImageFont.load_default(size=n * s)
        for n in (17, 18, 19, 20, 21, 22, 24, 27, 30, 36)
    }

    def text(x, y, value, n=20, color=ink, right=False):
        face = sizes[n]
        at = (x * s, y * s)
        anchor = "rm" if right else "lm"
        width = draw.textlength(str(value), font=face)
        require(
            (0 <= at[0] - width if right else at[0] + width < s * w),
            "label outside chart",
        )
        draw.text(at, str(value), fill=color, font=face, anchor=anchor)

    def box(x1, y1, x2, y2, color):
        draw.rectangle(tuple(round(x * s) for x in (x1, y1, x2, y2)), fill=color)

    def bar(start, y, width, share, shade):
        box(start, y - 8, start + width, y + 8, "#dde4e1")
        if share:
            box(start, y - 8, start + share * width, y + 8, shade)

    text(32, 43, "What worked on the first try?", 36)
    text(
        33,
        89,
        "1,000 requests   /   Two simulated edits   /   All trained filters use 16 adaptive examples",
        22,
        grey,
    )
    box(32, 120, 1160, 122, "#a3b2b2")
    text(32, 155, "How we picked the pairs", 21)
    text(357, 155, "Mean renders", 21, cost)
    text(605, 155, "Passed after training", 21, teal)
    text(1158, 155, "Direct", 21, ink, True)

    for j, (k, (title, sub)) in enumerate(PLANS.items()):
        y = 224 + 89 * j + (24 if j > 2 else 0)
        if j == 3:
            box(32, y - 57, 1160, y - 55, "#cad2ce")
        a = game[k]
        n = a["joint"]
        price = a["renders"] / 1000
        text(32, y - 13, title, 24)
        text(32, y + 17, sub, 18, grey)
        bar(357, y, 125, price / 96, cost)
        text(559, y, f"{price:.2f}", 21, cost, True)
        bar(605, y, 333, n / 1000, teal)
        text(1021, y, f"{n:,}", 24, teal, True)
        text(1158, y, f"{direct[k]['joint']:,}", 22, ink, True)

    box(32, 747, 1160, 749, "#a3b2b2")
    text(
        32,
        780,
        "Pass = one filter works at 1x on both drawings and photographic shapes. Short collections fail.",
        20,
    )
    text(32, 819, "Direct uses the same estimate without training.", 20)
    value = game["clean"]["joint"]
    note = "passed" if controls else "missed the control criteria"
    text(
        32,
        854,
        f"Perfect examples     {value:,} of 1,000 trained fits succeeded. The control {note}.",
        19,
        grey,
    )
    return out.resize((w, h), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    chart(*read(a.source)).save(a.out / "matched.png")
