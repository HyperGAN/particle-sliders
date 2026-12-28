"""Show the first two-part estimate of each kind before training."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import archive, pixels
from ..archive import require
from . import accent, accent_game, breadth, few_pairs, quantized, simulate, votes


def examples(source):
    plan = source / accent_game.PLAN
    require(
        archive.digest(plan.read_bytes()) == accent_game.FROZEN, "different tint study"
    )
    rows = {
        (int(r[2]), r[3]): dict(zip(accent_game.COLUMNS, r, strict=True))
        for r in votes.records(plan, accent_game.COLUMNS)
    }
    for j, (effect, name) in enumerate(
        zip(pixels.EFFECTS, ("Trails", "Cyanotype"), strict=True)
    ):
        seed = 2110000 + 1000 * j
        t = simulate.draw(effect, "scarce", seed, n=breadth.STREAM)
        request, goal = accent.compound(t)
        _, g, pos, _ = few_pairs.draw(request, 8, source=source)
        weights = [goal]
        for arm, item in accent_game.options(request, source):
            require(
                item.weight is not None
                and item.record()[-1] == rows[seed, arm]["targets_sha256"],
                "estimate differs from the purchase",
            )
            weights.append(item.weight)
        _, w, pruned, protected = weights
        _, impact, size = accent.contributions(g.gram.mean(0), w)
        relative = np.linalg.norm(w[j]) / np.linalg.norm(w, axis=1).max()
        require(
            relative < 0.5
            and not pruned[j].any()
            and protected[j].any()
            and impact[j] / size >= 0.1
            and accent.evidence(g, pos)[j] <= 0.25,
            "not a protected feature",
        )
        yield (
            name,
            seed,
            weights,
            (relative, impact[j] / size, accent.evidence(g, pos)[j]),
        )


def figure(data):
    paper = "#f8f7f1"
    ink, muted, plum, teal = "#112d38", "#48616b", "#8c385a", "#006858"
    canvas = Image.new("RGB", (1084, 1080), paper)
    draw = ImageDraw.Draw(canvas)
    fonts = {n: ImageFont.load_default(size=n) for n in (17, 19, 21, 23, 27, 34)}

    def label(x, y, s, size=21, color=ink, anchor="lm"):
        draw.text((x, y), s, fill=color, font=fonts[size], anchor=anchor)

    label(30, 40, "When a weak feature colors a large area", 34)
    label(
        30,
        86,
        "The same eight pairs give three estimates. Here we apply each one directly.",
        23,
        muted,
    )
    centers = (310, 526, 742, 958)
    for x, s, col in zip(
        centers,
        ("Requested", "Plain", "Pruned", "Protected"),
        (ink, ink, plum, teal),
        strict=True,
    ):
        label(x, 143, s, 23, col, "mm")
    gray, features = pixels.drawing(2, 1, 0)
    for j, (name, seed, filters, values) in enumerate(data):
        top = 170 + 414 * j
        draw.line((30, top, 1054, top), fill="#c8d1cd", width=2)
        label(30, top + 50, name, 27)
        label(30, top + 86, f"Draw {seed}", 17, muted)
        label(30, top + 157, "Absolute", 19, muted)
        label(30, top + 184, "error below", 19, muted)
        for k, (s, v) in enumerate(
            zip(("Coefficient", "Response", "Variation"), values, strict=True)
        ):
            label(30, top + 249 + 40 * k, s, 19)
            label(196, top + 249 + 40 * k, f"{v:.1%}", 19, teal, "rm")
        rgb = (
            quantized.displayed(gray + features @ np.stack(filters))
            .astype("uint8")
            .reshape(4, 64, 64, 3)
        )
        for x, tile in zip(centers, rgb, strict=True):
            canvas.paste(
                Image.fromarray(tile).resize((192, 192), Image.Resampling.NEAREST),
                (x - 96, top + 16),
            )
            error = np.clip(6 * np.abs(tile.astype(int) - rgb[0]), 0, 255).astype(
                "uint8"
            )
            canvas.paste(
                Image.fromarray(error).resize((128, 128), Image.Resampling.NEAREST),
                (x - 64, top + 230),
            )
        label(
            30,
            top + 386,
            "The small coefficient for the wash matters across most of the background."
            if j == 0
            else "Removing the paper color makes the center too bright. The error shows up in yellow.",
            19,
            muted,
        )

    draw.line((30, 998, 1054, 998), fill="#c8d1cd", width=2)
    label(
        30,
        1024,
        "Below each image, black means an exact display match. Differences are magnified six times.",
        19,
    )
    label(
        30,
        1053,
        "The three percentages describe the feature in the plain estimate on the purchased subjects.",
        19,
        muted,
    )
    return canvas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    figure(examples(args.source)).save(args.out / "accent.png")
