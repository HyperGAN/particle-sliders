"""The first rare interior draw, chosen from the purchased menu before game training."""

import argparse
from html import escape
from pathlib import Path

import numpy as np

from .. import archive
from ..archive import require
from . import mode_game as game
from . import region, simulate, stream, votes


def example(source):
    # Take the first precommitted occurrence, independent of trained results.
    c, e, seed = next(k for k in game.tasks() if k[:2] == ("rare", "interior"))
    t = region.draw(region.photos(source), c, e, seed)
    paid = stream.purchase(t, t.menu, 24)
    require(
        archive.digest((source / game.PLAN).read_bytes()) == game.FROZEN,
        "unexpected plan",
    )
    rows = {
        row[3]: dict(zip(game.COLUMNS, row, strict=True))
        for row in votes.records(source / game.PLAN, game.COLUMNS)
        if int(row[2]) == seed
    }
    ids = np.flatnonzero(paid).tolist()
    require(
        len(ids) == len(paid) == 24 and game.rg.encode(ids) == rows["minority"]["paid"],
        "different scene order",
    )
    eligible = {k for k in ids if t.menu.valid.flat[k]}
    right = {k for k in eligible if t.correct.flat[k]}

    def selected(arm, key="selected"):
        return set(map(int, rows[arm][key].split()))

    groups = [
        eligible,
        selected("group"),
        selected("minority"),
        selected("minority", "direction"),
    ]
    checks = [
        (ids.index(int(k)) + 1, int(answer), int(k) in right)
        for k, answer in zip(
            rows["minority"]["inspections"].split(),
            rows["minority"]["votes"],
            strict=True,
        )
    ]
    require(
        [len(row & right) for row in groups] == [4, 0, 3, 3] and len(checks) == 4,
        "different illustration",
    )
    return ids, groups, right, checks


def figure(source):
    ids, groups, right, checks = example(source)
    ink, muted, orange, blue = "#182b40", "#4c6073", "#ae4809", "#476587"
    body = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 516" width="1120" height="516" role="img" aria-labelledby="title desc">',
        '<title id="title">How a correct minority disappeared before review</title>',
        '<desc id="desc">Of 21 eligible edits only four placed the amber light inside. The original rank kept zero. Removing the agreement bonus kept three and all three supplied the final direction.</desc>',
        '<rect width="1120" height="516" rx="18" fill="#f8fafc"/>',
        '<g font-family="system-ui,sans-serif">',
    ]

    def text(x, y, msg, size=16, bold=False, color=ink, anchor="start"):
        body.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 450}">{escape(str(msg))}</text>'
        )

    def mark(x, y, target):
        if target:
            body.append(f'<circle cx="{x}" cy="{y}" r="9" fill="{orange}"/>')
        else:
            body.append(
                f'<circle cx="{x}" cy="{y}" r="8" stroke="{blue}" stroke-width="3" fill="none"/>'
            )

    text(28, 43, "Where did the four correct edits go?", 27, True)
    text(
        28, 75, "Simulated amber light  /  24 subjects  /  48 renders", 17, color=muted
    )
    mark(624, 42, True)
    text(645, 48, "Interior (wanted)", 16, True, orange)
    mark(840, 42, False)
    text(861, 48, "Rim", 16, True, blue)
    text(938, 49, "×", 23, True, muted)
    text(961, 48, "Ineligible", 16, color=muted)
    text(30, 119, "Subject number", 15, True, muted)
    text(1045, 119, "Right / used", 15, True, muted, "middle")
    labels = ["Proposed", "With agreement", "Without bonus", "Sets the direction"]
    for i, label in enumerate(labels):
        y = 155 + 52 * i
        body.append(f'<path d="M28 {y + 25}H1094" stroke="#dce5ee"/>')
        text(30, y + 6, label, 17, i in (2, 3))
        text(
            1045,
            y + 6,
            f"{len(groups[i] & right)} / {len(groups[i])}",
            18,
            True,
            orange if i in (2, 3) else ink,
            "middle",
        )
    for j, k in enumerate(ids):
        x = 219 + j * 32
        if k in right:
            body.append(
                f'<rect x="{x - 14}" y="98" width="28" height="231" rx="8" fill="#ffe9d2"/>'
            )
        text(x, 119, j + 1, 14, True, orange if k in right else muted, "middle")
        for i, row in enumerate(groups):
            y = 155 + 52 * i
            if k in row:
                mark(x, y, k in right)
            elif i == 0:
                text(x, y + 7, "×", 22, True, muted, "middle")
            else:
                body.append(f'<circle cx="{x}" cy="{y}" r="2.2" fill="#a5b4c3"/>')
    text(30, 374, "Four checks without the agreement bonus", 20, True)
    text(
        1090,
        373,
        "Three votes for the interior, one for the rim",
        16,
        False,
        muted,
        "end",
    )
    for j, (scene, yes, correct) in enumerate(checks):
        x = 30 + 270 * j
        target = yes == correct
        mark(x + 10, 408, correct)
        text(x + 30, 414, f"Subject {scene}  ·  {'Yes' if yes else 'No'}", 16, True)
        text(
            x + 30,
            441,
            "Votes for interior" if target else "Votes for rim",
            16,
            False,
            orange if target else blue,
        )
    text(
        30,
        489,
        "A no counts for the other group because this test allows only two possible locations.",
        16,
        False,
        muted,
    )
    return "\n".join([*body, "</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "mode-selection.svg").write_text(figure(args.source))
