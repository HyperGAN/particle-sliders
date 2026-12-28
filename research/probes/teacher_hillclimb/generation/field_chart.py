"""Plot training pair quality, print success and blind preference on separate scales."""

import argparse
from pathlib import Path

from ..archive import read, require
from . import field_readout as field
from . import field_votes as blind
from . import simulate, votes


def counts(source):
    menu = field.load_menu(source)
    measured = field.summarize(source, menu)
    require(measured == read(source / "field.json"), "changed paired results")
    ballots = {r: [] for r in votes.READERS}
    for row in votes.records(source / "field-votes.csv", blind.PUBLIC):
        ballots[row[0]].append(row)
    panel = blind.score(menu, ballots)
    require(panel == read(source / "field-votes.json"), "changed preferences")
    require(len(menu["test"]) == 32 and len(measured["cells"]) == 6, "changed design")
    groups = blind.by_success(menu, ballots, field.read_table(source))
    return measured["teachers"], measured["pooled"]["all"], panel["changed"], groups


def chart(source):
    teachers, edits, choices, groups = counts(source)
    require(edits["wins"] + edits["losses"] == 1, "update the cutoff caption")
    total = teachers["retained"] + teachers["replaced"]
    n = sum(choices.values())
    missed = groups[0, 0, "after"]
    selected = choices["after"]
    ink, original, reviewed = "#162e40", "#475d88", "#007262"
    paper, track = "#f9faf8", "#e2e8ec"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="880" height="714" viewBox="0 0 880 714" role="img" aria-labelledby="title desc">',
        '<title id="title">What did paired review change on SD-Turbo?</title>',
        '<desc id="desc">Useful pairs and clear prints are measured separately. The blind vote covers only comparisons with a changed list.</desc>',
        '<g font-family="Arial, sans-serif">',
    ]

    def box(x, y, w, h, color):
        out.append(
            f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}"/>'
        )

    def label(x, y, text, size=21, color=ink, weight=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{text}</text>'
        )

    def section(y, title, a, b, maximum):
        box(36, y - 38, 808, 1, "#c5d0d5")
        label(36, y, title, 26, weight=700)
        delta = f"{b - a:+d}".replace("-", "−")
        label(844, y, f"Net {delta}", 22, weight=700, anchor="end")
        for dy, name, count, color in (
            (41, "Original", a, original),
            (81, "Reviewed", b, reviewed),
        ):
            label(36, y + dy, name, 22, color, 700)
            box(178, y + dy - 18, 518, 19, track)
            box(178, y + dy - 18, 518 * count / maximum, 19, color)
            label(844, y + dy, f"{count} of {maximum}", 22, color, 700, "end")

    box(0, 0, 880, 714, paper)
    label(
        36,
        39,
        "SD-TURBO    /    THREE PRINTS, TWO COLLECTIONS EACH",
        17,
        reviewed,
        700,
    )
    label(36, 87, "What did paired review change?", 37, weight=700)
    section(151, "Useful training pairs", teachers["before"], teachers["after"], total)
    section(
        302,
        "Clear, intact edits after training",
        edits["before"]["success"],
        edits["after"]["success"],
        edits["assigned"],
    )
    label(
        36,
        425,
        "Each comparison used the same 32 subjects. Only one edit crossed the cutoff.",
        20,
    )
    box(36, 452, 808, 1, "#c5d0d5")
    label(36, 493, "Which image looked better?", 26, weight=700)
    label(
        36,
        529,
        f"Majority vote of three blinded AI readers on {n} pairs with different training lists.",
        20,
    )
    x = 36
    for key, color in (("after", reviewed), ("tie", "#c6d2d5"), ("before", original)):
        w = 808 * choices[key] / n
        box(x, 553, w, 28, color)
        x += w
    label(36, 616, f"Reviewed   {selected}", 22, reviewed, 700)
    middle = round(36 + 808 * (selected + choices["tie"] / 2) / n)
    label(middle, 616, f"Tie   {choices['tie']}", 22, ink, 700, "middle")
    label(844, 616, f"Original   {choices['before']}", 22, original, 700, "end")
    box(0, 646, 880, 68, "#e0f0eb")
    label(
        36,
        688,
        f"In {missed} of the {selected} reviewed wins, both edits fell short of a clear print.",
        22,
        ink,
        700,
    )
    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "field-review.svg").write_text(chart(args.source), encoding="utf-8")
