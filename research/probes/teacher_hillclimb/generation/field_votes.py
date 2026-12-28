"""Make masked comparison cards locally. Replay the paired decisions from public ballots."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from ..archive import digest, read, require
from ..study import dump
from . import field_readout as results
from . import render, simulate, votes

SEED = 2659140
FORM = ("id", "request", "choice")
PUBLIC = ("reader", *FORM)
LABEL = {
    "cyan": "Prussian blue cyanotype",
    "silver": "Neutral black and white print",
    "sepia": "Warm brown sepia print",
}
ANSWERS = ("middle", "right", "tie")
OUTCOMES = ("before", "after", "tie")


def sequence(menu, reader):
    """Block by request to balance sides, then shuffle across all six requests."""
    rng = np.random.default_rng(SEED + votes.READERS.index(reader))
    pairs = []
    for block, effect in votes.CELLS:
        sides = rng.permutation([False, True] * 16)
        pairs.extend(
            (block, effect, i, bool(s))
            for i, s in zip(menu["test"], sides, strict=True)
        )
    for card, j in enumerate(rng.permutation(len(pairs)), 1):
        yield f"{card:03d}", *pairs[j]


def arrangement(swap):
    return ("after", "before") if swap else ("before", "after")


def save(path, header, rows):
    with path.open("x", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def prepare(source, menu, output, cache, private):
    from PIL import Image

    scores = results.summarize(source, menu)
    require(read(source / "field.json") == scores, "summary changed")
    test = {
        (r["fit"], r["scene"]): r["sha256"]
        for (_, split), rows in results.read_table(source).items()
        if split == "test"
        for r in rows
    }
    for reader in votes.READERS:
        target = private / reader
        target.mkdir(parents=True, exist_ok=False)
        form = []
        for card, block, effect, i, swap in sequence(menu, reader):
            off = render.load(cache, i)
            require(
                render.signature(i, "off", 0, off)
                == read(render.path(cache, i, "off", 0).with_suffix(".json")),
                "different neutral image",
            )
            fields = [np.rint(np.clip(off, 0, 1) * 255).astype(np.uint8)]
            item = menu["menus"][f"{block}/{effect}/visual_agreement"]
            for arm in arrangement(swap):
                name = results.identifier(block, effect, arm, item)
                path = output / name / "test" / f"{i}.png"
                require(
                    digest(path.read_bytes()) == test[name, i], "wrong display image"
                )
                with Image.open(path) as im:
                    require(
                        im.mode == "RGB" and im.size == (512, 512), "wrong panel format"
                    )
                    fields.append(np.asarray(im))
            require(all(x.shape == (512, 512, 3) for x in fields), "misaligned images")
            Image.fromarray(np.concatenate(fields, axis=1)).save(
                target / f"{card}.png", compress_level=1
            )
            form.append([card, LABEL[effect], ""])
        save(target / "ratings.csv", FORM, form)


def unmask(menu, reader, ballot):
    masked = {}
    for row, entry in zip(ballot, sequence(menu, reader), strict=True):
        rid, card, request, choice = row
        expected, block, effect, scene, swap = entry
        require(
            (rid, card, request) == (reader, expected, LABEL[effect])
            and choice in ANSWERS,
            "wrong panel, reader or vote",
        )
        key = (block, effect, scene)
        masked[key] = (choice, (*arrangement(swap), "tie")[ANSWERS.index(choice)])
    return masked


def counts(xs, categories):
    table = Counter(xs)
    return {k: table[k] for k in categories}


def majority(v):
    require(len(v) == 3 and all(x in OUTCOMES for x in v), "missing or invalid reader")
    return next((x for x in ("after", "before") if v.count(x) >= 2), "tie")


def score(menu, ballots):
    by_reader = {r: unmask(menu, r, ballots[r]) for r in votes.READERS}
    cells, answers, checks = {}, {}, {}
    for block, effect in votes.CELLS:
        key = f"{block}/{effect}"
        control = menu["menus"][key + "/visual_agreement"]
        same = control["before"] == control["after"]
        choices = [
            [by_reader[r][block, effect, i][1] for r in votes.READERS]
            for i in menu["test"]
        ]
        cells[key] = {
            "identical_control": same,
            **counts(map(majority, choices), OUTCOMES),
            "unanimous": sum(len(set(v)) == 1 for v in choices),
            "split_three_ways": sum(len(set(v)) == 3 for v in choices),
        }
        for i, v in zip(menu["test"], choices, strict=True):
            answers[block, effect, i] = (same, majority(v))
    changed = [v for same, v in answers.values() if not same]
    require(len(changed) == 160, "unexpected number of noncontrol comparisons")
    for r, data in by_reader.items():
        checks[r] = {
            "position": counts((x[0] for x in data.values()), ANSWERS),
            "control": counts(
                (x[0] for k, x in data.items() if answers[k][0]), ANSWERS
            ),
            "changed": counts(
                (x[1] for k, x in data.items() if not answers[k][0]), OUTCOMES
            ),
        }
    return {"cells": cells, "readers": checks, "changed": counts(changed, OUTCOMES)}


def by_success(menu, ballots, tables):
    """Describe the already unmasked preferences by the primary test result."""
    votes_by_reader = [unmask(menu, r, ballots[r]) for r in votes.READERS]
    groups = Counter()
    for block, effect in votes.CELLS:
        item = menu["menus"][f"{block}/{effect}/visual_agreement"]
        if item["before"] == item["after"]:
            continue
        fits = [results.identifier(block, effect, arm, item) for arm in results.ARMS]
        panels = [tables[name, "test"] for name in fits]
        for scene, left, right in zip(menu["test"], *panels, strict=True):
            require(scene == left["scene"] == right["scene"], "unaligned panels")
            choice = majority([r[block, effect, scene][1] for r in votes_by_reader])
            groups[left["success"], right["success"], choice] += 1
    return groups


def display(outcome):
    """Keep preferences on changed menus separate from identical-image controls."""
    print("SD-Turbo · secondary visual preferences of three AI readers")
    print("Request             Reviewed  Original   Tie")

    def row(name, counts):
        print(f"{name:<20}{counts['after']:>8}{counts['before']:>10}{counts['tie']:>6}")

    for name, cell in outcome["cells"].items():
        if not cell["identical_control"]:
            row(name, cell)
    row("Changed lists", outcome["changed"])
    for name, reader in outcome["readers"].items():
        control = reader["control"]
        print(
            f"Reader {name.upper()} tied {control['tie']} of {sum(control.values())} "
            "identical controls."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--prepare", type=Path, nargs=3, metavar=("OUTPUT", "CACHE", "PRIVATE")
    )
    modes.add_argument("--collect", type=Path, metavar="PRIVATE")
    args = parser.parse_args()
    menu = results.load_menu(args.source)
    table = args.source / "field-votes.csv"
    report = args.source / "field-votes.json"
    if args.prepare:
        prepare(args.source, menu, *args.prepare)
        return
    ballots = {r: [] for r in votes.READERS}
    if args.collect:
        for r in ballots:
            ballots[r] = [
                [r, *row]
                for row in votes.records(args.collect / r / "ratings.csv", FORM)
            ]
        outcome = score(menu, ballots)
        save(table, PUBLIC, [row for rows in ballots.values() for row in rows])
        dump(report, outcome)
    else:
        for row in votes.records(table, PUBLIC):
            ballots[row[0]].append(row)
        outcome = score(menu, ballots)
        require(read(report) == outcome, "visual decisions changed")
    display(outcome)
    if not args.collect and (args.source / "field-scores.csv").is_file():
        require(
            results.summarize(args.source, menu) == read(args.source / "field.json"),
            "field scores changed",
        )
        groups = by_success(menu, ballots, results.read_table(args.source))
        print("Successful edits    Reviewed  Original   Tie")
        for a, b, label in (
            (0, 0, "Neither"),
            (1, 1, "Both"),
            (1, 0, "Original only"),
            (0, 1, "Reviewed only"),
        ):
            print(
                f"{label:<20}{groups[a, b, 'after']:>8}{groups[a, b, 'before']:>10}{groups[a, b, 'tie']:>6}"
            )


if __name__ == "__main__":
    main()
