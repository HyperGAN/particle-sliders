"""Verify and score the SD-Turbo field experiment. Replaying the tables needs no model."""

import argparse
import csv
import json
import math
import re
from pathlib import Path

from ..archive import digest, read, require
from ..study import dump
from . import palette, print_review, render, simulate, votes
from .field_capture import MENU_HASH

STRENGTHS = (0.25, 0.5, 1.0, 2.0)
ARMS = ("before", "after")
HEADER = (
    "fit",
    "panel",
    "scene",
    "strength",
    "effect",
    *palette.HEAD[3:],
    "success",
    "gain",
    "sha256",
)
FLOATS = {"strength", "off", "on", "quality", "matched", "gain"}


def sha(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def identifier(block, effect, arm, menu):
    if menu["before"] == menu["after"]:
        arm = "before"
    return f"{block}-{effect}-{arm}"


def checked_rows(rows, scenes, effect, strength):
    require(
        [r["scene"] for r in rows] == scenes, "missing, repeated or reordered subject"
    )
    for r in rows:
        a, b = r["off_grade"], r["on_grade"]
        off, on, quality, match = (r[k] for k in ("off", "on", "quality", "matched"))
        require(
            r["effect"] == effect
            and r["strength"] == strength
            and re.fullmatch("[a-f0-9]{64}", r["sha256"])
            and a in (-1, 0, 1, 2)
            and b in (-1, 0, 1, 2)
            and all(0 <= x <= 1 for x in (off, on, quality, match)),
            "inconsistent field panel",
        )
        valid = (
            a >= 0
            and b >= 0
            and off <= 0.35
            and on > off
            and min(quality, match) >= 0.5
        )
        require(
            r["valid"] == int(valid)
            and r["success"] == int(valid and a < 2 and b == 2)
            and r["gain"] == (round((on - off) * quality, 10) if valid else 0.0),
            "wrong grade or gain",
        )
    return {
        "strength": strength,
        "success": sum(r["success"] for r in rows),
        "gain": round(sum(r["gain"] for r in rows) / len(rows), 10),
    }


def select(panels):
    require(
        tuple(p["strength"] for p in panels) == STRENGTHS, "incomplete strength search"
    )
    return max(panels, key=lambda p: (p["success"], p["gain"], -p["strength"]))[
        "strength"
    ]


def verification(proof, teachers):
    export = proof["export"]
    report = export["report"]
    require(
        proof["menu"] == MENU_HASH
        and proof["teachers"] == sha(teachers)
        and re.fullmatch("[a-f0-9]{64}", proof["raw"])
        and export["sha256"] == proof["raw"]
        and export["policy"] == "paired-up-v2"
        and export["status"] in {"identity", "calibrated"}
        and (export["status"] == "identity") == (report["fallback"] == "identity")
        and report["objective"] == "paired"
        and (report["num_sites"], report["num_groups"], report["num_examples"])
        == (1, 12, 24)
        and (export["validation_groups"], export["validation_examples"]) == (4, 8),
        "unexpected teacher or export identity",
    )
    return export["status"]


def panel_check(folder, cache, rows, raw):
    import numpy as np
    from PIL import Image

    for r in rows:
        i = r["scene"]
        p = folder / f"{i}.png"
        require(
            r["raw"] == raw
            and digest(p.read_bytes()) == r["sha256"]
            and read(p.with_suffix(".json"))
            == {k: r[k] for k in ("scene", "strength", "effect", "raw", "sha256")},
            "changed rendering",
        )
        with Image.open(p) as image:
            require(
                image.mode == "RGB" and image.size == (render.side(i),) * 2,
                "unexpected image",
            )
            edited = np.asarray(image, dtype=float) / 255
        original = render.load(cache, i)
        require(
            render.signature(i, "off", 0, original)
            == read(render.path(cache, i, "off", 0).with_suffix(".json")),
            "changed neutral",
        )
        values = palette.measure(
            palette.describe(palette.display(original)),
            palette.describe(edited),
            r["effect"],
        )
        require(
            values == tuple(r[k] for k in palette.HEAD[3:]), "render scores changed"
        )


def studies(menu):
    for block, effect in votes.CELLS:
        item = menu["menus"][f"{block}/{effect}/visual_agreement"]
        for arm in ARMS:
            if arm == "after" and item[arm] == item["before"]:
                continue
            yield identifier(block, effect, arm, item), effect, item[arm]


def collect(source, menu, private, cache):
    """Build portable receipts after checking each private render against the stored grade."""
    fits, table = {}, []
    for name, effect, teachers in studies(menu):
        root = private / name
        proof, dev, test = (
            read(root / f"{key}.json") for key in ("fit", "strength", "test")
        )
        verification(proof, teachers)
        require(proof["raw"] == dev["raw"], "wrong adapter for strength ranking")
        selected = select(dev["panels"])
        require(selected == dev["chosen"] == test["strength"], "test strength changed")
        fits[name] = {"proof": proof, "chosen": selected}
        for label, panel in [
            *((f"development-{p['strength']}", p) for p in dev["panels"]),
            ("test", test),
        ]:
            scenes = menu["test" if label == "test" else "development"]
            rows = panel["rows"]
            metrics = checked_rows(rows, scenes, effect, panel["strength"])
            require(panel == {**metrics, "rows": rows}, "wrong panel totals")
            panel_check(root / label, cache, rows, proof["raw"])
            table.extend(
                {"fit": name, "panel": label, **{k: r[k] for k in HEADER[2:]}}
                for r in rows
            )
        print(name, selected, test["success"], test["gain"], flush=True)
    dump(source / "field-fits.json", fits)
    with (source / "field-scores.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def judgments(source):
    pools = print_review.panels(source)
    heard = votes.readings(
        source / "review-votes.csv", print_review.union(pools, valid=False)
    )
    return {
        k
        for k, readings in heard.items()
        if sum(v["useful"] for v in readings.values()) >= 2
    }


def compare(left, right):
    require(
        [r["scene"] for r in left] == [r["scene"] for r in right] and left,
        "unpaired rows",
    )
    require(
        all(
            (u["effect"], u["off"], u["off_grade"])
            == (v["effect"], v["off"], v["off_grade"])
            for u, v in zip(left, right, strict=True)
        ),
        "different baselines",
    )
    changes = [v["success"] - u["success"] for u, v in zip(left, right, strict=True)]
    result = {
        "assigned": len(changes),
        "wins": changes.count(1),
        "losses": changes.count(-1),
        "net": sum(changes),
    }
    for arm, rows in zip(ARMS, (left, right), strict=True):
        result[arm] = {
            "success": sum(r["success"] for r in rows),
            "valid": sum(r["valid"] for r in rows),
            "clear": sum(r["on_grade"] == 2 for r in rows),
            "gain": round(math.fsum(r["gain"] for r in rows) / len(rows), 10),
        }
    result["gain_change"] = round(
        result["after"]["gain"] - result["before"]["gain"], 10
    )
    return result


def read_table(source):
    result = {}
    for row in votes.records(source / "field-scores.csv", HEADER):
        parsed = {
            key: float(value)
            if key in FLOATS
            else value
            if key in ("fit", "effect", "panel", "sha256")
            else int(value)
            for key, value in zip(HEADER, row, strict=True)
        }
        result.setdefault((parsed["fit"], parsed["panel"]), []).append(parsed)
    return result


def teacher_summary(items, good):
    first, second = (list(map(tuple, items[arm])) for arm in ARMS)
    before, after = set(first), set(second)
    shared = before & after
    # Core export_v2 holds out every fourth unique group from the end.
    # The two rows for a teacher share a group, in menu order.
    switched = set(first[::-4]) ^ set(second[::-4])
    return {
        "checks": len(items["checked"]),
        "replaced": len(after - before),
        "retained": len(shared),
        "moved": sum(first.index(x) != second.index(x) for x in shared),
        "partition_changes": len(shared & switched),
        "before": len(before & good),
        "after": len(after & good),
        "gained": len((after - before) & good),
        "lost": len((before - after) & good),
    }


def summarize(source, menu):
    fits = read(source / "field-fits.json")
    rows = read_table(source)
    scores, outcomes = {}, {}
    for name, effect, teachers in studies(menu):
        fit = fits.pop(name)
        status = verification(fit["proof"], teachers)
        panels = [
            checked_rows(
                rows.pop((name, f"development-{s}")), menu["development"], effect, s
            )
            for s in STRENGTHS
        ]
        strength = select(panels)
        require(fit["chosen"] == strength, "test influenced choice")
        outcomes[name] = rows.pop((name, "test"))
        checked_rows(outcomes[name], menu["test"], effect, strength)
        scores[name] = {"status": status, "strength": strength, "development": panels}
    require(
        not rows and not fits and len(scores) == 11, "wrong number of fits or panels"
    )
    good = judgments(source)
    groups, cells = {}, {}
    for block, effect in votes.CELLS:
        item = menu["menus"][f"{block}/{effect}/visual_agreement"]
        names = [identifier(block, effect, arm, item) for arm in ARMS]
        pairs = [outcomes[n] for n in names]
        key = f"{block}/{effect}"
        cells[key] = {
            "fits": names,
            "teachers": teacher_summary(item, good),
            "learned": compare(*pairs),
        }
        for group in [block, effect, "all"]:
            by_arm = groups.setdefault(group, [[], []])
            for dest, panel in zip(by_arm, pairs, strict=True):
                dest.extend(panel)
    totals = {
        k: sum(c["teachers"][k] for c in cells.values())
        for k in next(iter(cells.values()))["teachers"]
    }
    return {
        "teachers": totals,
        "fits": scores,
        "cells": cells,
        "pooled": {key: compare(*pair) for key, pair in groups.items()},
    }


def load_menu(source):
    path = source / "field-menu.json"
    require(digest(path.read_bytes()) == MENU_HASH, "menu changed")
    return read(path)


def display(score, subjects):
    """Report both endpoints in collection order, with their own denominators."""
    print("SD-Turbo · original → reviewed")
    print("Request         Useful teachers     Clear, intact edits    Gained  Lost")

    def row(label, teachers, learned):
        size = teachers["retained"] + teachers["replaced"]
        useful = f"{teachers['before']} → {teachers['after']} of {size}"
        edits = (
            f"{learned['before']['success']} → {learned['after']['success']} "
            f"of {learned['assigned']}"
        )
        print(
            f"{label:<16}{useful:<20}{edits:<23}"
            f"{learned['wins']:>6}{learned['losses']:>6}"
        )

    for name, cell in score["cells"].items():
        row(name, cell["teachers"], cell["learned"])
    row("Total", score["teachers"], score["pooled"]["all"])
    print(
        f"The same {subjects} subjects appear in each request. "
        "Gains and losses count edits that crossed the success threshold."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    parser.add_argument("--collect", type=Path, nargs=2, metavar=("PRIVATE", "CACHE"))
    args = parser.parse_args()
    menu = load_menu(args.source)
    if args.collect:
        collect(args.source, menu, *args.collect)
    score = summarize(args.source, menu)
    path = args.source / "field.json"
    if args.collect:
        dump(path, score)
    else:
        require(score == read(path), "field scores changed")
    display(score, len(menu["test"]))


if __name__ == "__main__":
    main()
