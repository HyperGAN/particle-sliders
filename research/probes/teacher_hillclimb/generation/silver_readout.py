"""Verify training and display receipts for the two aligned target fits."""

import argparse
import re
from pathlib import Path

from ..archive import read, require
from ..study import dump
from . import field_readout as field
from . import simulate

RECIPE = "silver-8bit-luma-vae-mode-v1"
FITS = ("first-silver-after", "second-silver-after")
CONTROLS = ("gray", "encoded")


def collect(cache, work, images):
    receipts = {}
    for name in (*CONTROLS, *FITS):
        root = images / RECIPE / name
        item = {"test": read(root / "test.json")}
        raw = field.sha([RECIPE, name])
        if name in FITS:
            item["fit"] = read(root / "fit.json")
            item["targets"] = read(work / RECIPE / name / "targets.json")
            item["selection"] = read(root / "strength.json")
            raw = item["fit"]["raw"]
            for p in item["selection"]["panels"]:
                folder = root / f"development-{p['strength']}"
                field.panel_check(folder, cache, p["rows"], raw)
        field.panel_check(root / "test", cache, item["test"]["rows"], raw)
        receipts[name] = item
    return receipts


def verify_panel(panel, raw, scenes, strength):
    rows = panel["rows"]
    require(
        all(r["raw"] == raw for r in rows)
        and panel
        == {"rows": rows, **field.checked_rows(rows, scenes, "silver", strength)},
        "mismatched panel",
    )
    return rows


def check_fit(item, menu, name):
    block = name.split("-")[0]
    teachers = menu["menus"][f"{block}/silver/visual_agreement"]["after"]
    proof = item["fit"]
    status = field.verification(proof, teachers)
    raw = proof["raw"]
    targets = item["targets"]
    selection = item["selection"]
    require(
        targets["recipe"] == RECIPE
        and selection["raw"] == targets["raw"] == raw
        and [r["key"] for r in targets["teachers"]] == teachers
        and all(
            re.fullmatch("[0-9a-f]{64}", r[k])
            for r in targets["teachers"]
            for k in ("gray", "latent")
        ),
        "different training targets",
    )
    for p in selection["panels"]:
        verify_panel(p, raw, menu["development"], p["strength"])
    strength = field.select(selection["panels"])
    require(strength == selection["chosen"], "changed strength")
    return status, verify_panel(item["test"], raw, menu["test"], strength)


def hits(rows):
    return {r["scene"] for r in rows if r["success"]}


def decide(direct, encoded, learned):
    available = len(encoded) >= 16 and len(direct & encoded) * 4 >= len(direct) * 3
    require(set(learned) == set(FITS), "expected both matched fits")
    promising = available and all(
        2 * v["encoded_hits"] >= len(encoded)
        and v["paired"]["net"] >= 8
        and v["paired"]["gain_change"] > 0
        for v in learned.values()
    )
    return {"reachable": available, "promising": promising}


def summarize(source, receipts):
    menu = field.load_menu(source)
    require(set(receipts) == {*CONTROLS, *FITS}, "missing group")
    require(
        field.summarize(source, menu) == read(source / "field.json"),
        "changed field results",
    )
    originals = field.read_table(source)
    gray, encoded = (
        verify_panel(
            receipts[name]["test"], field.sha([RECIPE, name]), menu["test"], 1.0
        )
        for name in CONTROLS
    )
    counts = field.compare(gray, encoded)
    learned = {}
    for name in FITS:
        status, rows = check_fit(receipts[name], menu, name)
        before = originals[name, "test"]
        # Check the same neutral scores across both direct and learned paths.
        field.compare(encoded, rows)
        learned[name] = {
            "export": status,
            "strength": [before[0]["strength"], rows[0]["strength"]],
            "paired": field.compare(before, rows),
            "encoded_hits": len(hits(encoded) & hits(rows)),
        }
    return {
        "controls": counts,
        "retained": len(hits(gray) & hits(encoded)),
        "learned": learned,
        **decide(hits(gray), hits(encoded), learned),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    parser.add_argument(
        "--collect", type=Path, nargs=3, metavar=("CACHE", "FITS", "IMAGES")
    )
    args = parser.parse_args()
    path = args.source / "silver.json"
    if args.collect:
        receipts = collect(*args.collect)
        saved = {"receipts": receipts, "results": summarize(args.source, receipts)}
        if path.exists():
            require(saved == read(path), "changed results")
        else:
            dump(path, saved)
    saved = read(path)
    result = summarize(args.source, saved["receipts"])
    require(result == saved["results"], "different control counts")
    for tag, p in [
        ("Gray → encoded", result["controls"]),
        *((name, v["paired"]) for name, v in result["learned"].items()),
    ]:
        print(
            f"{tag} · {p['before']['success']} → {p['after']['success']} of {p['assigned']}"
        )
    print(
        "Encoding reachable",
        result["reachable"],
        "Both fitted criteria met",
        result["promising"],
    )


if __name__ == "__main__":
    main()
