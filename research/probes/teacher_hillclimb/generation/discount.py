"""Screen the capped print schedules on old images. Preserve every full-price decision."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, policy, study
from ..archive import require
from . import (
    agreement,
    collect,
    color,
    marginal,
    menu,
    palette,
    prints,
    readout,
    render,
    simulate,
    standards,
    votes,
)

PLANS = ("minimum", "middle")
TARGETS = ("mean", "mean_neutral")
TEST = "discount-test.json"
LOCK = "discount.json"


def pick(scenes, effect, rows, book, plan):
    """Use neutral readings first. Access every ON reading through acquire."""
    order = np.tile([2, 5, 0, 1, 3, 4], (32, 1))
    require(
        tuple(order[0, :2]) == prints.DESCRIPTIONS and len(scenes) == 32,
        "expected 32 description pairs",
    )
    lookup = {(r["scene"], r["action"]): r for r in rows if r["effect"] == effect}
    neutral = [lookup[i, 2] for i in scenes]
    off = np.array([r["off"] for r in neutral])
    grades = np.array([r["off_grade"] for r in neutral])
    admitted = (off <= 0.35) & (grades >= 0)
    table = menu.Menu(
        np.asarray(scenes) % 4,
        off,
        *(np.zeros(order.shape) for _ in range(3)),
        np.zeros(order.shape, dtype=bool),
        np.zeros(order.shape),
    )
    rule = study.locked()[1]
    gram = np.array([book[str(i)]["gram"] for i in scenes])
    bought = []

    def acquire(j, k):
        scene = scenes[j]
        bought.append([scene, k])
        r = lookup[scene, k]
        require(
            (off[j], grades[j]) == (r["off"], r["off_grade"]), "different OFF readings"
        )
        if not r["valid"]:
            return False
        table.valid[j, k] = True
        table.on[j, k] = r["on"]
        table.quality[j, k] = r["quality"]
        table.matched[j, k] = r["matched"]
        table.review[j, k] = policy.evidence(grades[j], r["on_grade"])
        return True

    def observe(mask):
        products = np.array(
            [
                book[str(scenes[r])]["cross"][f"{effect}-{k}"]
                for r, k in zip(*np.nonzero(mask & table.valid), strict=True)
            ]
        )
        return agreement.paid(table, mask, gram, products, rule, admitted=admitted)

    limit = 96 if plan == "full" else 74
    mask, ids = collect.schedule(
        order, admitted, acquire, observe, plan=plan, max_renders=limit
    )
    choices = [[scenes[r], k] for r, k in (divmod(int(i), menu.ACTIONS) for i in ids)]
    require(
        32 + len(bought) <= limit
        and len(bought) == int(mask.sum())
        and all(pair in bought for pair in choices),
        "bad purchase",
    )
    return {
        "pairs": choices,
        "bought": bought,
        "renders": 32 + len(bought),
        "rejected": int((~admitted).sum()),
    }


def locked():
    # Screen b12e95fb predates the extraction of the new measurements.
    path = simulate.DATA / LOCK
    require(
        archive.digest(path.read_bytes())
        == "f6b68796fa463931427dceedd716650d278296e97d7cfb8257b9379ea6b5f0fb",
        "changed discount screen",
    )
    return archive.read(path)["winner"]


def menus(source):
    prints.verify(source)
    original = votes.choices(source)
    groups = {(b, e): original[b, e, "visual_agreement"] for b, e in votes.CELLS}
    rows = palette.read(source / "print-measures.csv")
    book = archive.read(source / "print-products.json")
    result = {}
    for (b, e), pairs in groups.items():
        requested = ("full", *PLANS) if e in marginal.TINTS else ("full",)
        options = {p: pick(prints.indices(b), e, rows, book, p) for p in requested}
        full = options["full"]
        require(
            full["pairs"] == list(map(list, pairs))
            and full["renders"] == 96 - 2 * full["rejected"],
            "full choices changed",
        )
        result[f"{b}/{e}"] = options
    return result


def measure(out, source, cache):
    rules = menus(source)
    goals = standards.standards(source)
    jobs = [j for b in prints.BLOCKS for j in prints.jobs(b)]
    require(
        render.verify_cache(cache, jobs) == archive.read(source / "print-source.json"),
        "different development photos",
    )
    exports = {}
    for b, e in marginal.CELLS:
        for p in PLANS:
            pairs = rules[f"{b}/{e}"][p]["pairs"]
            if len(pairs) < policy.COUNT:
                continue
            off = color.area_fields(cache, [(i, "off", 0) for i, _ in pairs])
            on = color.area_fields(cache, [(i, e, k) for i, k in pairs])
            x = color.inputs(off)
            for t, images in zip(TARGETS, (on, off), strict=True):
                w = color.linear(x, marginal.average(off, images))
                exports[f"{b}/{e}/{p}/{t}"] = e, w
    panel, data = standards.observe(cache, "test", goals, exports)
    study.dump(
        out / TEST,
        {
            "orders": rules,
            "weights": {k: w.tolist() for k, (_, w) in exports.items()},
            "moments": data,
            "receipt": readout.receipt(exports, goals, data, panel),
        },
    )


def select(cells, reference):
    report = {}
    for p in PLANS:
        overall = sum(row[p]["mean"]["passing"] for row in cells.values())
        styles = {}
        for e in marginal.TINTS:
            group = [cells[f"{b}/{e}"][p] for b in prints.BLOCKS]
            styles[e] = {t: sum(r[t]["working"] for r in group) for t in TARGETS}
        checks = {
            "within_twelve_scenes": overall
            >= reference["overall"]["mean"]["passing"] - 12,
            "no_wrong_style": not any(
                row[p]["mean"]["wrong"] for row in cells.values()
            ),
            "at_least_full_in_each": all(
                v["mean"] >= reference["styles"][e]["mean"]["working"]
                for e, v in styles.items()
            ),
            "beats_neutral_in_each": all(
                v["mean"] > v["mean_neutral"] for v in styles.values()
            ),
        }
        report[p] = {
            "styles": styles,
            "passing": overall,
            "checks": checks,
            "passes": all(checks.values()),
            "renders": sum(r[p]["renders"] for r in cells.values()),
        }
    winner = min(
        (p for p in PLANS if report[p]["passes"]),
        key=lambda p: report[p]["renders"],
        default=None,
    )
    return {"cells": cells, "schedules": report, "winner": winner}


def evaluate(source, measurement):
    record = archive.read(measurement)
    rules = menus(source)
    require(rules == record["orders"], "changed candidate selections")
    reference = marginal.evaluate(source)
    goals = standards.standards(source)
    panel = archive.read(source / "color-test.json")
    gram = standards.bank(panel, "test")
    results, exports = {}, {}
    for b, e in marginal.CELLS:
        key = f"{b}/{e}"
        results[key] = {}
        for p in PLANS:
            row = rules[key][p]
            tests = {}
            for t in TARGETS:
                if len(row["pairs"]) < policy.COUNT:
                    tests[t] = {"working": False, "passing": 0, "wrong": []}
                    continue
                label = f"{key}/{p}/{t}"
                w = np.asarray(record["weights"][label], float)
                values = np.asarray(record["moments"][label])
                require(
                    w.shape == (4, 3)
                    and np.isfinite(w).all()
                    and values.shape == (64, 2)
                    and np.issubdtype(values.dtype, np.integer),
                    "bad measurement",
                )
                exports[label] = e, w
                tests[t] = {
                    **standards.visible(panel, e, values),
                    "wrong": standards.wrong(gram, goals, e, w),
                }
            results[key][p] = {
                "renders": row["renders"],
                "selected": len(row["pairs"]),
                **tests,
            }
    require(
        exports.keys() == record["weights"].keys() == record["moments"].keys()
        and record["receipt"]
        == readout.receipt(exports, goals, record["moments"], panel),
        "mismatched display measurements",
    )
    result = select(results, reference)
    result["pruned_full"] = {k: v["full"]["renders"] for k, v in rules.items()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("measure", "evaluate"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--measurement", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "measure":
        if not args.cache:
            parser.error("provide --cache")
        measure(args.out, args.source, args.cache)
    else:
        study.dump(
            args.out / LOCK,
            evaluate(args.source, args.measurement or args.source / TEST),
        )
