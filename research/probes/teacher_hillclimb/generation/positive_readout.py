"""Check the direct 64-render estimate at fixed quality and judge its appearance."""

from .. import archive, study
from ..archive import require
from . import confirm_readout, output_votes, positive, readout, standards

DESIGN = readout.Panel(
    "positive", "heldout", positive.cells(False), positive.table, include_fast=True
)
PRIOR = "positive-dev-measurements.json"


def dev_inputs(source):
    goals = standards.standards(source)
    panel = archive.read(source / "color-test.json")
    rows = list(positive.proposed(source, True))
    maps = {
        str(i): (c.effect, w) for i, (c, _, _, w) in enumerate(rows) if w is not None
    }
    return rows, maps, goals, panel


def measure_dev(out, source, cache):
    _, maps, goals, panel = dev_inputs(source)
    data, values = standards.observe(cache, "test", goals, maps)
    require(
        data == {k: v for k, v in panel.items() if k != "receipts"},
        "different earlier test images",
    )
    study.dump(
        out / PRIOR,
        {"values": values, "receipt": readout.receipt(maps, goals, values, panel)},
    )


def totals(rows, keys):
    results = {}
    for key in keys:
        arm, target = key.split("/")
        matching = [r for r in rows if (r["arm"], r["target"]) == (arm, target)]
        require(
            len(matching) == len({(r["block"], r["effect"]) for r in rows}),
            "expected one attempt per request",
        )
        results[key] = {
            "attempts": len(matching),
            **{k: sum(r[k] for r in matching) for k in ("visible", "passing", "other")},
        }
    return results


DIRECT = tuple("positive/" + t for t in positive.ARMS)
BENCHMARKS = ("original/mean", "ridge/mean")


def dev(out, source):
    rows, maps, goals, panel = dev_inputs(source)
    record = archive.read(source / PRIOR)
    values = record["values"]
    require(
        values.keys() == maps.keys()
        and record["receipt"] == readout.receipt(maps, goals, values, panel),
        "changed earlier measures",
    )
    cal = standards.bank(archive.read(source / "color-cal.json"), "cal")
    test = standards.bank(panel, "test")
    fits = readout.outcomes(rows, goals, cal, test, panel, values)
    study.dump(
        out / "positive-dev.json",
        {
            "overall": totals(fits, DIRECT),
            "styles": {
                e: totals([r for r in fits if r["effect"] == e], DIRECT)
                for e in DESIGN.styles
            },
            "cells": fits,
        },
    )


def first(rows):
    return [r for r in rows if r["learner"] == "fast" or int(r["seed"]) % 10 == 0]


def group(rows):
    by_seed = []
    for j in range(3):
        paired = [
            r for r in rows if r["arm"] == "original" and int(r["seed"]) % 10 == j
        ]
        by_seed.append(totals(paired, ["original/mean"])["original/mean"])
    return {
        "first": totals(first(rows), (*DIRECT, *BENCHMARKS, "clean/exact")),
        "paired_game_seeds": by_seed,
    }


def evaluate(out, source, parts=None):
    rows, checks = readout.scored(out, source, parts, DESIGN)
    original = archive.read(source / "confirm.json")
    require(checks == original["controls"], "different reference scores")
    result = {
        "controls": checks,
        "cells": {
            f"{b}/{e}": group([r for r in rows if (r["block"], r["effect"]) == (b, e)])
            for b, e in DESIGN.cells
        },
        "styles": {
            e: group([r for r in rows if r["effect"] == e]) for e in DESIGN.styles
        },
        "all": group(rows),
        "price": positive.PRICES,
        "training": [
            {
                "block": b,
                "style": e,
                "plan": t,
                "measurements": d["measurements"],
                "complete": d["weight"] is not None,
            }
            for b, e, t, d in positive.plan(source)
        ],
        "source": archive.digest((source / positive.MEASUREMENTS).read_bytes()),
        "paired_source": archive.digest(
            (source / "confirm-parameters.csv").read_bytes()
        ),
    }
    for cell, r in result["cells"].items():
        for k in ("visible", "passing", "other"):
            require(
                r["first"]["ridge/mean"][k]
                == original["fast"]["cells"][cell]["counts"]["mean"][k]
                and sum(s[k] for s in r["paired_game_seeds"])
                == original["stock"]["cells"][cell]["counts"]["mean"][k],
                "different scores on the paired comparators",
            )
    if out is not None:
        study.dump(out / "positive.json", result)
    return result


def decision(data, visual):
    full, all_images, suffix, neutral = DIRECT
    styles = {}
    for e in DESIGN.styles:
        scores = data["styles"][e]["first"]
        seen = visual["styles"][e]

        def preserved(left, right, scores=scores, seen=seen):
            return (
                scores[left]["visible"] >= scores[right]["visible"]
                and seen[left]["useful"] >= seen[right]["useful"]
            )

        checks = {
            "doses": all(
                t["working"] == (float(a) == 1) for a, t in data["controls"][e].items()
            ),
            "clean": seen["clean/exact"]["useful"] >= 24,
            "identity": seen["identity/zero"]["useful"] <= 4,
        }
        for candidate in (full, suffix):
            fits = scores[candidate]["visible"]
            useful = seen[candidate]["useful"]
            checks[candidate] = {
                "enough": fits >= 3 and useful >= 24,
                "specific": scores[candidate]["other"] == 0,
                "preserved": all(preserved(candidate, b) for b in BENCHMARKS),
                "beats_neutral": fits > scores[neutral]["visible"]
                and useful > seen[neutral]["useful"],
            }
        checks["grade_preserves"] = preserved(full, all_images)
        checks["suffix_preserves"] = preserved(suffix, full)
        styles[e] = checks
    passed = all(
        s["doses"] and s["clean"] and s["identity"] and all(s[full].values())
        for s in styles.values()
    )
    counts = data["all"]["first"]
    return {
        "styles": styles,
        "passes": passed,
        "grade_credited": passed
        and all(s["grade_preserves"] for s in styles.values())
        and counts[full]["visible"] > counts[all_images]["visible"],
        "suffix_passes": passed
        and all(
            s["suffix_preserves"] and all(s[suffix].values()) for s in styles.values()
        ),
    }


def audit(out, source):
    data = evaluate(None, source)
    require(data == archive.read(source / "positive.json"), "different direct summary")
    visual = output_votes.evaluate(source, DESIGN)
    study.dump(
        out / "positive-audit.json",
        {
            "fusion_sha256": confirm_readout.checked_fusion(source, DESIGN),
            "visual": visual,
            "decision": decision(data, visual),
        },
    )


if __name__ == "__main__":
    confirm_readout.run(
        __doc__, DESIGN, evaluate, audit, development=(dev, measure_dev)
    )
