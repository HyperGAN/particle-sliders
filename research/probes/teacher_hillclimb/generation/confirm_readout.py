"""Score eight previously unseen print collections, retaining missing fits."""

import argparse
from pathlib import Path

from .. import archive, study
from ..archive import require
from . import confirm, discount, output_votes, readout, simulate, standards

DESIGN = readout.Panel("confirm", "heldout", confirm.CELLS, confirm.table)
ARM = "visual_agreement"


def summary(rows):
    def group(part):
        primary = [r for r in part if r["arm"] != "capped"]
        by_target = {
            name: readout.totals([r for r in primary if r["target"] == name])
            for name in confirm.TARGETS
        }
        capped = {
            t: readout.totals(
                [r for r in part if r["arm"] == "capped" and r["target"] == t]
            )
            for t in discount.TARGETS
        }
        require(
            len({r["requests"] for r in (*by_target.values(), *capped.values())}) == 1,
            "incomplete comparison",
        )
        return {
            "counts": by_target,
            "capped": capped,
            "capped_vs_full": readout.compare(part, ("capped", "mean"), (ARM, "mean")),
            "mean_against": {
                name: readout.compare(part, (ARM, "mean"), (ARM, name))
                for name in confirm.TARGETS[1:]
                if name != "mean"
            },
        }

    def report(part):
        return {
            "all": group(part),
            "styles": {
                e: group([r for r in part if r["effect"] == e]) for e in DESIGN.styles
            },
            "cells": {
                f"{b}/{e}": group(
                    [r for r in part if r["effect"] == e and r["block"] == b]
                )
                for b, e in DESIGN.cells
            },
        }

    return {
        k: report([r for r in rows if r["learner"] == k]) for k in ("stock", "fast")
    }


def decision(results, visual):
    totals = results["stock"]["all"]["counts"]
    overall = {
        f"more_than_{t}": totals["mean"]["visible"] > totals[t]["visible"]
        for t in ("palette", "rotate")
    }
    styles = {}
    for e in DESIGN.styles:
        fits = results["stock"]["styles"][e]["counts"]
        seen = visual["styles"][e]

        def votes(t, seen=seen):
            return seen[ARM + "/" + t]["useful"]

        actual = fits["mean"]["visible"]
        styles[e] = {
            "doses": all(
                results["controls"][e][str(a)]["working"] == (a == 1.0)
                for a in readout.DOSES
            ),
            "clean": fits["exact"]["visible"] == 12,
            "specific": not (fits["exact"]["other"] or fits["mean"]["other"]),
            "eight_of_twelve": actual >= 8,
            "at_least_matched": actual >= fits["palette"]["visible"],
            "at_least_shifted": actual >= fits["rotate"]["visible"],
            "beats_neutral": actual > fits["mean_neutral"]["visible"],
            "visual_beats_neutral": votes("mean") > votes("mean_neutral"),
            "visual_at_least_matched": votes("mean") >= votes("palette"),
        }
    return {
        "overall": overall,
        "styles": styles,
        "passes": all(overall.values())
        and all(all(v.values()) for v in styles.values()),
    }


def discount_decision(results, visual, primary):
    """The extra diagnostic cannot grant or revoke the primary conclusion."""
    styles = {}
    for e in DESIGN.styles:
        counts = results["stock"]["styles"][e]
        seen = visual["styles"][e]
        candidate = counts["capped"]["mean"]
        useful = seen["capped/mean"]["useful"]
        styles[e] = {
            "specific": candidate["other"] == 0,
            "at_least_full": candidate["visible"]
            >= counts["counts"]["mean"]["visible"],
            "visual_at_least_full": useful >= seen[ARM + "/mean"]["useful"],
            "beats_neutral": candidate["visible"]
            > counts["capped"]["mean_neutral"]["visible"],
            "visual_beats_neutral": useful > seen["capped/mean_neutral"]["useful"],
        }
    return {
        "primary_passed": primary["passes"],
        "styles": styles,
        "passes": primary["passes"] and all(all(v.values()) for v in styles.values()),
    }


def evaluate(out, source, parts=None):
    rows, checks = readout.scored(out, source, parts, DESIGN)
    require(standards.locked(source)["qualified"], "pilot did not qualify")
    result = dict(summary(rows), controls=checks)
    if out is not None:
        study.dump(out / "confirm.json", result)
    return result


def checked_fusion(source, design=DESIGN):
    prefix = design.name
    path = source / f"{prefix}-fusion.json"
    record = archive.read(path)
    errors = record["errors_by_weight"]
    require(
        record["scene"] == design.scenes[0]
        and record["off_bitwise"] is True
        and record["parameters"]
        == archive.digest((source / f"{prefix}-parameters.csv").read_bytes())
        and record["inputs"]
        == archive.digest((source / f"{prefix}-test.json").read_bytes())
        and errors.keys() == readout.first_weights(source, design).keys()
        and all(
            len(t) == 3 and t[0] == 0 and all(0 <= v <= 5e-5 for v in t)
            for t in errors.values()
        )
        and record["max_abs"] == max(map(max, errors.values())),
        "missing or stale confirmation fusion",
    )
    return archive.digest(path.read_bytes())


def audit(out, source):
    visual = output_votes.evaluate(source, DESIGN)
    result = evaluate(None, source)
    require(
        archive.read(source / "confirm.json") == result, "different numerical summary"
    )
    primary = decision(result, visual)
    study.dump(
        out / "confirm-audit.json",
        {
            "visual": visual,
            "fusion_sha256": checked_fusion(source),
            "decision": primary,
            "discount": discount_decision(result, visual, primary),
        },
    )


def run(description, design, score, inspect, *, development=None):
    p = argparse.ArgumentParser(description=description)
    stages = ["measure", "evaluate", "fuse", "prepare", "audit"]
    if development:
        stages.extend(["dev", "dev-images"])
    p.add_argument("stage", choices=stages)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(len(design.cells)))
    p.add_argument("--parts", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "dev":
        development[0](args.out, args.source)
    elif args.stage == "evaluate":
        score(args.out, args.source, args.parts)
    elif args.stage == "audit":
        inspect(args.out, args.source)
    elif not args.cache:
        p.error("specify a private cache")
    elif args.stage == "dev-images":
        development[1](args.out, args.source, args.cache)
    elif args.stage == "prepare":
        output_votes.prepare(args.out, args.source, args.cache, design)
    elif args.stage == "fuse" and args.model:
        readout.verify(args.out, args.source, args.model, args.cache, design)
    elif args.stage == "measure" and args.shard is not None:
        readout.measure(args.out, args.source, args.cache, args.shard, design)
    else:
        p.error("specify --shard to measure or --model to fuse")


if __name__ == "__main__":
    run(__doc__, DESIGN, evaluate, audit)
