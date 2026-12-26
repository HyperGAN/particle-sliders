"""Score eight previously unseen print collections, retaining missing fits."""

import argparse
from pathlib import Path

from .. import archive, study
from ..archive import require
from . import confirm, output_votes, readout, simulate, standards

DESIGN = readout.Panel("confirm", "heldout", confirm.CELLS, confirm.table)
ARM = "visual_agreement"


def summary(rows):
    def group(part):
        by_target = {
            name: readout.totals([r for r in part if r["target"] == name])
            for name in confirm.TARGETS
        }
        require(
            len({r["requests"] for r in by_target.values()}) == 1,
            "incomplete comparison",
        )
        return {
            "counts": by_target,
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


def evaluate(out, source, parts=None):
    rows, checks = readout.scored(out, source, parts, DESIGN)
    require(standards.locked(source)["qualified"], "pilot did not qualify")
    study.dump(out / "confirm.json", dict(summary(rows), controls=checks))


def audit(out, source):
    visual = output_votes.evaluate(source, DESIGN)
    result = archive.read(source / "confirm.json")
    study.dump(
        out / "confirm-audit.json",
        {"visual": visual, "decision": decision(result, visual)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("measure", "evaluate", "fuse", "prepare", "audit"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(len(DESIGN.cells)))
    p.add_argument("--parts", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "evaluate":
        evaluate(args.out, args.source, args.parts)
    elif args.stage == "audit":
        audit(args.out, args.source)
    elif not args.cache:
        p.error("specify a private cache")
    elif args.stage == "prepare":
        output_votes.prepare(args.out, args.source, args.cache, DESIGN)
    elif args.stage == "fuse" and args.model:
        readout.verify(args.out, args.source, args.model, args.cache, DESIGN)
    elif args.stage == "measure" and args.shard is not None:
        readout.measure(args.out, args.source, args.cache, args.shard, DESIGN)
    else:
        p.error("specify --shard to measure or --model to fuse")
