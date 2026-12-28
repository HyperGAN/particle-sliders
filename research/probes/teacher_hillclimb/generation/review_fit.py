"""Check numerical print fidelity after at most sixteen paired inspections."""

import argparse
from pathlib import Path

from .. import archive, study
from ..archive import require
from . import decoder, palette, print_review, readout, simulate, standards, votes

FILE = "review-parameters.csv"
ARM = "reviewed"
BASE = print_review.MAIN
TARGETS = ("direct", "palette")


def cases(source):
    pools = print_review.panels(source)
    selections = print_review.verified(pools, source)
    for block, effect in votes.CELLS:
        group = selections[f"{block}/{effect}/{BASE}"]["16"]
        items = tuple((i, k) for i, _, k in group["selected"])
        for target in TARGETS:
            case = decoder.Case(block, effect, ARM, target, items)
            require(case.complete, "incomplete description menu")
            yield case


def weights(source):
    return decoder.validated([source / FILE], cases(source))


def measure(out, source, cache):
    """Score the new rows in a single pass over the same held-out images."""
    rows = weights(source)
    goals = standards.standards(source)
    parts = [readout.exports(rows, goals, i) for i in range(len(votes.CELLS))]
    selected = {k: v for part in parts for k, v in part.items()}
    require(len(selected) == sum(map(len, parts)), "duplicate trial")
    panel, values = standards.observe(cache, "test", goals, selected)
    panel["receipts"] = [readout.receipt(part, goals, values, panel) for part in parts]
    study.dump(out / "review-test.json", panel)
    readout.write(out / "review-visible.csv", values)


def summarize(rows):
    def group(subset, target):
        chosen = [
            r for r in subset if r["target"] == target and r["arm"] in (ARM, BASE)
        ]
        return {
            "before": readout.totals([r for r in chosen if r["arm"] == BASE]),
            "after": readout.totals([r for r in chosen if r["arm"] == ARM]),
            "paired": readout.compare(chosen, (ARM, target), (BASE, target)),
        }

    def report(subset):
        return {
            "clean": readout.totals([r for r in subset if r["arm"] == "clean"]),
            **{t: group(subset, t) for t in TARGETS},
        }

    result = {}
    for learner in ("fast", "stock"):
        subset = [r for r in rows if r["learner"] == learner]
        result[learner] = {
            "all": report(subset),
            "styles": {
                e: report([r for r in subset if r["effect"] == e])
                for e in palette.PRINTS
            },
        }
    return result


def evaluate(out, source):
    goals = standards.standards(source)
    original = decoder.table(source)
    reviewed = weights(source)
    first, reference = readout.collect(source, original, goals)
    second, values = readout.collect(source, reviewed, goals, prefix="review")
    require(
        {k: v for k, v in first.items() if k != "receipts"}
        == {k: v for k, v in second.items() if k != "receipts"},
        "different held-out images",
    )
    cal = standards.bank(archive.read(source / "color-cal.json"), "cal")
    test = standards.bank(first, "test")
    baseline = readout.outcomes(original, goals, cal, test, first, reference)
    new = readout.outcomes(reviewed, goals, cal, test, second, values)
    readout.write_scores(out / "review-fits.csv", new)
    study.dump(out / "review-fits.json", summarize(baseline + new))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "measure", "evaluate"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "evaluate":
        evaluate(args.out, args.source)
    elif not args.cache:
        parser.error("provide --cache for local fits and measurements")
    elif args.stage == "fit":
        decoder.train(args.out / FILE, cases(args.source), args.source, args.cache)
    else:
        measure(args.out, args.source, args.cache)
