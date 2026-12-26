"""Judge one fixed Moonprint estimate on the archived and new neutral images."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import donors, moonprint, readout, render, simulate
from . import moonprint_readout as check

BANKS = ("anima", "heldout")
INSPECT = (*donors.TARGETS, "exact", "shared", "fast_approved", "identity")
VERDICT = "donors.json"


def filters(rows):
    chosen = {case.target: w for case, _, seed, w in rows if seed == moonprint.SEEDS[0]}
    (chosen["fast_approved"],) = [
        w
        for case, learner, _, w in rows
        if learner == "fast" and case.target == "approved"
    ]
    chosen["identity"] = np.zeros((4, 3))
    require(
        set(chosen) == set(INSPECT) and all(w is not None for w in chosen.values()),
        "the recorded collection had complete bands for all three estimates",
    )
    return {key: chosen[key] for key in INSPECT}


def files(source, bank):
    require(bank in BANKS, "bad bank")
    records = dict(check.links(source), bank=bank)
    for name in (donors.SOURCE, donors.PLAN, donors.PARAMETERS):
        records[name] = archive.digest((source / name).read_bytes())
    if bank == "heldout":
        records["renders"] = archive.read(source / "confirm-test.json")["source"]
    return records


def inputs(source, bank, root):
    if bank == "anima":
        plan, load = moonprint.private(root, source)
        for v, pos in plan["test"]:
            yield load(v, pos)
    else:
        require(
            render.verify_cache(root, render.requests(bank, ("off",)))
            == files(source, bank)["renders"],
            "different held-out neutrals",
        )
        for i in render.FOLDS[bank]:
            yield render.load(root, i)


def measure(out, source, root, bank):
    rows = donors.table(source)
    check.record(
        out / f"donors-{bank}-test.json",
        source,
        rows,
        filters(rows),
        inputs(source, bank, root),
        files(source, bank),
    )


def checked(source, bank):
    rows = donors.table(source)
    name = f"donors-{bank}-test.json"
    data = check.verify(source, rows, name, INSPECT, files(source, bank))
    # Confirm the per-scene measurements were made on the intended subjects.
    earlier = archive.read(
        source / ("moonprint-test.json" if bank == "anima" else "confirm-test.json")
    )
    old = earlier["panel"]["rows"] if bank == "anima" else earlier["rows"]
    require(
        data[2]["rows"] == [dict(r, scene=i) for i, r in enumerate(old)],
        "different pixels or reference",
    )
    return data


def displays(source, root, bank):
    rows, _, panel, _, _ = checked(source, bank)
    yield from check.checked_pairs(inputs(source, bank, root), panel, filters(rows))


def receipt(source, out, kind):
    return {
        "measurements": archive.digest(
            (source / kind.replace("-votes", "-test.json")).read_bytes()
        ),
        "votes": archive.digest((out / (kind + ".csv")).read_bytes()),
    }


def decision(fits, seen, controls):
    def ahead(scores, name, metric):
        return scores["approved"][metric] > scores[name][metric]

    stock = fits["stock"]
    test = {
        "reference": all(
            controls[str(a)]["working"] == (a == 1) for a in readout.DOSES
        ),
        "clean": stock["exact"]["working"] == 3,
        "specific": not (stock["exact"]["other"] or stock["approved"]["other"]),
        "works": stock["approved"]["working"] >= 2,
        "gain": all(ahead(stock, t, "working") for t in ("neutral", "shared")),
        "visible": seen["exact"]["working"] and seen["approved"]["working"],
        "visual_gain": all(ahead(seen, t, "useful") for t in ("neutral", "shared")),
        "identity": seen["identity"]["useful"] <= 8,
    }
    return {
        "checks": test,
        "passes": all(test.values()),
        "beats_all_positive": ahead(stock, "all", "working")
        and ahead(seen, "all", "useful"),
    }


def evaluate(source):
    alternatives = donors.alternatives(source)
    report = {}
    for bank in BANKS:
        kind = f"donors-{bank}-votes"
        require(
            receipt(source, source, kind) == archive.read(source / (kind + ".json")),
            "different votes or measurements",
        )
        data = checked(source, bank)
        fits, controls = check.numerical(*data)
        visual = check.summarize(data[2], source / (kind + ".csv"), INSPECT, "approved")
        report[bank] = {
            "decision": decision(fits, visual["counts"], controls),
            "visual": visual,
            "controls": controls,
            "fits": fits,
            "rank": donors.rank(data[3], data[1]["cyan"], alternatives),
        }
    checks = [r["decision"] for r in report.values()]
    success = all(c["passes"] for c in checks)
    return {
        "banks": report,
        "passes": success,
        "selector_credited": success and all(c["beats_all_positive"] for c in checks),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("measure", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--bank", choices=BANKS)
    p.add_argument("--inputs", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "evaluate":
        study.dump(args.out / VERDICT, evaluate(args.source))
    elif args.inputs and args.bank:
        measure(args.out, args.source, args.inputs, args.bank)
    else:
        p.error("measure needs --inputs and --bank")
