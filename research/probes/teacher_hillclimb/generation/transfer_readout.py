"""Check a print learned on a different generator on the same 64 archived images."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import (
    charts,
    confirm,
    donor_check,
    moonprint,
    positive_game,
    readout,
    simulate,
    transfer,
)
from . import moonprint_readout as check

NAME = "transfer-test.json"
INSPECT = (*transfer.TARGETS, "identity")
KINDS = ("archive", "approved", "neutral")


def files(source):
    hashes = {
        k: archive.digest((source / k).read_bytes())
        for k in (
            transfer.PLAN,
            transfer.PARAMETERS,
            charts.PARAMETERS,
            positive_game.PARAMETERS,
            "positive-parameters.csv",
            moonprint.PLAN,
            check.MEASURE,
            "color-reference.json",
        )
    }
    require(
        hashes == archive.read(source / "transfer-lock.json"),
        "different premeasurement files",
    )
    return hashes


def filled(rows):
    # An unavailable fit is scored as no change. Its visual ballot cannot earn credit.
    return [(c, k, s, w if w is not None else np.zeros((4, 3))) for c, k, s, w in rows]


def schedule(rows):
    """Test one collection on each block of 16 scenes, four from each source."""
    selected = {}
    for c, _, seed, w in rows:
        if seed is None or seed % 10 == 0:
            key = (c.block, c.target)
            require(key not in selected, "duplicate first fit")
            selected[key] = w
    chosen, available = {}, {}
    for method in transfer.TARGETS:
        weights = [selected[b, method] for b in confirm.BLOCKS]
        available[method] = np.repeat([w is not None for w in weights], 16)
        matrices = np.stack([w if w is not None else np.zeros((4, 3)) for w in weights])
        chosen[method] = np.repeat(matrices, 16, axis=0)
    chosen["identity"] = np.zeros((4, 3))
    available["identity"] = np.ones(64, dtype=bool)
    return chosen, available


def measure(out, source, root):
    rows = transfer.table(source)
    images = donor_check.inputs(source, "anima", root)
    check.record(
        out / NAME, source, filled(rows), schedule(rows)[0], images, files(source)
    )


def checked(source):
    rows = transfer.table(source)
    data = check.verify(source, filled(rows), NAME, INSPECT, files(source))
    previous = archive.read(source / check.MEASURE)["panel"]["rows"]
    require(data[2]["rows"] == previous, "different archive test")
    return rows, data


def displays(source, root):
    rows, data = checked(source)
    images = donor_check.inputs(source, "anima", root)
    yield from check.checked_pairs(images, data[2], schedule(rows)[0])


def summarize(rows, data):
    """All 64 scenes count in every numerical test, including the missing fits."""
    by_arm, controls = check.numerical(*data)
    numeric = {}
    for method in transfer.TARGETS:
        learner = "fast" if method == "direct" else "stock"
        result = by_arm[learner][method]
        requests = [
            (c.block, seed, w is None) for c, _, seed, w in rows if c.target == method
        ]
        by_block = dict.fromkeys(confirm.BLOCKS, 0)
        for item, (b, seed, missing) in zip(result["fits"], requests, strict=True):
            require(
                item["seed"] == seed and (not missing or item["passing"] == 0),
                "wrong transfer fit",
            )
            item.update(block=b, missing=missing)
            by_block[b] += int(item["working"])
        numeric[method] = dict(result, by_block=by_block)
    return numeric, controls


def decision(numeric, visual, controls):
    clean, proposal = numeric["chart_exact"], numeric["suffix"]
    tests = {
        "reference": all(
            controls[str(a)]["working"] == (a == 1) for a in readout.DOSES
        ),
        "exact": clean["working"] >= 11,
        "specific": not (clean["other"] or proposal["other"]),
        "works": proposal["working"] >= 9 and min(proposal["by_block"].values()) >= 2,
        "visible": visual["chart_exact"]["working"] and visual["suffix"]["working"],
        "identity": visual["identity"]["useful"] <= 8,
        "working_gain": all(
            proposal["working"] - numeric[k]["working"] >= 3 for k in KINDS
        ),
        "visible_gain": all(
            visual["suffix"]["useful"] - visual[k]["useful"] >= 7 for k in KINDS
        ),
    }
    return {"checks": tests, "passes": all(tests.values())}


def evaluate(source):
    kind = "transfer-votes"
    require(
        donor_check.receipt(source, source, kind)
        == archive.read(source / (kind + ".json")),
        "changed transfer votes or pixels",
    )
    rows, data = checked(source)
    numeric, controls = summarize(rows, data)
    visual = check.summarize(
        data[2],
        source / (kind + ".csv"),
        INSPECT,
        "suffix",
        available=schedule(rows)[1],
    )
    return {
        "decision": decision(numeric, visual["counts"], controls),
        "fits": numeric,
        "controls": controls,
        "visual": visual,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("measure", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--inputs", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "evaluate":
        study.dump(args.out / "transfer.json", evaluate(args.source))
    elif args.inputs:
        measure(args.out, args.source, args.inputs)
    else:
        p.error("measure needs --inputs")
